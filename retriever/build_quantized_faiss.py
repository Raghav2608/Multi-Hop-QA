import gc
import shutil
from pathlib import Path
import faiss
import numpy as np
from pyserini.util import download_prebuilt_index


def build_pq_index_low_ram(out_dir="/kaggle/temp/hotpotqa_bge_pq"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    index_name = "beir-v1.0.0-hotpotqa.bge-base-en-v1.5"
    src_dir = Path(download_prebuilt_index(index_name))
    shutil.copy(src_dir / "docid", out / "docid")

    # 1. Memory-map the flat index from disk so RAM stays near ~0 GB
    flat_index = faiss.read_index(str(src_dir / "index"), faiss.IO_FLAG_MMAP)
    ntotal, d = flat_index.ntotal, flat_index.d
    print(f"Memory-mapped flat index: {ntotal} vectors, dim={d}")

    # 2. Build IVFPQ and move onto T4 GPU (~500 MB VRAM)
    quantizer = faiss.IndexFlatIP(d)
    cpu_pq = faiss.IndexIVFPQ(quantizer, d, 4096, 64, 8, faiss.METRIC_INNER_PRODUCT)
    cpu_pq.nprobe = 32

    use_gpu = faiss.get_num_gpus() > 0
    if use_gpu:
        res = faiss.StandardGpuResources()
        pq_index = faiss.index_cpu_to_gpu(res, 0, cpu_pq)
    else:
        pq_index = cpu_pq

    # 3. Reconstruct ONLY 250k random vectors (~768 MB) to train PQ
    rng = np.random.default_rng(42)
    train_ids = np.sort(rng.choice(ntotal, size=250_000, replace=False))
    train_vecs = np.empty((len(train_ids), d), dtype=np.float32)
    for i, doc_idx in enumerate(train_ids):
        train_vecs[i] = flat_index.reconstruct(int(doc_idx))

    pq_index.train(train_vecs)
    del train_vecs
    gc.collect()

    # 4. Stream all vectors in 100k chunks (~307 MB per chunk)
    chunk_size = 100_000
    for start in range(0, ntotal, chunk_size):
        end = min(start + chunk_size, ntotal)
        chunk = flat_index.reconstruct_n(start, end - start)
        pq_index.add(chunk)
        del chunk

    # 5. Copy back to CPU and save (~400 MB)
    final_index = faiss.index_gpu_to_cpu(pq_index) if use_gpu else pq_index
    faiss.write_index(final_index, str(out / "index"))
    print(f"Done! Saved {(out / 'index').stat().st_size / 1e6:.1f} MB index to {out}")


build_pq_index_low_ram()