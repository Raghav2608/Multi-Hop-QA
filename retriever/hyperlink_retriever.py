from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from scipy.sparse import csr_matrix, load_npz, save_npz

from retriever.base_retriever import BaseRetriever, Document, NoDocumentsException, RetrievalResult
from wikidump_loader.index_wikidump import WikiIndex
import pickle

def build_hyperlink_graph(
    wiki_index: WikiIndex,
    output_dir: Path,
    corpus_ids: Optional[set[int]] = None,
) -> None:
    """
    Builds a directed adjacency matrix where edge (u -> v) means
    article u links to article v, restricted strictly to articles in the corpus.
    """
    all_index_ids = {int(pid) for pid in wiki_index.ids.keys()}
    valid_ids = all_index_ids & corpus_ids if corpus_ids is not None else all_index_ids

    sorted_ids = sorted(valid_ids)
    id_to_idx = {pid: i for i, pid in enumerate(sorted_ids)}
    title_to_idx = {
        title: id_to_idx[pid]
        for title, pid in wiki_index.titles.items()
        if pid in id_to_idx
    }

    rows: list[int] = []
    cols: list[int] = []

    for rec in wiki_index.iter_records():
        src_idx = id_to_idx.get(rec.id)
        if src_idx is None:
            continue

        seen_targets: set[int] = set()
        for target_title in rec.out_links:
            dst_idx = title_to_idx.get(target_title)
            # Ignore red-links, out-of-corpus links, self-loops, and duplicates
            if dst_idx is not None and dst_idx != src_idx and dst_idx not in seen_targets:
                seen_targets.add(dst_idx)
                rows.append(src_idx)
                cols.append(dst_idx)

    n = len(sorted_ids)
    adj_matrix = csr_matrix(
        (np.ones(len(rows), dtype=np.uint8), (rows, cols)),
        shape=(n, n),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    save_npz(output_dir / "wiki_graph.npz", adj_matrix)
    np.save(output_dir / "node_ids.npy", np.array(sorted_ids, dtype=np.int64))

class WikiHyperlinkGraph:
    def __init__(self, graph_dir: Path):
        self.adj = load_npz(graph_dir / "wiki_graph.npz")
        self.adj_T = self.adj.T.tocsr()

        raw_ids = np.load(graph_dir / "node_ids.npy")
        self.node_ids: list[str] = [str(pid) for pid in raw_ids.tolist()]
        self.doc_id_to_idx: dict[str, int] = {
            doc_id: idx for idx, doc_id in enumerate(self.node_ids)
        }

    def _out_neighbor_indices(self, idx: int) -> list[int]:
        return self.adj.indices[self.adj.indptr[idx] : self.adj.indptr[idx + 1]].tolist()

    def _in_neighbor_indices(self, idx: int) -> list[int]:
        return self.adj_T.indices[self.adj_T.indptr[idx] : self.adj_T.indptr[idx + 1]].tolist()

    def expand_hop(
        self,
        seed_results: Sequence[RetrievalResult],
        include_in_links: bool = False,
        exclude_ids: Optional[set[str]] = None,
    ) -> list[RetrievalResult]:
        """
        Expand 1-hop neighbors from `seed_results`.
        Returns unique newly discovered neighbor RetrievalResults with score=0.0.
        """
        visited_indices: set[int] = set()
        if exclude_ids:
            for doc_id in exclude_ids:
                idx = self.doc_id_to_idx.get(doc_id)
                if idx is not None:
                    visited_indices.add(idx)

        seed_indices: list[int] = []
        for res in seed_results:
            idx = self.doc_id_to_idx.get(res.document.id)
            if idx is not None and idx not in visited_indices:
                visited_indices.add(idx)
                seed_indices.append(idx)

        expanded: list[RetrievalResult] = []
        for src_idx in seed_indices:
            neighbor_indices = self._out_neighbor_indices(src_idx)
            if include_in_links:
                neighbor_indices.extend(self._in_neighbor_indices(src_idx))

            for dst_idx in neighbor_indices:
                if dst_idx not in visited_indices:
                    visited_indices.add(dst_idx)
                    expanded.append(
                        RetrievalResult(
                            document=Document(id=self.node_ids[dst_idx]),
                            score=0.0,
                        )
                    )

        return expanded

class HyperlinkRetriever(BaseRetriever):
    """
    Graph-based multi-hop retriever that expands hyperlinks from seed documents.
    Score scale: unweighted graph traversal returns score=0.0 for all expanded neighbors.
    """

    def __init__(
        self,
        graph_dir: Path,
        wiki_index: Optional[WikiIndex] = None,
        include_in_links: bool = False,
    ):
        super().__init__()
        self.graph_dir = Path(graph_dir)
        self.wiki_index = wiki_index
        self.include_in_links = include_in_links

    def index(self, documents: Optional[Sequence[Document]] = None) -> None:
        """
        Load a prebuilt hyperlink graph from `graph_dir`, or build it from `wiki_index`
        if not yet saved on disk. If `documents` is provided during a build, restricts
        graph nodes strictly to those document IDs.
        """
        graph_file = self.graph_dir / "wiki_graph.npz"
        ids_file = self.graph_dir / "node_ids.npy"

        if not (graph_file.exists() and ids_file.exists()):
            if self.wiki_index is None:
                raise NoDocumentsException()
            corpus_ids = {int(doc.id) for doc in documents} if documents else None
            build_hyperlink_graph(
                wiki_index=self.wiki_index,
                output_dir=self.graph_dir,
                corpus_ids=corpus_ids,
            )

        self._searcher = WikiHyperlinkGraph(graph_dir=self.graph_dir)


    def _retrieve(
        self,
        documents: Sequence[RetrievalResult] | Sequence[Document],
        exclude_ids: Optional[set[str]] = None,
    ) -> list[RetrievalResult]:
        # Normalize input into list[RetrievalResult]

        if documents and isinstance(documents[0], Document):
            seeds = [RetrievalResult(document=doc, score=0.0) for doc in documents]  # type: ignore[arg-type]
        else:
            seeds = list(documents)  # type: ignore[arg-type]

        results = self._searcher.expand_hop(
            seed_results=seeds,
            include_in_links=self.include_in_links,
            exclude_ids=exclude_ids,
        )
        return results


# hyperlink retreival re-ranker to find the best K lowkey

if __name__ == "__main__":
    # run via `python -m retriever.hyperlink_retriever` due to import issues!
    
    # When run directly as a script, put the repo root on sys.path so top-level
    # packages (`retriever`, `wikidump_loader`, ...) resolve.
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        
    from dotenv import load_dotenv 
    import os 
    load_dotenv()

    ROOT = Path(r"C:\Users\ROG\Multi-Hop-QA")
    # DUMP_DIR = ROOT / "enwiki-20171001-pages-meta-current-withlinks-processed"
    # INDEX_PATH = ROOT / "wikidump_index.json"
    GRAPH_DIR = ROOT / "graph_dir"

    index = WikiIndex.build(os.getenv("PP_WIKIDUMP_PATH"), os.getenv("WIKIDUMP_JSON_INDEX_PATH")) # rebuild the index with an extra bomboclat 
    retriever  = HyperlinkRetriever(graph_dir=GRAPH_DIR,wiki_index=index)
    
