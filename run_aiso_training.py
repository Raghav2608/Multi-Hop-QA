from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
from dotenv import load_dotenv

# Ensure repo root is on sys.path so `pipeline`, `retriever`, and `wikidump_loader` resolve
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

load_dotenv()

from pipeline.aiso_agent import AISOAgent
from pipeline.aiso_env import AISOEnvironment
from pipeline.aiso_oracle import ModelBasedOracle
from pipeline.aiso_train import AISOBeliefDataset, train_aiso
from retriever.retriever_factory import retriever_factory
from wikidump_loader.index_wikidump import WikiIndex


# ==============================================================================
# ADJUST YOUR PARAMETERS HERE
# ==============================================================================
CONFIG: Dict[str, Any] = {
    # Choose ANY subset of ["fs", "fd", "fl"]:
    # - ["fs", "fd", "fl"] -> Full AISO (BM25 + Dense + Hyperlink)
    # - ["fs", "fl"]       -> Low-RAM AISO (BM25 + Hyperlink, no FAISS needed!)
    # - ["fs", "fd"]       -> BM25 + Dense only
    # - ["fs"]             -> BM25 only
    "active_retrievers": ["fs", "fl"],
    
    # --- Dataset & Corpus Paths ---
    "train_data_path": r"C:\Users\ROG\Multi-Hop-QA\hotpot_train_v1.json",
    "wikidump_dir": os.getenv(
        "PP_WIKIDUMP_PATH",
        r"D:\Datasets\hotpotQA\enwiki-20171001-pages-meta-current-withlinks-processed",
    ),
    "wikidump_index_path": os.getenv(
        "WIKIDUMP_JSON_INDEX_PATH",
        r"D:\Datasets\hotpotQA\wikidump_index.json",
    ),
    "graph_dir": str(ROOT_DIR / "graph_dir"),
    "checkpoint_save_dir": str(ROOT_DIR / "checkpoints" / "aiso"),

    # --- Task & Retriever Settings ---
    "dataset_format": "hotpotqa",  # "hotpotqa" or "squad"
    "is_multihop": True,           # True for HotpotQA, False for SQuAD Open
    "use_prebuilt_indices": True,  # Uses prebuilt BEIR HotpotQA BM25 & BGE FAISS indices
    "top_k_cache": 100,            # Number of ranked passages cached per retrieval query
    "max_train_samples": None,     # Set to an int (e.g. 500) for a quick smoke test, or None for full set

    # --- Model Architecture ---
    "encoder_model": "google/electra-base-discriminator",  # or "google/electra-large-discriminator"
    "max_passages": 3,             # Max passages fed into encoder at once (paper uses 3)
    "max_seq_len": 512,            # Max token length (paper uses 512)

    # --- Training Hyperparameters (Paper Defaults) ---
    "total_epochs": 30,            # Total training epochs (paper uses 30)
    "shared_epochs": 24,           # Epochs where belief & policy encoders share weights (paper uses 24)
    "batch_size": 32,              # Batch size (paper uses 32)
    "learning_rate": 2e-5,         # Adam learning rate (paper uses 2e-5)
    "seed": 42,
}


def set_seed(seed: int) -> None:
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_training_examples(
    data_path: str,
    wiki_index: WikiIndex,
    dataset_format: str = "hotpotqa",
    max_samples: int | None = None,
) -> List[Dict[str, Any]]:
    """
    Parses HotpotQA or SQuAD JSON into the standard format:
    [{"question": str, "gold_ids": List[str], "answer": str}, ...]
    """
    with open(data_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    examples: List[Dict[str, Any]] = []

    if dataset_format.lower() == "hotpotqa":
        for item in raw_data:
            # Extract unique gold supporting page titles and map them to WikiIndex doc IDs
            gold_titles = {fact[0] for fact in item.get("supporting_facts", [])}
            gold_ids = [
                str(wiki_index.titles[title])
                for title in gold_titles
                if title in wiki_index.titles
            ]
            if not gold_ids:
                continue

            examples.append(
                {
                    "question": item["question"],
                    "gold_ids": gold_ids,
                    "answer": item["answer"],
                }
            )
            if max_samples is not None and len(examples) >= max_samples:
                break

    elif dataset_format.lower() == "squad":
        for article in raw_data.get("data", []):
            title = article.get("title", "")
            doc_id = str(wiki_index.titles[title]) if title in wiki_index.titles else None
            if doc_id is None:
                continue

            for para in article.get("paragraphs", []):
                for qa in para.get("qas", []):
                    if qa.get("is_impossible", False) or not qa.get("answers"):
                        continue
                    examples.append(
                        {
                            "question": qa["question"],
                            "gold_ids": [doc_id],
                            "answer": qa["answers"][0]["text"],
                        }
                    )
                    if max_samples is not None and len(examples) >= max_samples:
                        return examples
    else:
        raise ValueError(f"Unsupported dataset_format: {dataset_format}")

    return examples


def main() -> None:
    set_seed(CONFIG["seed"])
    save_dir = Path(CONFIG["checkpoint_save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    print("1/5 Loading WikiIndex...")
    wiki_index = WikiIndex.load(
        root_dir=CONFIG["wikidump_dir"],
        index_path=CONFIG["wikidump_index_path"],
    )

    print("2/5 Initializing retrievers (BM25, FAISS, Hyperlink)...")
    retrievers_map = {}

    if "fs" in CONFIG["active_retrievers"]:
        retrievers_map["fs"] = retriever_factory(
            retriever_name="bm25",
            prebuilt=CONFIG["use_prebuilt_indices"],
        )

    if "fd" in CONFIG["active_retrievers"]:
        retrievers_map["fd"] = retriever_factory(
            retriever_name="faiss",
            prebuilt=CONFIG["use_prebuilt_indices"],
        )

    if "fl" in CONFIG["active_retrievers"]:
        retrievers_map["fl"] = retriever_factory(
            retriever_name="link",
            graph_dir=CONFIG["graph_dir"],
            wiki_index=wiki_index,
        )

    print("3/5 Building POMDP Environment & Oracle...")
    env = AISOEnvironment(
        retrievers=retrievers_map,
        wiki_index=wiki_index,
        top_k_cache=CONFIG["top_k_cache"],
    )

    oracle = ModelBasedOracle(env=env)

    print(f"4/5 Loading training data from {CONFIG['train_data_path']}...")
    examples = load_training_examples(
        data_path=CONFIG["train_data_path"],
        wiki_index=wiki_index,
        dataset_format=CONFIG["dataset_format"],
        max_samples=CONFIG["max_train_samples"],
    )
    print(f"    Loaded {len(examples)} valid training examples.")

    dataset = AISOBeliefDataset(
        examples=examples,
        wiki_index=wiki_index,
        env=env,
        oracle=oracle,
    )

    print(f"5/5 Initializing AISOAgent ({CONFIG['encoder_model']}) and starting training...")
    agent = AISOAgent(
    active_retrievers=CONFIG["active_retrievers"],
    model_name=CONFIG["encoder_model"],
    max_passages=CONFIG["max_passages"],
    max_len=CONFIG["max_seq_len"],
    is_multihop=CONFIG["is_multihop"],
    )

    train_aiso(
        agent=agent,
        dataset=dataset,
        oracle=oracle,
        save_dir=str(save_dir),
        total_epochs=CONFIG["total_epochs"],
        shared_epochs=CONFIG["shared_epochs"],
        batch_size=CONFIG["batch_size"],
        lr=CONFIG["learning_rate"],
    )
    print(f"Training complete. Checkpoints saved to {save_dir}")


if __name__ == "__main__":
    main()