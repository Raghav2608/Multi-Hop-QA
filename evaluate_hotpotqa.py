"""Run the repository's retriever + generator over HotpotQA dev data.

Example:
  python evaluate_hotpotqa.py --dev data/hotpot_dev_distractor_v1.json --k 10
  python evaluate_hotpotqa.py --dev data/hotpot_dev_distractor_v1.json --limit 20
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# put the repo root on the path so generator, pipeline etc. import no matter where the script is launched from
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# these have to come after the sys.path tweak above, which is why they're not at the top
from base_evaluator import HotpotQAEvaluator
from generator.generator_factory import generator_factory
from pipeline.content_getter import ContentGetter


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a multi-hop QA system on HotpotQA dev")
    parser.add_argument("--dev", required=True, help="Path to HotpotQA dev JSON")
    # k is passages per question, the llm generator puts all of them in the prompt so bigger k means more tokens and cost
    parser.add_argument("--k", type=int, default=10, help="Number of Wikipedia passages to retrieve (0 disables retrieval)")
    # choices mirror the keys in retriever_factory / generator_factory, add new ones in both places or the cli rejects them
    parser.add_argument("--retriever", default="bm25", choices=["bm25", "faiss"])
    parser.add_argument("--generator", default="llm", choices=["llm", "deberta", "electra", "roberta"])
    parser.add_argument("--limit", type=int, default=None, help="Optional number of examples for a smoke test")
    parser.add_argument("--out", default=None, help="Output directory (default: runs/<retriever>_<generator>_k<k>)")
    parser.add_argument("--root-dir", default=None, help="Unpacked HotpotQA Wikipedia dump directory; defaults to PP_WIKIDUMP_PATH")
    parser.add_argument("--index-path", default=None, help="Wiki JSON index; defaults to WIKIDUMP_JSON_INDEX_PATH")
    return parser.parse_args()


def main():
    # override=True so .env wins over anything already in the shell, handy if an old MISTRAL_API_KEY is lying around
    load_dotenv(override=True)
    args = parse_args()
    dev_path = Path(args.dev)
    # check the file now rather than after loading models and indexes
    if not dev_path.is_file():
        raise FileNotFoundError(f"HotpotQA dev file not found: {dev_path}")

    # each config gets its own folder by default so runs don't overwrite each other
    out_dir = args.out or f"runs/{args.retriever}_{args.generator}_k{args.k}"
    # built before the retriever on purpose, the deberta/electra/roberta ones load a huggingface model here so a bad setup fails early
    generator = generator_factory(args.generator)

    if args.k > 0:
        # cli flags win, otherwise fall back to the paths set in .env (see readme)
        root_dir = args.root_dir or os.getenv("PP_WIKIDUMP_PATH")
        index_path = args.index_path or os.getenv("WIKIDUMP_JSON_INDEX_PATH")
        if not root_dir or not index_path:
            raise EnvironmentError(
                "Retrieval requires PP_WIKIDUMP_PATH and WIKIDUMP_JSON_INDEX_PATH "
                "(or pass --root-dir and --index-path)."
            )
        # ContentGetter is retriever + wiki index, the retriever only returns doc ids and the wiki index turns them into passage text
        retriever = ContentGetter(root_dir=root_dir, index_path=index_path,
                                  retriever_name=args.retriever)
    else:
        # k=0 needs no retriever so skip loading the big wiki index, the evaluator never touches it
        retriever = None

    evaluator = HotpotQAEvaluator(retriever=retriever, generator=generator,
                                  k=args.k, out_dir=out_dir)
    examples = evaluator.load_examples(dev_path, limit=args.limit)
    # saved as config.json next to the results so keep it complete enough to rerun from, retriever is None for k=0
    config = {
        "dataset": str(dev_path.resolve()), "split": "dev",
        "retriever": args.retriever if args.k else None,
        "generator": args.generator, "k": args.k,
        "limit": args.limit, "num_examples": len(examples),
    }
    metrics = evaluator.run(examples, config=config)
    # print the summary so you don't have to open metrics.json, and check n_errors since a high number means failures are dragging scores down
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved evaluation artifacts to: {Path(out_dir).resolve()}")
    print("  metrics.json | records.jsonl | predictions.json | config.json")


if __name__ == "__main__":
    main()
