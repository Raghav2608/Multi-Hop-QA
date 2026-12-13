"""Ablation runner driven by a yaml file: each entry is one system, repeated N times.

Every run is saved to runs/<split>/<name>/seed<i>/ so evaluation.compare_runs can pick
the repeats up afterwards.
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import yaml

from base_evaluator import HotpotQAEvaluator
from evaluation.splits import check_split_use, log_dev_run
from evaluation.llm_setup import build_llm_generator

DEFAULTS = {"generator": "llm", "k": 5, "oracle": False, "retriever": "pooled_bm25",
            "prompt_version": "v1", "temperature": 0.1, "repeats": 1}


def expand(config: dict) -> list[dict]:
    """Turn the yaml into a list of full experiment configs (defaults filled in, names unique)."""
    base = {**DEFAULTS, **config.get("defaults", {})}
    experiments = []
    for entry in config["experiments"]:
        exp = {**copy.deepcopy(base), **entry}
        if "name" not in exp:
            raise ValueError(f"experiment is missing a name: {entry}")
        experiments.append(exp)
    names = [e["name"] for e in experiments]
    if len(set(names)) != len(names):
        raise ValueError("experiment names must be unique")
    return experiments


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("config"); p.add_argument("--data", required=True)
    p.add_argument("--split", default="train_heldout", choices=["train_heldout", "dev"])
    p.add_argument("--final", action="store_true"); p.add_argument("--limit", type=int)
    p.add_argument("--corpus-dir", default="corpus"); p.add_argument("--dry-run", action="store_true")
    p.add_argument("--min-interval", type=float, default=1.1, help="seconds between LLM API calls (0 on a high-limit plan)")
    args = p.parse_args()
    check_split_use(args.split, args.final)
    experiments = expand(yaml.safe_load(Path(args.config).read_text(encoding="utf-8")))
    retriever_cache: dict = {}
    for exp in experiments:
        for rep in range(exp["repeats"]):
            out_dir = Path("runs") / args.split / exp["name"] / f"seed{rep}"
            print(f"== {exp['name']} repeat {rep} -> {out_dir}")
            if args.dry_run:
                continue
            if exp["generator"] == "llm":
                generator = build_llm_generator(exp["k"], exp["oracle"], exp["prompt_version"],
                                                exp["temperature"], args.min_interval)
            else:  # extractive readers need torch and transformers, so only import them here
                from generator.generator_factory import generator_factory
                generator = generator_factory(exp["generator"])
            retriever = None
            if exp["k"] > 0 and not exp["oracle"]:
                if exp["retriever"] != "pooled_bm25":
                    sys.exit("run_experiments only supports pooled_bm25 (the brief's setting)")
                if "pooled" not in retriever_cache:  # build the index once and reuse it for every experiment
                    from evaluation.pooled_corpus import PooledBM25Retriever
                    retriever_cache["pooled"] = PooledBM25Retriever(args.corpus_dir)
                retriever = retriever_cache["pooled"]
            ev = HotpotQAEvaluator(retriever, generator, k=exp["k"], out_dir=out_dir, oracle=exp["oracle"])
            examples = ev.load_examples(args.data, limit=args.limit)
            config = {**exp, "split": args.split, "repeat": rep, "dataset": args.data,
                      "limit": args.limit, "num_examples": len(examples)}
            if args.split == "dev":
                log_dev_run(out_dir, config)
            ev.run(examples, config=config)


if __name__ == "__main__":
    main()
