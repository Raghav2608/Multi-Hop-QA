"""Ablation runner driven by a yaml file: each entry is one system, repeated N times.

Every run is saved to runs/<split>/<name>/seed<i>/ so evaluation.compare_runs can pick
the repeats up afterwards.
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv

from evaluation.base_evaluator import HotpotQAEvaluator
from evaluation.splits import check_split_use, log_dev_run
from evaluation.llm_setup import build_llm_generator

DEFAULTS = {"generator": "llm", "k": 5, "oracle": False, "retriever": "bm25",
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
    p.add_argument("--root-dir", default=None, help="unpacked wikipedia dump folder, defaults to PP_WIKIDUMP_PATH")
    p.add_argument("--index-path", default=None, help="wiki json index, defaults to WIKIDUMP_JSON_INDEX_PATH")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--min-interval", type=float, default=10.0, help="minimum seconds after each API attempt")
    p.add_argument("--retries", type=int, default=5, help="Explicit retries on transient API errors")
    p.add_argument("--resume", action="store_true", help="Resume an existing checkpoint")
    p.add_argument("--retry-errors", action="store_true", help="Retry failed questions when resuming")
    args = p.parse_args()
    if args.retry_errors and not args.resume:
        p.error("--retry-errors requires --resume")
    load_dotenv(override=True)
    check_split_use(args.split, args.final)
    experiments = expand(yaml.safe_load(Path(args.config).read_text(encoding="utf-8")))
    retriever_cache: dict = {}
    for exp in experiments:
        for rep in range(exp["repeats"]):
            out_dir = Path("runs") / args.split / exp["name"] / f"seed{rep}"
            print(f"== {exp['name']} repeat {rep} -> {out_dir}")
            if args.dry_run:
                continue
            pipeline = None
            retriever = generator = None
            if exp["k"] > 0 and not exp["oracle"] and exp["retriever"] == "bm25" and exp["generator"] == "llm":
                from evaluation.pipeline_setup import build_standard_pipeline
                from evaluation.llm_setup import install_api_guard
                root_dir = args.root_dir or os.getenv("PP_WIKIDUMP_PATH")
                index_path = args.index_path or os.getenv("WIKIDUMP_JSON_INDEX_PATH")
                if not root_dir or not index_path:
                    sys.exit("Retrieval requires PP_WIKIDUMP_PATH and WIKIDUMP_JSON_INDEX_PATH")
                install_api_guard(args.min_interval, args.retries)
                pipeline = build_standard_pipeline(root_dir, index_path, exp["prompt_version"], exp["temperature"])
            else:
                if exp["generator"] == "llm":
                    generator = build_llm_generator(exp["k"], exp["oracle"], exp["prompt_version"],
                                                    exp["temperature"], args.min_interval, args.retries)
                else:  # extractive readers need torch and transformers, so only import them here
                    from generator.generator_factory import generator_factory
                    generator = generator_factory(exp["generator"])
                retriever = None
                if exp["k"] > 0 and not exp["oracle"]:
                    if exp["retriever"] not in retriever_cache:  # load the retriever once and reuse it for every experiment
                        from pipeline.content_getter import ContentGetter
                        root_dir = args.root_dir or os.getenv("PP_WIKIDUMP_PATH")
                        index_path = args.index_path or os.getenv("WIKIDUMP_JSON_INDEX_PATH")
                        if not root_dir or not index_path:
                            sys.exit("Retrieval requires PP_WIKIDUMP_PATH and WIKIDUMP_JSON_INDEX_PATH "
                                     "(or pass --root-dir and --index-path).")
                        retriever_cache[exp["retriever"]] = ContentGetter(
                            root_dir=root_dir, index_path=index_path, retriever_name=exp["retriever"])
                    retriever = retriever_cache[exp["retriever"]]
            ev = HotpotQAEvaluator(retriever, generator, k=exp["k"], out_dir=out_dir,
                                    oracle=exp["oracle"], pipeline=pipeline)
            examples = ev.load_examples(args.data, limit=args.limit)
            config = {**exp, "split": args.split, "repeat": rep, "dataset": args.data,
                      "limit": args.limit, "num_examples": len(examples),
        "retrieval_paths": {key: os.getenv(key) for key in ("PP_WIKIDUMP_PATH", "WIKIDUMP_JSON_INDEX_PATH", "BM25_INDEX_PATH")},
        "root_dir_arg": args.root_dir, "index_path_arg": args.index_path,
                      "pipeline": type(pipeline).__name__ if pipeline is not None else None}
            if args.split == "dev":
                log_dev_run(out_dir, config)
            ev.run(examples, config=config, resume=args.resume and (out_dir / "checkpoint.sqlite3").exists(), retry_errors=args.retry_errors)


if __name__ == "__main__":
    main()
