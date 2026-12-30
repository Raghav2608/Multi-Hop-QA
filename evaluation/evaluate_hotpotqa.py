"""Run the repository's retriever + generator over HotpotQA dev data.

Run from the repo root:
  python -m evaluation.evaluate_hotpotqa --dev data/hotpot_dev_distractor_v1.json --k 10
  python -m evaluation.evaluate_hotpotqa --dev data/hotpot_dev_distractor_v1.json --limit 20
  python -m evaluation.evaluate_hotpotqa --dev <dev.json> --pipeline dspy-qwen --adapter-dir av1s/qwen3-8b-hotpotqa-reader --limit 20
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# put the repo root on the path so generator, pipeline etc. import no matter where the script is launched from
ROOT = Path(__file__).resolve().parent.parent   # this file lives in evaluation/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# these have to come after the sys.path tweak above, which is why they're not at the top
from evaluation.base_evaluator import HotpotQAEvaluator
from evaluation.splits import check_split_use, dev_run_count, log_dev_run


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a multi-hop QA system on HotpotQA dev")
    parser.add_argument("--dev", required=True, help="Path to HotpotQA dev JSON")
    # k is passages per question, the llm generator puts all of them in the prompt so bigger k means more tokens and cost
    parser.add_argument("--k", type=int, default=10, help="Number of Wikipedia passages to retrieve (0 disables retrieval)")
    # choices mirror the keys in retriever_factory / generator_factory, add new ones in both places or the cli rejects them
    parser.add_argument("--retriever", default="bm25", choices=["bm25", "faiss"])
    parser.add_argument("--split", default="train_heldout", choices=["train_heldout", "dev"],
                        help="which data --dev points at. 'dev' = official Dev set, needs --final and is logged")
    parser.add_argument("--final", action="store_true", help="confirm the method is frozen; required for --split dev")
    parser.add_argument("--oracle", action="store_true", help="give the reader the gold paragraphs (reader upper bound)")
    parser.add_argument("--prompt-version", default=None, help="prompt version for the llm generator (e.g. v1, v2)")
    parser.add_argument("--temperature", type=float, default=None, help="llm sampling temperature")
    parser.add_argument("--min-interval", type=float, default=10.0,
                        help="Minimum seconds after each API attempt; tune to your account limits")
    parser.add_argument("--retries", type=int, default=5, help="Explicit retries on rate-limit / transient API errors")
    parser.add_argument("--run-name", default=None, help="label stored in config.json")
    parser.add_argument("--generator", default="llm", choices=["llm", "deberta", "electra", "roberta"])
    parser.add_argument("--limit", type=int, default=None, help="Optional number of examples for a smoke test")
    parser.add_argument("--out", default=None, help="Output directory (default: runs/<retriever>_<generator>_k<k>)")
    parser.add_argument("--root-dir", default=None, help="Unpacked HotpotQA Wikipedia dump directory; defaults to PP_WIKIDUMP_PATH")
    parser.add_argument("--index-path", default=None, help="Wiki JSON index; defaults to WIKIDUMP_JSON_INDEX_PATH")
    parser.add_argument("--resume", action="store_true", help="Resume an existing checkpoint")
    parser.add_argument("--retry-errors", action="store_true", help="Retry failed questions when resuming")
    parser.add_argument("--pipeline", choices=["standard", "aiso", "dspy", "dspy-qwen", "dspy-evidence-qwen"], default="standard")
    parser.add_argument("--graph-dir", default=None)
    parser.add_argument("--aiso-checkpoint", default=None)
    parser.add_argument("--aiso-model", default="google/electra-base-discriminator")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--max-hops", type=int, default=3)
    parser.add_argument("--k-per-hop", type=int, default=4)
    parser.add_argument("--dspy-model", default="mistral/mistral-small-latest")
    parser.add_argument("--faiss-index", default=None,
                        help="prebuilt FAISS index for the dspy pipelines' dense retriever (fd); left out if not given")
    parser.add_argument("--deberta-adapter", default="av1s/deberta-v3-base-squad2-lora-hotpotqa",
                        help="fine-tuned DeBERTa reader for --generator deberta (local folder or Hugging Face repo id); "
                             "'none' uses the off-the-shelf deepset/deberta-v3-base-squad2")
    parser.add_argument("--dspy-preds", default=None,
                        help="DSPy preds.json (answer, sp, sp_ids) whose supporting facts --pipeline dspy-evidence-qwen reads")
    parser.add_argument("--adapter-dir", default=None,
                        help="Qwen reader LoRA for --pipeline dspy-qwen: a local folder or a Hugging Face repo id")
    return parser.parse_args()


def _install_api_guard(min_interval: float, retries: int) -> None:
    from evaluation.llm_setup import install_api_guard
    install_api_guard(min_interval, retries)


def main():
    # override=True so .env wins over anything already in the shell, handy if an old MISTRAL_API_KEY is lying around
    load_dotenv(override=True)
    args = parse_args()
    if args.retry_errors and not args.resume:
        raise ValueError("--retry-errors requires --resume")
    check_split_use(args.split, args.final)   # stops the run on the official Dev set unless --final is given
    dev_path = Path(args.dev)
    # check the file now rather than after loading models and indexes
    if not dev_path.is_file():
        raise FileNotFoundError(f"HotpotQA dev file not found: {dev_path}")

    # each config gets its own folder by default so runs don't overwrite each other
    tag = "oracle" if args.oracle else f"{args.retriever}_k{args.k}"
    out_dir = args.out or f"runs/{args.split}/{tag}_{args.generator}"
    if args.pipeline != "standard" and not args.out:
        out_dir = f"runs/{args.split}/{args.pipeline}"
    pipeline = None
    retriever = generator = None
    use_pipeline = args.k > 0 and not args.oracle and args.retriever == "bm25" and args.generator == "llm"
    if args.pipeline != "standard":
        if not use_pipeline or args.prompt_version is not None:
            raise ValueError("Adaptive pipelines require positive k, BM25, no oracle or prompt override")
        args.graph_dir = args.graph_dir or os.getenv("WIKI_GRAPH_DIR")
        root_dir = args.root_dir or os.getenv("PP_WIKIDUMP_PATH")
        index_path = args.index_path or os.getenv("WIKIDUMP_JSON_INDEX_PATH")
        if not all((root_dir, index_path)):
            raise ValueError("Set the Wikipedia paths (PP_WIKIDUMP_PATH / WIKIDUMP_JSON_INDEX_PATH or --root-dir / --index-path)")
        if args.pipeline == "dspy-evidence-qwen":
            # no search, so no hyperlink graph: reads saved DSPy supporting facts instead
            if not (args.dspy_preds and Path(args.dspy_preds).is_file()):
                raise ValueError("dspy-evidence-qwen requires --dspy-preds pointing at a DSPy preds.json")
        else:
            if not args.graph_dir:
                raise ValueError("Set --graph-dir or WIKI_GRAPH_DIR")
            if not all((Path(args.graph_dir) / f).is_file() for f in ("wiki_graph.npz", "node_ids.npy")):
                raise ValueError("Build the hyperlink graph first using evaluation/build_eval_graph.py")
        if args.pipeline in ("dspy-qwen", "dspy-evidence-qwen") and not args.adapter_dir:
            raise ValueError(f"{args.pipeline} requires --adapter-dir (local folder or Hugging Face repo id)")
        if args.pipeline == "aiso" and not (args.aiso_checkpoint and Path(args.aiso_checkpoint).is_file()):
            raise ValueError("AISO requires a trained --aiso-checkpoint file")
        from evaluation.pipeline_adapters import build_adaptive
        pipeline = build_adaptive(args, root_dir, index_path)
    elif use_pipeline:
        from evaluation.pipeline_setup import build_standard_pipeline
        root_dir = args.root_dir or os.getenv("PP_WIKIDUMP_PATH")
        index_path = args.index_path or os.getenv("WIKIDUMP_JSON_INDEX_PATH")
        if not root_dir or not index_path:
            raise EnvironmentError("Set PP_WIKIDUMP_PATH and WIKIDUMP_JSON_INDEX_PATH or pass CLI paths")
        _install_api_guard(args.min_interval, args.retries)
        pipeline = build_standard_pipeline(root_dir, index_path, args.prompt_version, args.temperature)
    else:
        # built before the retriever on purpose, the deberta/electra/roberta ones load a huggingface model here so a bad setup fails early
        # generator/ is not edited: the prompt version goes through LLMGenerator's own constructor arg
        # and the temperature is set on the instance afterwards
        if args.generator == "llm":
            from evaluation.llm_setup import build_llm_generator
            generator = build_llm_generator(args.k, args.oracle, args.prompt_version,
                                            args.temperature, args.min_interval, args.retries)
        else:
            from generator.generator_factory import generator_factory
            kwargs = {}
            if args.generator == "deberta":
                kwargs["adapter"] = None if args.deberta_adapter.lower() == "none" else args.deberta_adapter
            generator = generator_factory(args.generator, **kwargs)
        if args.generator == "llm" and args.temperature is not None:
            generator.temperature = args.temperature

        if args.k > 0 and not args.oracle:
            # imported here so closed-book and oracle runs don't need pyserini
            from pipeline.content_getter import ContentGetter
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
            # k=0 and oracle runs don't need a retriever
            retriever = None

    evaluator = HotpotQAEvaluator(retriever=retriever, generator=generator,
                                  k=args.k, out_dir=out_dir, oracle=args.oracle, pipeline=pipeline)
    examples = evaluator.load_examples(dev_path, limit=args.limit)
    # saved as config.json next to the results so keep it complete enough to rerun from, retriever is None for k=0
    config = {
        "run_name": args.run_name, "dataset": str(dev_path.resolve()), "split": args.split,
        "retriever": None if (args.k == 0 or args.oracle) else args.retriever,
        "generator": args.generator,
        "deberta_adapter": args.deberta_adapter if args.generator == "deberta" else None, "k": args.k, "oracle": args.oracle,
        "prompt_version": args.prompt_version, "temperature": args.temperature,
        "limit": args.limit, "num_examples": len(examples),
        "retrieval_paths": {key: os.getenv(key) for key in ("PP_WIKIDUMP_PATH", "WIKIDUMP_JSON_INDEX_PATH", "BM25_INDEX_PATH")},
        "root_dir_arg": args.root_dir, "index_path_arg": args.index_path,
        "pipeline": type(pipeline).__name__ if pipeline is not None else None,
        "setting": ("StandardBM25Pipeline.strategy" if pipeline is not None else
                    "oracle" if args.oracle else "closed-book" if args.k == 0 else "direct retriever + generator"),
    }
    if args.pipeline != "standard":
        config.update(pipeline=type(pipeline.pipeline).__name__, setting=type(pipeline.pipeline).__name__ + ".strategy",
                      adaptive={key: getattr(args, key) for key in ("pipeline", "graph_dir", "aiso_checkpoint", "aiso_model", "device", "max_steps", "max_hops", "k_per_hop", "dspy_model", "faiss_index", "adapter_dir", "dspy_preds")})
    if args.split == "dev":
        log_dev_run(out_dir, config)
        print(f"[dev ledger] this is Dev run #{dev_run_count()} - report prior Dev use in the paper")
    metrics = evaluator.run(examples, config=config, resume=args.resume, retry_errors=args.retry_errors)
    # print the summary so you don't have to open metrics.json, and check n_errors since a high number means failures are dragging scores down
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved evaluation artifacts to: {Path(out_dir).resolve()}")
    print("  metrics.json | breakdown.json | records.jsonl | predictions.json | config.json")


if __name__ == "__main__":
    main()
