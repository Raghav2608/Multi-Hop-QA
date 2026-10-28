"""
Quick test for ElectraLarge (VMware/electra-large-mrqa) on the HotpotQA dev set.

Uses the paragraphs that ship with each dev question as the "retrieved" context, so no
retriever / wiki index is needed. By default only the gold supporting-fact paragraphs are
passed (oracle retrieval), taken from the distractor dev set since the fullwiki context
doesn't always contain them.

Defaults need no arguments - the distractor dev parquet is downloaded to data/ on first run.
Works from any directory, e.g. from the repo root:
    python generator/tests/test_electra_large.py

Other options:
    python generator/tests/test_electra_large.py --n 50                   # more questions
    python generator/tests/test_electra_large.py --no-gold                # all 10 paragraphs, not just gold
    python generator/tests/test_electra_large.py --data hotpot_dev_fullwiki_v1.json --no-gold
Dev files (the HF test split has no answers, so it can't be scored):
    https://huggingface.co/datasets/hotpotqa/hotpot_qa  ->  {distractor,fullwiki}/validation-00000-of-00001.parquet
    http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_{distractor,fullwiki}_v1.json
"""
import argparse
import json
import re
import string
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

# generator/tests/ -> repo root, so `generator.*` / `retriever.*` imports resolve from anywhere
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from retriever.base_retriever import Document, RetrievalResult
from generator.base_generator import Response
from generator.electra_large import ElectraLarge

DEFAULT_MODEL = "VMware/electra-large-mrqa"
DEFAULT_DATA = REPO_ROOT / "data" / "hotpot_dev_distractor_validation.parquet"
DEFAULT_DATA_URL = ("https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/"
                    "distractor/validation-00000-of-00001.parquet")
DEFAULT_OUT = REPO_ROOT / "runs" / "electra_mrqa_gold_pred.json"


# --- official HotpotQA answer normalisation / EM / F1 ---

def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred, gold):
    return float(normalize_answer(pred) == normalize_answer(gold))


def f1(pred, gold):
    p, g = normalize_answer(pred), normalize_answer(gold)
    if p in ("yes", "no", "noanswer") or g in ("yes", "no", "noanswer"):
        if p != g:
            return 0.0
    p_toks, g_toks = p.split(), g.split()
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(p_toks)
    recall = num_same / len(g_toks)
    return 2 * precision * recall / (precision + recall)


# --- helpers ---

def ensure_default_data(path):
    """download the distractor dev parquet (~27MB) the first time it's needed"""
    path = Path(path)
    if path.exists() or path != DEFAULT_DATA:
        return
    print(f"downloading HotpotQA distractor dev set to {path}...")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(DEFAULT_DATA_URL, tmp)
    tmp.replace(path)


def load_examples(path, n):
    """official JSON, or the HuggingFace parquet (hotpotqa/hotpot_qa, fullwiki/validation),
    returned in the official JSON layout"""
    if Path(path).suffix != ".parquet":
        with open(path, encoding="utf-8") as f:
            return json.load(f)[:n]

    import pandas as pd
    rows = pd.read_parquet(path).head(n).to_dict("records")
    return [
        {
            "_id": r["id"],
            "question": r["question"],
            "answer": r["answer"],
            "type": r["type"],
            "supporting_facts": [
                [title, int(sent_id)]
                for title, sent_id in zip(r["supporting_facts"]["title"], r["supporting_facts"]["sent_id"])
            ],
            "context": [
                [title, list(sents)]
                for title, sents in zip(r["context"]["title"], r["context"]["sentences"])
            ],
        }
        for r in rows
    ]


def to_context(example, gold_only=False):
    """hotpot context [[title, [sentences]], ...] -> list[RetrievalResult], first = most relevant.
    gold_only keeps just the paragraphs named in supporting_facts (oracle retrieval)"""
    paragraphs = example["context"]
    if gold_only:
        gold_titles = {title for title, _ in example["supporting_facts"]}
        paragraphs = [p for p in paragraphs if p[0] in gold_titles]
    n = len(paragraphs)
    return [
        RetrievalResult(
            document=Document(id=title, text=" ".join(sents), metadata={"title": title}),
            score=float(n - rank),
        )
        for rank, (title, sents) in enumerate(paragraphs)
    ]


def answer_text(output):
    if isinstance(output, Response):
        output = output.body
    if isinstance(output, dict):
        output = output.get("answer", "")
    return "" if output is None else str(output).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DEFAULT_DATA),
                        help="dev set .json or .parquet (default: distractor dev, auto-downloaded)")
    parser.add_argument("--n", type=int, default=10, help="number of questions to run")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HF checkpoint")
    parser.add_argument("--gold", action=argparse.BooleanOptionalAction, default=True,
                        help="only pass the supporting-fact paragraphs (default on; use the distractor "
                             "split, fullwiki context doesn't always contain them)")
    args = parser.parse_args()

    ensure_default_data(args.data)
    examples = load_examples(args.data, args.n)
    if not all(isinstance(ex["answer"], str) for ex in examples):
        sys.exit("dataset has no gold answers (is this the test split?) - use the dev/validation split")

    print(f"loading {args.model}...")
    generator = ElectraLarge(model_name=args.model)

    predictions, ems, f1s = {}, [], []
    for i, ex in enumerate(examples):
        context = to_context(ex, gold_only=args.gold)
        start = time.perf_counter()
        try:
            pred = answer_text(generator.generate(ex["question"], context))
        except Exception as e:
            print(f"[{i}] {ex['_id']} ERROR {type(e).__name__}: {e}")
            pred = ""
        latency = time.perf_counter() - start

        predictions[ex["_id"]] = pred
        ems.append(exact_match(pred, ex["answer"]))
        f1s.append(f1(pred, ex["answer"]))
        print(f"[{i}] ({ex['type']}, {len(context)} paras, {latency:.1f}s) Q: {ex['question']}")
        print(f"     gold: {ex['answer']!r} | pred: {pred!r} | EM={ems[-1]:.0f} F1={f1s[-1]:.2f}")

    print(f"\nEM: {sum(ems) / len(ems):.4f}  F1: {sum(f1s) / len(f1s):.4f}  (n={len(examples)})")

    # official prediction format; sp left empty since this generator doesn't predict supporting facts
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"answer": predictions, "sp": {}}, f, indent=2, ensure_ascii=False)
    print(f"predictions written to {out}")


if __name__ == "__main__":
    main()
