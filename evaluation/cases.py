"""Error taxonomy and case-study export built from a run's records.jsonl.

Gives a table of failure categories and a markdown file of example questions for the
report. With a second run it also lists where B wins and loses against A. The categories
are assigned by simple rules, so they are only a rough guide.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from evaluation.compare_runs import load_records
from evaluation.hotpot_official import normalize_answer


def tag(record: dict[str, Any]) -> str:
    """One failure category per question (the categories do not overlap)."""
    s = record["scores"]
    if s.get("answer_em") == 1.0:
        return "correct"
    if record.get("error") and "Answer:" not in str(record["error"]):
        return "system_error"            # api failure or no passages given
    if not str(record.get("prediction", "")).strip():
        return "empty_answer"
    gold, pred = normalize_answer(record["gold"]), normalize_answer(record["prediction"])
    if gold and pred and (gold in pred or pred in gold):
        return "format_or_span_mismatch"  # right content but a different span, so EM is too strict and F1 is partial
    if s.get("answer_f1", 0.0) >= 0.5:
        return "partial_overlap"
    if "all_gold_found" in s:
        if s["all_gold_found"] == 0.0:
            some = s.get("recall@10", s.get("recall@5", 0.0)) > 0
            return "retrieval_partial_miss" if some else "retrieval_total_miss"
        return "reader_error_gold_retrieved"
    return "wrong_unknown_retrieval"      # no retrieval was run (k=0)


def taxonomy(records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(tag(r) for r in records.values())
    n = len(records)
    return {"n": n, "counts": dict(counts), "fractions": {k: v / n for k, v in counts.items()}}


def _fmt(r: dict[str, Any], other: dict[str, Any] | None = None) -> str:
    gold_titles = sorted({str(f[0]) for f in r["gold_supporting_facts"]})
    got = [d["title"] for d in r["retrieved"]][:10]
    lines = [f"**Q ({r['id']}, {r['example_metadata'].get('type')}/{r['example_metadata'].get('level')}):** {r['question']}",
             f"- gold: `{r['gold']}` | prediction: `{r['prediction']}` | tag: {tag(r)}"]
    if other is not None:
        lines.append(f"- other system prediction: `{other['prediction']}` | tag: {tag(other)}")
    lines.append(f"- gold pages: {gold_titles}")
    lines.append(f"- retrieved top-{len(got)}: {got}")
    return "\n".join(lines)


def export(run_a: str, run_b: str | None, out: str, per_category: int = 3, seed: int = 0) -> dict[str, Any]:
    a = load_records(run_a)
    b = load_records(run_b) if run_b else None
    rng = random.Random(seed)
    md = [f"# Case studies for {run_a}", ""]
    tx = taxonomy(a)
    md += ["## Error taxonomy", "", "| category | n | share |", "|---|---|---|"]
    for k, v in sorted(tx["counts"].items(), key=lambda kv: -kv[1]):
        md.append(f"| {k} | {v} | {v / tx['n']:.1%} |")
    md.append("")
    by_cat: dict[str, list[str]] = {}
    for i, r in a.items():
        by_cat.setdefault(tag(r), []).append(i)
    for cat, ids in sorted(by_cat.items()):
        if cat == "correct":
            continue
        md += [f"## {cat} (n={len(ids)}, showing {min(per_category, len(ids))} random)", ""]
        for i in rng.sample(sorted(ids), min(per_category, len(ids))):
            md += [_fmt(a[i], b[i] if b and i in b else None), ""]
    if b:
        shared = sorted(set(a) & set(b))
        b_only = [i for i in shared if a[i]["scores"]["answer_em"] == 0 and b[i]["scores"]["answer_em"] == 1]
        a_only = [i for i in shared if a[i]["scores"]["answer_em"] == 1 and b[i]["scores"]["answer_em"] == 0]
        md += [f"## B right, A wrong (n={len(b_only)})", ""]
        for i in rng.sample(b_only, min(per_category, len(b_only))):
            md += [_fmt(a[i], b[i]), ""]
        md += [f"## A right, B wrong (n={len(a_only)})", ""]
        for i in rng.sample(a_only, min(per_category, len(a_only))):
            md += [_fmt(a[i], b[i]), ""]
    Path(out).write_text("\n".join(md), encoding="utf-8")
    return tx


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run"); p.add_argument("--other"); p.add_argument("--out", default="cases.md")
    p.add_argument("--per-category", type=int, default=3)
    args = p.parse_args()
    print(json.dumps(export(args.run, args.other, args.out, args.per_category), indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
