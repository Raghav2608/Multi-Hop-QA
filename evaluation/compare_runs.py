"""Compare two runs, or summarise repeated runs, from the saved records.jsonl files.

"pair" compares two systems on their shared questions (bootstrap CI, McNemar, wins/ties/losses).
"repeats" gives the mean and std over repeated runs of one config, i.e. the llm run-to-run noise.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from evaluation.stats import bootstrap_ci, mcnemar_exact, paired_bootstrap, run_variance

METRICS = ("answer_em", "answer_f1", "full_hit@5", "full_hit@10")


def load_records(run_dir: str | Path) -> dict[str, dict[str, Any]]:
    path = Path(run_dir) / "records.jsonl"
    if not path.is_file() and path.with_suffix(".jsonl.gz").is_file():
        # large runs are committed gzipped (e.g. runs/fullwiki/dev/bm25_k5)
        import gzip
        opener = gzip.open(path.with_suffix(".jsonl.gz"), "rt", encoding="utf-8")
    else:
        opener = path.open(encoding="utf-8")
    with opener as f:
        return {r["id"]: r for r in (json.loads(line) for line in f if line.strip())}


def compare_pair(dir_a: str | Path, dir_b: str | Path, metrics=METRICS, n_boot: int = 10_000) -> dict[str, Any]:
    a, b = load_records(dir_a), load_records(dir_b)
    ids = sorted(set(a) & set(b))
    if not ids:
        raise ValueError("the two runs share no question ids")
    out: dict[str, Any] = {"A": str(dir_a), "B": str(dir_b), "n_shared": len(ids),
                           "n_only_in_A": len(set(a) - set(b)), "n_only_in_B": len(set(b) - set(a)),
                           "overall": {}, "by_type": {}}
    for m in metrics:
        if not all(m in a[i]["scores"] and m in b[i]["scores"] for i in ids):
            continue
        xa = [a[i]["scores"][m] for i in ids]
        xb = [b[i]["scores"][m] for i in ids]
        entry = {"A": dict(zip(("mean", "ci95_low", "ci95_high"), bootstrap_ci(xa, n_boot))),
                 "B": dict(zip(("mean", "ci95_low", "ci95_high"), bootstrap_ci(xb, n_boot))),
                 "B_minus_A": paired_bootstrap(xa, xb, n_boot)}
        if m == "answer_em":  # mcnemar needs a right/wrong value per question
            entry["mcnemar_exact"] = mcnemar_exact([v == 1.0 for v in xa], [v == 1.0 for v in xb])
        out["overall"][m] = entry
    # split by question type, to see if the gap sits in bridge or comparison questions
    types = sorted({a[i]["example_metadata"].get("type", "unknown") for i in ids})
    for t in types:
        t_ids = [i for i in ids if a[i]["example_metadata"].get("type", "unknown") == t]
        out["by_type"][t] = {"n": len(t_ids)}
        for m in ("answer_em", "answer_f1"):
            if all(m in a[i]["scores"] and m in b[i]["scores"] for i in t_ids):
                out["by_type"][t][m] = paired_bootstrap([a[i]["scores"][m] for i in t_ids],
                                                        [b[i]["scores"][m] for i in t_ids], n_boot)
    return out


def summarise_repeats(run_dirs: list[str | Path]) -> dict[str, Any]:
    per_metric: dict[str, list[float]] = {}
    for d in run_dirs:
        metrics = json.loads((Path(d) / "metrics.json").read_text(encoding="utf-8"))
        for k, v in metrics.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                per_metric.setdefault(k, []).append(float(v))
    return {k: run_variance(v) for k, v in per_metric.items() if k in METRICS or k.startswith(("answer_", "recall@"))}


def format_pair(result: dict[str, Any]) -> str:
    lines = [f"A = {result['A']}", f"B = {result['B']}", f"shared questions: {result['n_shared']}", ""]
    lines.append("| metric | A [95% CI] | B [95% CI] | B-A [95% CI] | p (bootstrap) | W/T/L |")
    lines.append("|---|---|---|---|---|---|")
    for m, e in result["overall"].items():
        d = e["B_minus_A"]
        lines.append(f"| {m} | {e['A']['mean']:.3f} [{e['A']['ci95_low']:.3f}, {e['A']['ci95_high']:.3f}] "
                     f"| {e['B']['mean']:.3f} [{e['B']['ci95_low']:.3f}, {e['B']['ci95_high']:.3f}] "
                     f"| {d['delta']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] | {d['p_value']:.4f} "
                     f"| {d['wins']}/{d['ties']}/{d['losses']} |")
    if "answer_em" in result["overall"] and "mcnemar_exact" in result["overall"]["answer_em"]:
        mc = result["overall"]["answer_em"]["mcnemar_exact"]
        lines += ["", f"McNemar exact on EM: A-only correct={mc['a_only']}, B-only correct={mc['b_only']}, p={mc['p_value']:.4f}"]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("pair"); sp.add_argument("a"); sp.add_argument("b")
    sp.add_argument("--out"); sp.add_argument("--n-boot", type=int, default=10_000)
    sr = sub.add_parser("repeats"); sr.add_argument("dirs", nargs="+"); sr.add_argument("--out")
    args = p.parse_args()
    if args.cmd == "pair":
        res = compare_pair(args.a, args.b, n_boot=args.n_boot)
        print(format_pair(res))
    else:
        res = summarise_repeats(args.dirs)
        for k, v in res.items():
            print(f"{k}: mean={v['mean']:.4f} std={v['std']:.4f} min={v['min']:.4f} max={v['max']:.4f} (runs={v['runs']})")
    if args.out:
        out = Path(args.out)
        out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        if args.cmd == "pair":  # keep a readable table next to the json
            out.with_suffix(".md").write_text(format_pair(res) + "\n", encoding="utf-8")
            print(f"\nsaved {out} and {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
