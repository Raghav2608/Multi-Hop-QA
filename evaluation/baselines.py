"""Baseline metrics: re-scores the notebook runs and sets up the held-out split for the llm baselines.

rescore reads the *_responses.csv files the Kaggle notebooks saved in runs/*/predictions/,
scores every prediction again with the official HotpotQA functions and adds what the
notebooks did not report: bootstrap CIs, paired differences, yes/no vs span and question
type splits, and a check that the notebook's own EM/F1 columns match the official scorer.

split cuts the held-out part off train (train_fit.json and train_heldout.json), and
commands prints the evaluate_hotpotqa.py commands for the llm baselines.

The notebook runs give the reader the 10 distractor-setting paragraphs, so they measure the
reader with good context, not retrieval.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent   # this file lives in evaluation/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation import hotpot_official as official  # noqa: E402
from evaluation.stats import bootstrap_ci, mcnemar_exact, paired_bootstrap  # noqa: E402

OUT_DEFAULT = ROOT / "runs" / "baselines"


# --------------------------------------------------------------------------------------
# 1. re-score existing notebook predictions
# --------------------------------------------------------------------------------------
def _score_row(pred: Any, gold: Any) -> tuple[float, float]:
    m = {"em": 0.0, "f1": 0.0, "prec": 0.0, "recall": 0.0}
    official.update_answer(m, "" if pred != pred or pred is None else str(pred), str(gold))
    return m["em"], m["f1"]


def find_response_files(runs_dir: Path) -> list[Path]:
    return sorted(Path(p) for p in glob.glob(str(runs_dir / "**" / "predictions" / "*_responses*.csv"), recursive=True))


def load_response_file(path: Path):
    import pandas as pd
    df = pd.read_csv(path, keep_default_na=False)
    df["pred"] = df["pred"].astype(str)
    df["gold"] = df["gold"].astype(str)
    scores = [_score_row(p, g) for p, g in zip(df["pred"], df["gold"])]
    df["em_official"] = [s[0] for s in scores]
    df["f1_official"] = [s[1] for s in scores]
    df["answer_kind"] = np.where(df["gold"].str.lower().isin(["yes", "no"]), "yes/no", "span")
    return df


def context_label(path: Path) -> str:
    """The notebooks name the secondary (gold + equal distractors) runs *_match_gold_*."""
    return "gold+equal distractors (secondary)" if "match_gold" in path.name else "all 10 paragraphs (distractor setting)"


def rescore(runs_dir: Path, out_dir: Path, n_boot: int = 10_000) -> dict[str, Any]:
    files = find_response_files(runs_dir)
    if not files:
        raise SystemExit(f"no *_responses*.csv under {runs_dir}/**/predictions/")
    # one dataframe per (model, context) pair, plus the table rows and any warnings
    rows, frames, warnings = [], {}, []
    for path in files:
        df = load_response_file(path)
        model = str(df["model"].iloc[0]) if "model" in df else path.stem
        ctx = context_label(path)
        key = (model, ctx)
        if key in frames:  # same model saved in two run folders, keep the larger run
            if len(df) <= len(frames[key]):
                continue
        frames[key] = df
        # the notebook's own columns should agree with the official scorer, if not the csv is stale
        if "f1" in df:
            gap = float(np.abs(df["f1"].astype(float) - df["f1_official"]).max())
            if gap > 1e-6:
                warnings.append(f"{path.name}: notebook f1 differs from official scorer by up to {gap:.4f}")
    for (model, ctx), df in sorted(frames.items()):
        em = bootstrap_ci(df["em_official"], n_boot)
        f1 = bootstrap_ci(df["f1_official"], n_boot)
        row = {"model": model, "context": ctx, "n": len(df),
               "EM": round(100 * em[0], 2), "EM_ci95": [round(100 * em[1], 2), round(100 * em[2], 2)],
               "F1": round(100 * f1[0], 2), "F1_ci95": [round(100 * f1[1], 2), round(100 * f1[2], 2)]}
        for col, vals in (("type", df["type"].unique()), ("answer_kind", df["answer_kind"].unique())):
            for v in sorted(vals):
                sub = df[df[col] == v]
                row[f"EM[{v}]"] = round(100 * sub["em_official"].mean(), 2)
                row[f"F1[{v}]"] = round(100 * sub["f1_official"].mean(), 2)
                row[f"n[{v}]"] = int(len(sub))
        if "api_error" in df:
            row["api_errors"] = int((df["api_error"].astype(str).str.len() > 0).sum())
        if "prompt_tokens" in df:
            row["prompt_tokens_total"] = int(df["prompt_tokens"].replace("", 0).astype(float).sum())
        rows.append(row)

    # paired comparisons on the all-10-paragraph runs (same questions, same context)
    main = {m: df.set_index("id") for (m, c), df in frames.items() if c.startswith("all 10")}
    pairs = []
    names = list(main)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ids = sorted(set(main[a].index) & set(main[b].index))
            if not ids:
                continue
            xa, xb = main[a].loc[ids, "f1_official"].tolist(), main[b].loc[ids, "f1_official"].tolist()
            ea, eb = main[a].loc[ids, "em_official"].tolist(), main[b].loc[ids, "em_official"].tolist()
            pairs.append({"A": a, "B": b, "n_shared": len(ids),
                          "F1_B_minus_A": paired_bootstrap(xa, xb, n_boot),
                          "EM_B_minus_A": paired_bootstrap(ea, eb, n_boot),
                          "EM_mcnemar": mcnemar_exact([v == 1 for v in ea], [v == 1 for v in eb])})
    report = {"note": "Reader-only baselines: the 10 distractor-setting paragraphs are GIVEN to the reader; "
                      "supporting-fact and joint metrics are not defined because no supporting facts are predicted.",
              "models": rows, "paired": pairs, "warnings": warnings}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "reader_baselines.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "reader_baselines.md").write_text(format_reader_table(rows, pairs, warnings), encoding="utf-8")
    print(format_reader_table(rows, pairs, warnings))
    print(f"\nwrote {out_dir / 'reader_baselines.json'} and reader_baselines.md")
    return report


def format_reader_table(rows, pairs, warnings) -> str:
    lines = ["| Model | Context given | n | EM (95% CI) | F1 (95% CI) | yes/no F1 | span F1 |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['context']} | {r['n']} | {r['EM']} [{r['EM_ci95'][0]}, {r['EM_ci95'][1]}] "
                     f"| {r['F1']} [{r['F1_ci95'][0]}, {r['F1_ci95'][1]}] | {r.get('F1[yes/no]', '-')} | {r.get('F1[span]', '-')} |")
    if pairs:
        lines += ["", "Paired F1 differences (B - A, same questions, paired bootstrap):", "",
                  "| A | B | n | dF1 (95% CI) | wins/ties/losses | EM McNemar p |", "|---|---|---|---|---|---|"]
        for p in pairs:
            d = p["F1_B_minus_A"]
            wtl = f"{d.get('wins', '-')}/{d.get('ties', '-')}/{d.get('losses', '-')}"
            lines.append(f"| {p['A']} | {p['B']} | {p['n_shared']} | {100 * d['delta']:+.2f} "
                         f"[{100 * d['ci_low']:+.2f}, {100 * d['ci_high']:+.2f}] | {wtl} | {p['EM_mcnemar'].get('p_value', float('nan')):.3g} |")
    for w in warnings:
        lines.append(f"\nWARNING: {w}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# 2. held-out split of train + the commands for the llm baselines
# --------------------------------------------------------------------------------------
def llm_commands(dev: str | None, heldout: Path) -> str:
    dev_p = dev or "<hotpot_dev_distractor_v1.json>"
    return f"""
Baselines that need the Mistral API (set MISTRAL_API_KEY in .env). Tune/debug on train_heldout, run Dev once, with --final:

  # no retrieval (closed-book)         lower bound
  python evaluate_hotpotqa.py --dev {heldout} --split train_heldout --k 0 --generator llm --run-name closedbook
  # existing bm25 pipeline top-5 + LLM   the retrieval baseline
  python evaluate_hotpotqa.py --dev {heldout} --split train_heldout --retriever bm25 --k 5 --generator llm --run-name bm25_k5
  # oracle gold paragraphs + LLM       upper bound for the reader
  python evaluate_hotpotqa.py --dev {heldout} --split train_heldout --oracle --generator llm --run-name oracle
  # final, once the method is frozen
  python evaluate_hotpotqa.py --dev {dev_p} --split dev --final --retriever bm25 --k 5 --generator llm --run-name final_bm25_k5

Add --limit 50 first as a smoke test. Compare runs with: python -m evaluation.compare_runs pair runs/<a> runs/<b>
"""


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["rescore", "split", "commands"])
    p.add_argument("--train", help="hotpot_train_v1.1.json (distractor format)")
    p.add_argument("--dev", help="hotpot_dev_distractor_v1.json")
    p.add_argument("--runs-dir", default=str(ROOT / "runs"))
    p.add_argument("--out", default=str(OUT_DEFAULT))
    p.add_argument("--split-dir", default=str(ROOT / "splits"), help="where train_fit.json and train_heldout.json go")
    p.add_argument("--n-boot", type=int, default=10_000)
    a = p.parse_args(argv)
    if a.cmd == "rescore":
        rescore(Path(a.runs_dir), Path(a.out), a.n_boot)
    elif a.cmd == "split":
        if not a.train:
            raise SystemExit("--train is required")
        from evaluation.splits import split_train
        print("split:", split_train(a.train, Path(a.split_dir)))
    else:
        print(llm_commands(a.dev, Path(a.split_dir) / "train_heldout.json"))


if __name__ == "__main__":
    main()
