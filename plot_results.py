"""Figures and a summary table from finished runs.

Reads each run's metrics.json and breakdown.json and writes png figures and
results_table.csv to the output folder. By default it plots the closed-book, pooled
BM25 and oracle runs.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEFAULT_RUNS = ["runs/closedbook", "runs/bm25_k5", "runs/oracle"]
DEFAULT_LABELS = ["Closed-book", "Pooled BM25 top-5 + LLM", "Oracle gold paragraphs"]
COLOURS = ["#9aa5b1", "#2f6fb0", "#3d9970", "#d98b2b", "#8e5ea2", "#c0504d"]


def load(run: str) -> tuple[dict, dict]:
    d = Path(run)
    metrics = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    bpath = d / "breakdown.json"
    breakdown = json.loads(bpath.read_text(encoding="utf-8")) if bpath.exists() else {}
    return metrics, breakdown


def ci_err(metrics: dict, key: str):
    # distance from the mean down to and up to the ci bounds, which is what yerr wants
    c = metrics.get("ci95", {}).get(key)
    v = metrics.get(key)
    if not c or v is None:
        return 0.0, 0.0
    return v - c["ci95_low"], c["ci95_high"] - v


def savefig(fig, out: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out / name, dpi=200)
    plt.close(fig)
    print("wrote", out / name)


def plot_overall(runs, labels, out):
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.8 / len(runs)
    # one bar per run inside each of the two groups (EM and F1)
    for i, ((m, _), lab) in enumerate(zip(runs, labels)):
        xs = [0 + i * width, 1 + i * width]
        vals = [100 * m["answer_em"], 100 * m["answer_f1"]]
        lo = [100 * ci_err(m, "answer_em")[0], 100 * ci_err(m, "answer_f1")[0]]
        hi = [100 * ci_err(m, "answer_em")[1], 100 * ci_err(m, "answer_f1")[1]]
        bars = ax.bar(xs, vals, width, yerr=[lo, hi], capsize=3, label=lab, color=COLOURS[i % len(COLOURS)])
        # put the number above the error bar so the two don't overlap
        for b, v, h in zip(bars, vals, hi):
            ax.text(b.get_x() + b.get_width() / 2, v + h + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks([0 + (len(runs) - 1) * width / 2, 1 + (len(runs) - 1) * width / 2])
    ax.set_xticklabels(["Answer EM", "Answer F1"])
    ax.set_ylabel("score (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Answer quality (95% bootstrap CI)")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    savefig(fig, out, "overall_em_f1.png")


def plot_by_type(runs, labels, out):
    types = sorted({t for _, b in runs for t in b.get("type", {})})
    if not types:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    width = 0.8 / len(runs)
    for ax, metric, title in zip(axes, ("answer_em", "answer_f1"), ("EM", "F1")):
        for i, ((m, b), lab) in enumerate(zip(runs, labels)):
            vals = [100 * b.get("type", {}).get(t, {}).get(metric, 0) for t in types]
            xs = [j + i * width for j in range(len(types))]
            ax.bar(xs, vals, width, label=lab, color=COLOURS[i % len(COLOURS)])
        ax.set_xticks([j + (len(runs) - 1) * width / 2 for j in range(len(types))])
        ax.set_xticklabels([f"{t}\n(n={runs[0][1]['type'][t]['n']})" if t in runs[0][1].get("type", {}) else t for t in types])
        ax.set_title(f"Answer {title} by question type")
        ax.set_ylim(0, 100)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("score (%)")
    axes[0].legend(fontsize=8, frameon=False)
    savefig(fig, out, "by_question_type.png")


def plot_retrieval(runs, labels, out):
    """recall@k and full-hit@k for every run that did real retrieval (skips closed-book and oracle)."""
    fig, ax = plt.subplots(figsize=(7, 4))
    plotted = False
    for i, ((m, _), lab) in enumerate(zip(runs, labels)):
        if not m.get("retrieval_enabled") or "oracle" in lab.lower():
            continue
        ks = sorted(int(k.split("@")[1]) for k in m if k.startswith("recall@"))
        if not ks:
            continue
        ax.plot(ks, [100 * m[f"recall@{k}"] for k in ks], marker="o", color=COLOURS[i % len(COLOURS)], label=f"{lab}: recall@k")
        ax.plot(ks, [100 * m[f"full_hit@{k}"] for k in ks], marker="s", linestyle="--",
                color=COLOURS[i % len(COLOURS)], label=f"{lab}: full-hit@k (all gold pages)")
        plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.set_xlabel("k (paragraphs retrieved)")
    ax.set_ylabel("%")
    ax.set_ylim(0, 100)
    ax.set_title("Retrieval over the pooled corpus")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    savefig(fig, out, "retrieval_recall.png")


def plot_conditional(runs, labels, out):
    """Answer EM when all gold pages were retrieved vs when some were missing (retrieval runs only)."""
    items = []
    for (m, b), lab in zip(runs, labels):
        cond = b.get("conditional_on_retrieval")
        if cond and m.get("retrieval_enabled") and "oracle" not in lab.lower():
            items.append((lab, cond))
    if not items:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, (lab, cond) in enumerate(items):
        names = ["all_gold_retrieved", "gold_missing"]
        vals = [100 * cond.get(n, {}).get("answer_em", 0) for n in names]
        ns = [cond.get(n, {}).get("n", 0) for n in names]
        xs = [0 + i * 0.4, 1 + i * 0.4]
        bars = ax.bar(xs, vals, 0.4, label=lab, color=COLOURS[(i + 1) % len(COLOURS)])
        for b_, v, n in zip(bars, vals, ns):
            ax.text(b_.get_x() + b_.get_width() / 2, v + 1.5, f"{v:.1f}\n(n={n})", ha="center", fontsize=8)
    ax.set_xticks([0.2 * (len(items) - 1) + 0, 1 + 0.2 * (len(items) - 1)])
    ax.set_xticklabels(["all gold pages retrieved", "some gold page missing"])
    ax.set_ylabel("answer EM (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Does retrieval success drive answer accuracy?")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    savefig(fig, out, "answer_vs_retrieval_success.png")


def write_table(runs, labels, out):
    keys = ["answer_em", "answer_f1", "recall@5", "full_hit@5", "n", "n_errors", "n_api_errors", "mean_latency_s", "wall_time_s_total"]
    with (out / "results_table.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["system", *keys, "em_ci95_low", "em_ci95_high", "f1_ci95_low", "f1_ci95_high"])
        for (m, _), lab in zip(runs, labels):
            ci = m.get("ci95", {})
            w.writerow([lab, *[m.get(k, "") for k in keys],
                        ci.get("answer_em", {}).get("ci95_low", ""), ci.get("answer_em", {}).get("ci95_high", ""),
                        ci.get("answer_f1", {}).get("ci95_low", ""), ci.get("answer_f1", {}).get("ci95_high", "")])
    print("wrote", out / "results_table.csv")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    p.add_argument("--labels", nargs="+", default=None)
    p.add_argument("--out", default="runs/figures")
    a = p.parse_args()
    labels = a.labels or (DEFAULT_LABELS if a.runs == DEFAULT_RUNS else [Path(r).name for r in a.runs])
    if len(labels) != len(a.runs):
        raise SystemExit("--labels must match --runs one to one")
    runs = [load(r) for r in a.runs]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plot_overall(runs, labels, out)
    plot_by_type(runs, labels, out)
    plot_retrieval(runs, labels, out)
    plot_conditional(runs, labels, out)
    write_table(runs, labels, out)


if __name__ == "__main__":
    main()
