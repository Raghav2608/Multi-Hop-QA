"""Stats helpers for comparing systems: bootstrap CIs, paired tests and run-to-run variance.

Systems are compared question by question on the same questions (paired bootstrap and
McNemar), following Dror et al. 2018 and Berg-Kirkpatrick et al. 2012.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def bootstrap_ci(values: Sequence[float], n_boot: int = 10_000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float, float]:
    """Percentile bootstrap CI of the mean over questions, returns (mean, low, high)."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return (float(arr.mean()), float(np.quantile(means, alpha / 2)),
            float(np.quantile(means, 1 - alpha / 2)))


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n_boot: int = 10_000,
                     alpha: float = 0.05, seed: int = 0) -> dict[str, float]:
    """Paired bootstrap of mean(b) - mean(a) over the same questions, plus wins/ties/losses.

    p_value is two-sided: the share of resamples on the wrong side of zero, doubled.
    If the CI leaves out 0 the gap is significant at the chosen alpha.
    """
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.shape != y.shape:
        raise ValueError("paired bootstrap needs equal-length score lists")
    d = y - x
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    deltas = d[idx].mean(axis=1)
    p_le = float((deltas <= 0).mean())
    p_ge = float((deltas >= 0).mean())
    return {
        "delta": float(d.mean()),
        "ci_low": float(np.quantile(deltas, alpha / 2)),
        "ci_high": float(np.quantile(deltas, 1 - alpha / 2)),
        "p_value": float(min(1.0, 2 * min(p_le, p_ge))),
        "wins": int((d > 0).sum()), "ties": int((d == 0).sum()), "losses": int((d < 0).sum()),
        "n": int(d.size),
    }


def mcnemar_exact(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> dict[str, float]:
    """Exact McNemar test on per-question correctness for two systems.

    b = A right and B wrong, c = A wrong and B right. The exact binomial version also
    works when b + c is small.
    """
    ca, cb = np.asarray(correct_a, dtype=bool), np.asarray(correct_b, dtype=bool)
    if ca.shape != cb.shape:
        raise ValueError("McNemar needs equal-length correctness lists")
    b = int((ca & ~cb).sum())
    c = int((~ca & cb).sum())
    n = b + c
    if n == 0:
        return {"a_only": b, "b_only": c, "p_value": 1.0}
    k = min(b, c)
    # two-sided exact binomial with p = 0.5
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return {"a_only": b, "b_only": c, "p_value": float(min(1.0, 2 * tail))}


def run_variance(per_run_scores: Sequence[float]) -> dict[str, float]:
    """Mean, sample std, min and max of one metric over repeated runs of the same config.

    This is the llm run-to-run noise (Atil et al. 2024), which is a different thing from
    the question-sampling uncertainty that bootstrap_ci covers.
    """
    arr = np.asarray(per_run_scores, dtype=float)
    return {"mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
            "min": float(arr.min()), "max": float(arr.max()), "runs": int(arr.size)}
