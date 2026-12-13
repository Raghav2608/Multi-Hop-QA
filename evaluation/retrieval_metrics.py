"""Retrieval metrics against the HotpotQA gold supporting titles.

A multi-hop question needs all of its gold pages, so on top of recall@k there is
full-hit@k (every gold title is in the top k). Matching is on the normalised title,
which is why the pooled corpus keeps the original titles.
"""
from __future__ import annotations

from typing import Any, Iterable, Sequence

DEFAULT_CUTOFFS = (1, 2, 5, 10)


def norm_title(title: Any) -> str:
    return " ".join(str(title).lower().split())


def gold_titles(supporting_facts: Iterable[Sequence[Any]]) -> list[str]:
    """Unique gold titles, in the order they first appear."""
    seen: dict[str, None] = {}
    for fact in supporting_facts:
        if len(fact) >= 1:
            seen.setdefault(norm_title(fact[0]), None)
    return list(seen)


def retrieval_scores(retrieved_titles: Sequence[Any], gold: Sequence[str],
                     max_k: int, cutoffs: Sequence[int] = DEFAULT_CUTOFFS) -> dict[str, float]:
    """Retrieval metrics for one question. retrieved_titles has to be in rank order."""
    if not gold:
        return {}
    ranked = [norm_title(t) for t in retrieved_titles]
    # first rank (1-based) at which each gold title appears, None if never retrieved
    first_rank: dict[str, int | None] = {}
    for g in gold:
        first_rank[g] = next((i + 1 for i, t in enumerate(ranked) if t == g), None)
    out: dict[str, float] = {}
    ks = sorted({k for k in cutoffs if k <= max_k} | {max_k})
    for k in ks:
        hits = sum(1 for r in first_rank.values() if r is not None and r <= k)
        out[f"recall@{k}"] = hits / len(gold)
        out[f"full_hit@{k}"] = float(hits == len(gold))
    found = [r for r in first_rank.values() if r is not None]
    out["mrr_first_gold"] = 1.0 / min(found) if found else 0.0
    # 1 only if every gold page showed up somewhere in the retrieved list
    out["all_gold_found"] = float(len(found) == len(gold))
    return out
