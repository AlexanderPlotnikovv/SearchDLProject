"""Per-query metrics for Quora's binary judgments and exact-neighbor rankings."""

from collections.abc import Sequence, Set
from math import log2

import numpy as np


def _top(ranked: Sequence[str], k: int) -> Sequence[str]:
    """Fail on duplicate IDs rather than rewarding a document twice."""
    if k < 1:
        raise ValueError("k must be positive")
    top = ranked[:k]
    if len(set(top)) != len(top):
        raise ValueError("Duplicate document ID in ranking")
    return top


def precision_at_1(ranked: Sequence[str], relevant: Set[str]) -> float:
    """Return one for a relevant first result and zero for a miss or empty ranking."""
    return float(len(ranked) > 0 and ranked[0] in relevant)


def ndcg_at_k(ranked: Sequence[str], relevant: Set[str], k: int = 10) -> float:
    """Binary nDCG. The ideal ranking includes positives missed by retrieval."""
    top = _top(ranked, k)
    ideal = sum(1 / log2(i + 2) for i in range(min(k, len(relevant))))
    dcg = sum(1 / log2(i + 2) for i, doc in enumerate(top) if doc in relevant)
    return dcg / ideal if ideal else 0.0


def reciprocal_rank_at_k(ranked: Sequence[str], relevant: Set[str], k: int = 10) -> float:
    """Average this first-hit reciprocal rank over all queries to obtain MRR."""
    for rank, doc in enumerate(_top(ranked, k), 1):
        if doc in relevant:
            return 1 / rank
    return 0.0


def recall_at_k(ranked: Sequence[str], relevant: Set[str], k: int = 50) -> float:
    """Fraction of all known positive IDs found in the candidate pool."""
    found = set(_top(ranked, k)) & relevant
    return len(found) / len(relevant) if relevant else 0.0


def ann_recall_at_k(approx: Sequence[str], exact: Sequence[str], k: int = 100) -> float:
    """Compare approximate neighbors to Flat with the same self-exclusion."""
    neighbors = set(_top(exact, k))
    if not neighbors:
        raise ValueError("Empty Flat reference")
    return recall_at_k(approx, neighbors, k)


def percentiles_ms(samples: Sequence[float]) -> dict[str, float]:
    """Linear p50 and p95 of individual measurements in milliseconds."""
    times = np.asarray(samples, dtype=float)
    if times.ndim != 1 or not times.size or not np.isfinite(times).all() or (times < 0).any():
        raise ValueError("Expected finite nonnegative durations")
    p50, p95 = np.percentile(times, [50, 95])
    return {"p50": float(p50), "p95": float(p95)}
