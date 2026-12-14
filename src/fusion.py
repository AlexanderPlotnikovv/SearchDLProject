"""Combine lexical and dense rankings using reciprocal rank fusion."""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from .search import Hit


@dataclass(frozen=True)
class FusedHit:
    """A candidate with its fused score and one-based positions in each ranking."""

    row_id: int
    doc_id: str
    rrf_score: float
    bm25_rank: int | None
    dense_rank: int | None
    rrf_rank: int


def fuse(
    bm25: Sequence[Hit], dense: Sequence[Hit], *, limit: int = 50,
) -> list[FusedHit]:
    """Sum 1 / (60 + rank) for each row and break ties by ascending row ID.

    Only the first position of a row in each branch contributes. A missing
    branch rank is recorded as None. Both branches must use the same ID map.
    """
    if limit < 1:
        raise ValueError("limit must be positive")

    doc_ids: dict[int, str] = {}
    # Keep exact sums until sorting so rounding cannot break a tie.
    scores: dict[int, Fraction] = {}
    bm25_ranks: dict[int, int] = {}
    dense_ranks: dict[int, int] = {}
    for hits, ranks in ((bm25, bm25_ranks), (dense, dense_ranks)):
        for rank, hit in enumerate(hits, start=1):
            row = hit.row_id
            if doc_ids.setdefault(row, hit.doc_id) != hit.doc_id:
                raise ValueError(f"Conflicting document IDs for row {row}")
            if row not in ranks:
                ranks[row] = rank
                scores[row] = scores.get(row, 0) + Fraction(1, 60 + rank)

    rows = sorted(scores, key=lambda row: (-scores[row], row))
    return [
        FusedHit(
            row, doc_ids[row], float(scores[row]), bm25_ranks.get(row), dense_ranks.get(row), rank,
        )
        for rank, row in enumerate(rows[:limit], start=1)
    ]
