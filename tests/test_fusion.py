"""Offline checks for reciprocal rank fusion."""

import pytest

from src.fusion import FusedHit, fuse
from src.search import Hit


def test_fusion() -> None:
    """Combine positions across branches and preserve the original string IDs."""
    bm25 = [Hit(7, "9", 100.0), Hit(2, "09", 3.0)]
    dense = [Hit(2, "09", 0.8), Hit(4, "31", 0.6)]
    assert fuse(bm25, dense) == [
        FusedHit(2, "09", (61 + 62) / (61 * 62), 2, 1, 1),
        FusedHit(7, "9", 1 / 61, 1, None, 2),
        FusedHit(4, "31", 1 / 62, None, 2, 3),
    ]


def test_tie_at_cutoff() -> None:
    """Resolve equal scores by row ID before applying the limit."""
    a, b = Hit(8, "01", 1.0), Hit(0, "72", 1.0)
    assert fuse([a, b], [b, a], limit=1) == [
        FusedHit(0, "72", (61 + 62) / (61 * 62), 2, 1, 1)
    ]


def test_equal_sums() -> None:
    """1/72 + 1/88 and 1/66 + 1/99 both equal 5/198."""
    a, b = Hit(0, "a", 1.0), Hit(1, "b", 1.0)
    bm25 = [Hit(i, str(i), 1.0) for i in range(2, 14)]
    dense = [Hit(i, str(i), 1.0) for i in range(20, 59)]
    bm25[11], dense[27] = a, a
    bm25[5], dense[38] = b, b
    assert fuse(bm25, dense, limit=2) == [
        FusedHit(0, "a", 5 / 198, 12, 28, 1),
        FusedHit(1, "b", 5 / 198, 6, 39, 2),
    ]


def test_repeated_rows() -> None:
    """Count each row once per branch without shifting later ranks."""
    a, b = Hit(0, "a", 1.0), Hit(1, "b", 0.5)
    assert fuse([a, a, b], [b, b]) == [
        FusedHit(1, "b", (61 + 63) / (61 * 63), 3, 1, 1),
        FusedHit(0, "a", 1 / 61, 1, None, 2),
    ]


def test_empty_branches_and_limit() -> None:
    """Allow empty rankings and return at most 50 candidates by default."""
    assert fuse([], []) == []
    hits = [Hit(i, str(i), 1.0) for i in range(51)]
    assert len(fuse(hits, [])) == 50
    assert fuse([], hits)[-1] == FusedHit(49, "49", 1 / 110, None, 50, 50)
    with pytest.raises(ValueError):
        fuse(hits, [], limit=0)


def test_inconsistent_ids() -> None:
    """Detect conflicting mappings both within and across branches."""
    a, b = Hit(3, "01", 1.0), Hit(3, "1", 0.5)
    with pytest.raises(ValueError, match="row 3"):
        fuse([a], [b])
    with pytest.raises(ValueError, match="row 3"):
        fuse([a, b], [])
