"""Numerical and persistence checks for the handwritten BM25 index."""

import math
from pathlib import Path

import numpy as np
import pytest

from src.bm25 import BM25Index


def test_scores_against_direct_scan(tmp_path: Path) -> None:
    """Compare every saved score to a document-by-document calculation."""
    docs = [
        ["learn", "python", "python"],
        ["learn", "python", "fast", "today", "please"],
        ["learn", "java"],
        ["python"],
        [],
    ]
    query = ["python", "learn", "unknown", "python"]
    index = BM25Index.build(iter(docs))
    index.save(tmp_path)
    loaded = BM25Index.load(tmp_path)
    assert isinstance(loaded.rows, np.memmap)
    assert isinstance(loaded.weights, np.memmap)
    start, end = loaded.ranges["python"]
    # Repeated document tokens increase TF without adding another posting.
    assert loaded.rows[start:end].tolist() == [0, 1, 3]

    avg_length = sum(map(len, docs)) / len(docs)
    expected = []
    for doc in docs:
        score = 0.0
        for word in query:
            df = sum(word in other for other in docs)
            tf = doc.count(word)
            idf = math.log((len(docs) + 1) / (df + 0.5))
            score += idf * 2.5 * tf / (tf + 0.375 + 1.125 * len(doc) / avg_length)
        expected.append(score)
    np.testing.assert_allclose(loaded.score(query), expected, rtol=1e-6)


def test_length_normalization_and_common_terms() -> None:
    """Frequent terms keep positive IDF and length normalization penalizes long rows."""
    docs = [["a"], ["a", "b", "c"]]
    short, long = BM25Index.build(docs).score(["a"])
    assert short > long > 0
    unnormalized = BM25Index.build(docs, b=0).score(["a"])
    np.testing.assert_allclose(unnormalized, [math.log(1.2)] * 2, rtol=1e-6)


def test_empty_tokens_and_missing_index(tmp_path: Path) -> None:
    """Preserve empty rows and give a rebuild command for an obsolete index."""
    with pytest.raises(FileNotFoundError, match="--stages bm25"):
        BM25Index.load(tmp_path)
    index = BM25Index.build([[], []])
    index.save(tmp_path)
    loaded = BM25Index.load(tmp_path)
    assert loaded.num_docs == 2
    assert loaded.score([]).tolist() == loaded.score(["unknown"]).tolist() == [0, 0]
    with pytest.raises(ValueError, match="empty corpus"):
        BM25Index.build([])


@pytest.mark.parametrize(("k1", "b"), [(0, 0.75), (1.5, -0.1), (1.5, 1.1)])
def test_invalid_parameters(k1: float, b: float) -> None:
    """Reject invalid term saturation and length normalization settings."""
    with pytest.raises(ValueError, match="BM25 requires"):
        BM25Index.build([["word"]], k1=k1, b=b)
