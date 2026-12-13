"""Optional smoke test for the full local Quora build and cached MiniLM."""

from pathlib import Path

import numpy as np
import pytest

from src.search import Searcher, lookup
from src.text import encode_query


@pytest.mark.skipif(
    not all(Path(f"artifacts/{name}.index").exists() for name in ("flat", "ivf", "ivfpq", "hnsw")),
    reason="Requires full local build",
)
def test_full_build() -> None:
    """Verify persisted indexes, cosine scores, ID mapping and shared centroids."""
    root = Path("artifacts")
    vectors = np.load(root / "embeddings_384.npy", mmap_mode="r")
    assert vectors.shape == (522931, 384) and vectors.dtype == np.float32
    for start in range(0, len(vectors), 16384):
        norms = np.linalg.norm(vectors[start:start + 16384], axis=1)
        np.testing.assert_allclose(norms, 1, atol=1e-5)
    question = "How can I learn Python fast?"
    query = encode_query(question, "cpu")
    for method in ("bm25", "flat", "hnsw", "ivf", "ivfpq"):
        engine = Searcher(method, device="cpu")
        hits = engine.search(question)
        assert len(hits) == len({hit.doc_id for hit in hits}) == 100
        assert all(a.score >= b.score for a, b in zip(hits, hits[1:]))
        texts = lookup(root, hits[:1])
        print(method, hits[0], texts[0])
        filtered = engine.search(question, exclude_id=hits[0].doc_id)
        assert len(filtered) == 100
        assert hits[0].doc_id not in {hit.doc_id for hit in filtered}
        if method == "ivf":
            centers = engine.index.quantizer.reconstruct_n(0, 1024)
        if method == "ivfpq":
            assert engine.index.code_size == 48
            np.testing.assert_array_equal(centers, engine.index.quantizer.reconstruct_n(0, 1024))
            hits = engine.search(question, rescore=True)
            assert len(hits) == 100
        if method != "bm25":
            scores = vectors[[hit.row_id for hit in hits]] @ query
            np.testing.assert_allclose([hit.score for hit in hits], scores, atol=1e-5)
        if method == "flat":
            # Re-encode a retrieved document to verify length sorting was undone.
            original = encode_query(texts[0], "cpu")
            assert original @ vectors[hits[0].row_id] > 0.999
        del engine
