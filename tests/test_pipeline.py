"""Offline cascade tests with real fusion and stubbed retrieval and scoring."""

from pathlib import Path
from unittest.mock import Mock, call

import pytest

from src import pipeline
from src.pipeline import SearchEngine
from src.search import Hit


@pytest.fixture()
def stages(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Supply overlapping rankings with one extra row below the fusion cutoff."""
    stages = Mock()
    stages.bm25.search.return_value = [Hit(7, "07", 12), Hit(4, "Q4", 11), Hit(0, "Q0", 8)]
    stages.dense.search.return_value = [Hit(9, "Q9", 0.9), Hit(7, "07", 0.8)]
    stages.Searcher.side_effect = [stages.bm25, stages.dense]
    stages.lookup.side_effect = lambda root, hits: [f"Question {h.row_id}" for h in hits]
    monkeypatch.setattr(pipeline, "Searcher", stages.Searcher)
    monkeypatch.setattr(pipeline, "lookup", stages.lookup)
    monkeypatch.setattr(pipeline, "score_pairs", stages.score_pairs)
    return stages


def test_rerank(stages: Mock) -> None:
    """Keep raw rankings, score the whole pool once and resolve ties by RRF rank."""
    root = Path("indexes")
    engine = SearchEngine(
        "ivfpq", root, candidate_k=5, fusion_k=3, device="cpu", nprobe=8,
        rescore=True, batch_size=2,
    )
    assert stages.Searcher.call_args_list == [
        call("bm25", root), call("ivfpq", root, device="cpu", ef_search=128, nprobe=8),
    ]
    stages.score_pairs.return_value = [0.1, 0.9, 0.9]
    result = engine.search("Query", k=2, exclude_id="01")
    stages.bm25.search.assert_called_once_with("Query", k=5, exclude_id="01")
    stages.dense.search.assert_called_once_with("Query", k=5, exclude_id="01", rescore=True)
    assert result.bm25 == stages.bm25.search.return_value
    assert result.dense == stages.dense.search.return_value
    assert [h.row_id for h in result.fused] == [7, 9, 4]
    stages.lookup.assert_called_once_with(root, result.fused)
    stages.score_pairs.assert_called_once_with(
        "Query", ["Question 7", "Question 9", "Question 4"], device="cpu", batch_size=2,
    )
    assert [(h.doc_id, h.text, h.ce_score, h.rrf_rank) for h in result.hits] == [
        ("Q9", "Question 9", 0.9, 2), ("Q4", "Question 4", 0.9, 3),
    ]
    assert [(h.bm25_rank, h.dense_rank) for h in result.hits] == [(None, 1), (2, None)]
    assert result.timings_ms.keys() == {"bm25", "dense", "fusion", "lookup", "rerank", "total"}
    assert all(0 <= ms <= result.timings_ms["total"] for ms in result.timings_ms.values())


def test_rrf_only(stages: Mock) -> None:
    """Keep RRF order without touching the model, including with one empty branch."""
    engine = SearchEngine()
    result = engine.search("Query", k=1, rerank=False)
    stages.bm25.search.assert_called_once_with("Query", k=100, exclude_id=None)
    stages.dense.search.assert_called_once_with("Query", k=100, exclude_id=None, rescore=False)
    assert len(result.hits) == 1
    hit = result.hits[0]
    assert (hit.doc_id, hit.text, hit.ce_score) == ("07", "Question 7", None)
    assert hit.score == result.fused[0].rrf_score
    assert result.timings_ms["rerank"] == 0
    stages.bm25.search.return_value = []
    assert [h.doc_id for h in engine.search("Unknown", rerank=False).hits] == ["Q9", "07"]
    assert stages.Searcher.call_count == 2
    stages.score_pairs.assert_not_called()


def test_empty(stages: Mock) -> None:
    """Blank queries skip retrieval. Empty pools skip lookup and reranking."""
    engine = SearchEngine()
    result = engine.search("  \t")
    assert result.bm25 == result.dense == result.fused == result.hits == []
    stages.bm25.search.assert_not_called()
    stages.dense.search.assert_not_called()
    stages.bm25.search.return_value = stages.dense.search.return_value = []
    assert engine.search("Query").hits == []
    stages.lookup.assert_not_called()
    stages.score_pairs.assert_not_called()
    with pytest.raises(ValueError):
        engine.search("", k=0)


def test_invalid_config(stages: Mock) -> None:
    """Reject invalid configuration before loading any index."""
    for name in ("candidate_k", "fusion_k", "ef_search", "nprobe", "batch_size"):
        with pytest.raises(ValueError):
            SearchEngine(**{name: 0})
    with pytest.raises(ValueError):
        SearchEngine("bm25")
    with pytest.raises(ValueError):
        SearchEngine("flat", rescore=True)
    stages.Searcher.assert_not_called()
