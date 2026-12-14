"""Offline cross-encoder tests without importing PyTorch or downloading weights."""

import sys
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from src import rerank


@pytest.fixture()
def encoder(monkeypatch: pytest.MonkeyPatch) -> Iterator[Mock]:
    """Replace the lazy import and run predictions in the test process."""
    constructor = Mock()
    module = SimpleNamespace(CrossEncoder=constructor)
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    monkeypatch.setattr(rerank, "sys", SimpleNamespace(platform="linux"))
    rerank._model.cache_clear()
    yield constructor
    rerank._model.cache_clear()


def test_scores(encoder: Mock) -> None:
    """Reuse weights but predict again for repeated requests, preserving order."""
    predict = encoder.return_value.predict
    predict.return_value = np.array([0, 0.9, 0, 1], dtype=np.float32)
    texts = ("Java?", "Python tips?", "Java?", "Python?")
    for _ in range(2):
        scores = rerank.score_pairs("Python?", texts, device="cpu", batch_size=3)
        assert scores == pytest.approx([0, 0.9, 0, 1])
    encoder.assert_called_once_with(
        "cross-encoder/quora-distilroberta-base", device="cpu",
        cache_folder="data/hf/hub", local_files_only=True,
    )
    request = call(
        [("Python?", candidate) for candidate in texts],
        batch_size=3, convert_to_numpy=True, show_progress_bar=False,
    )
    assert predict.call_args_list == [request, request]


def test_worker(monkeypatch: pytest.MonkeyPatch, encoder: Mock) -> None:
    """On macOS only the MiniLM worker should load and run the cross-encoder."""
    monkeypatch.setattr(rerank, "sys", SimpleNamespace(platform="darwin"))
    worker = Mock()
    monkeypatch.setattr(rerank.text, "_worker", lambda: worker)
    worker.submit.return_value.result.return_value = [0.8]
    assert rerank.score_pairs("q", []) == []
    with pytest.raises(ValueError, match="batch_size"):
        rerank.score_pairs("q", ["a"], batch_size=0)
    assert rerank.score_pairs("q", ["a"], device="mps") == [0.8]
    worker.submit.assert_called_once_with(rerank._predict, "q", ["a"], "mps", 32)
    encoder.assert_not_called()


@pytest.mark.parametrize("scores", [[], [[0.3]], [0, 1], [np.nan], [np.inf], [-0.1], [1.1]])
def test_invalid_scores(encoder: Mock, scores: list) -> None:
    """Reject missing, misaligned and invalid predictions."""
    encoder.return_value.predict.return_value = scores
    with pytest.raises(ValueError, match="duplicate score"):
        rerank.score_pairs("q", ["a"])


def test_missing_model(encoder: Mock) -> None:
    """Give the download command without attempting an online fallback."""
    encoder.side_effect = OSError("Missing weights")
    with pytest.raises(RuntimeError, match="python -m src.rerank --download"):
        rerank.score_pairs("q", ["a"])
    encoder.assert_called_once_with(
        rerank.MODEL, device=None, cache_folder="data/hf/hub", local_files_only=True,
    )


def test_download(monkeypatch: pytest.MonkeyPatch, encoder: Mock) -> None:
    """Only the explicit download command enables network access."""
    monkeypatch.setattr(sys, "argv", ["rerank", "--download"])
    rerank.main()
    encoder.assert_called_once_with(
        rerank.MODEL, device="cpu", cache_folder="data/hf/hub", local_files_only=False,
    )
    encoder.return_value.predict.assert_not_called()
