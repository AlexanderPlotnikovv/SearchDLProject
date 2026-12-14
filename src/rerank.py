"""Score candidate questions with the Quora DistilRoBERTa cross-encoder."""

import argparse
import sys
from collections.abc import Sequence
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from . import text

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

MODEL = "cross-encoder/quora-distilroberta-base"


@lru_cache(maxsize=1)
def _model(device: str | None, *, offline: bool) -> "CrossEncoder":
    """Reuse the model in the process that owns PyTorch."""
    from sentence_transformers import CrossEncoder

    try:
        return CrossEncoder(
            MODEL, device=device, cache_folder="data/hf/hub", local_files_only=offline,
        )
    except OSError as exc:
        if not offline:
            raise
        raise RuntimeError(
            f"Cannot load {MODEL} from data/hf/hub. Run python -m src.rerank --download."
        ) from exc


def _predict(
    query: str, texts: Sequence[str], device: str | None, batch_size: int,
) -> list[float]:
    """CrossEncoder.predict applies sigmoid for this single-label model."""
    scores = _model(device, offline=True).predict(
        [(query, candidate) for candidate in texts], batch_size=batch_size,
        convert_to_numpy=True, show_progress_bar=False,
    )
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(texts),) or not np.all((0 <= scores) & (scores <= 1)):
        raise ValueError("Expected one finite duplicate score in [0, 1] per candidate")
    return scores.tolist()


def score_pairs(
    query: str, texts: Sequence[str], *, device: str | None = None, batch_size: int = 32,
) -> list[float]:
    """Return offline duplicate scores in candidate order, including repeated texts."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if len(texts) == 0:
        return []
    if sys.platform == "darwin":
        return text._worker().submit(_predict, query, texts, device, batch_size).result()
    return _predict(query, texts, device, batch_size)


def main() -> None:
    """Populate the local model cache before offline search."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download", action="store_true", required=True, help="Cache model files for offline search",
    )
    parser.parse_args()
    _model("cpu", offline=False)
    print(f"Cached {MODEL} in data/hf/hub")


if __name__ == "__main__":
    main()
