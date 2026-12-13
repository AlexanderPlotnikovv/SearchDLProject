"""Shared preprocessing for corpus questions and search queries."""

import re
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DIM = 384
VectorArray = NDArray[np.float32]


def tokenize(text: str) -> list[str]:
    """Lowercase and split into Unicode words, keeping numbers and single letters."""
    return re.findall(r"\b\w+\b", text.lower())


def load_model(device: str | None = None, *, offline: bool = False) -> "SentenceTransformer":
    """Load MiniLM on the requested device, auto-detecting it by default."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        MODEL, device=device, cache_folder="data/hf/hub", local_files_only=offline,
    )


def encode(model: "SentenceTransformer", texts: Sequence[str], batch_size: int) -> VectorArray:
    """Return one normalized float32 row per text, in input order."""
    vectors = model.encode(
        list(texts), batch_size=batch_size, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False,
    )
    return np.ascontiguousarray(vectors, dtype=np.float32)


@lru_cache(maxsize=1)
def _query_model(device: str | None) -> "SentenceTransformer":
    """Reuse the local model across requests without caching query embeddings."""
    return load_model(device, offline=True)


def _encode_query(text: str, device: str | None) -> VectorArray:
    """Encode one question in the process owning PyTorch."""
    return encode(_query_model(device), [text], 1)[0]


@lru_cache(maxsize=1)
def _worker() -> ProcessPoolExecutor:
    """Keep PyTorch separate from the FAISS OpenMP runtime on macOS."""
    return ProcessPoolExecutor(1, mp_context=get_context("spawn"))


def encode_query(text: str, device: str | None = None) -> VectorArray:
    """Return one normalized MiniLM vector using the offline model cache."""
    if sys.platform == "darwin":
        return _worker().submit(_encode_query, text, device).result()
    return _encode_query(text, device)
