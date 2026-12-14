"""BM25 inverted index with one precomputed weight per term and document."""

from __future__ import annotations

import json
import math
from array import array
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@dataclass
class BM25Index:
    """Map terms to slices of parallel document ID and BM25 weight arrays."""

    num_docs: int
    ranges: dict[str, tuple[int, int]]
    rows: NDArray[np.int32]
    weights: NDArray[np.float32]

    @classmethod
    def build(
        cls,
        documents: Iterable[Sequence[str]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> BM25Index:
        """Build postings in input order and compute BM25 weights offline.

        Args:
            documents: Tokenized documents in the shared SQLite row order.
            k1: Positive term frequency saturation parameter.
            b: Document length normalization strength between zero and one.

        Returns:
            An index with one posting per distinct term in each document.
        """
        if not math.isfinite(k1) or k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("BM25 requires finite k1 > 0 and 0 <= b <= 1")

        # Compact integer buffers avoid Python objects for millions of postings.
        postings: dict[str, tuple[array, array]] = defaultdict(
            lambda: (array("I"), array("I"))
        )
        lengths = []
        for row, tokens in enumerate(documents):
            lengths.append(len(tokens))
            for term, frequency in Counter(tokens).items():
                doc_ids, frequencies = postings[term]
                doc_ids.append(row)
                frequencies.append(frequency)

        num_docs = len(lengths)
        if not num_docs:
            raise ValueError("Cannot build BM25 on an empty corpus")
        avg_length = sum(lengths) / num_docs
        # A corpus of punctuation-only questions has no postings.
        length_ratio = np.asarray(lengths, dtype=np.float64) / (avg_length or 1.0)
        norm = k1 * (1 - b + b * length_ratio)

        size = sum(len(ids) for ids, _ in postings.values())
        rows = np.empty(size, dtype=np.int32)
        weights = np.empty(size, dtype=np.float32)
        ranges = {}
        start = 0
        for term, (doc_ids, frequencies) in postings.items():
            df = len(doc_ids)
            end = start + df
            ranges[term] = (start, end)
            rows[start:end] = doc_ids
            tf = np.asarray(frequencies, dtype=np.float64)
            idf = math.log1p((num_docs - df + 0.5) / (df + 0.5))
            weights[start:end] = idf * tf * (k1 + 1) / (tf + norm[rows[start:end]])
            start = end
        return cls(num_docs, ranges, rows, weights)

    def score(self, tokens: Sequence[str]) -> NDArray[np.float32]:
        """Sum matching postings per row, counting repeated query terms."""
        scores = np.zeros(self.num_docs, dtype=np.float32)
        for term, count in Counter(tokens).items():
            if term in self.ranges:
                start, end = self.ranges[term]
                scores[self.rows[start:end]] += count * self.weights[start:end]
        return scores

    def save(self, directory: Path) -> None:
        """Save the dictionary as JSON and both posting arrays without pickle."""
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "rows.npy", self.rows)
        np.save(directory / "weights.npy", self.weights)
        metadata = {"num_docs": self.num_docs, "ranges": self.ranges}
        with (directory / "metadata.json").open("w", encoding="utf-8") as file:
            json.dump(metadata, file, ensure_ascii=False)

    @classmethod
    def load(cls, directory: Path) -> BM25Index:
        """Load the term dictionary and memory-map the read-only postings."""
        path = directory / "metadata.json"
        if not path.exists():
            raise FileNotFoundError(
                f"No compatible BM25 index in {directory}. "
                f"Run python -m src.build --stages bm25 --root {directory.parent}"
            )
        with path.open(encoding="utf-8") as file:
            metadata = json.load(file)
        ranges = {term: (start, end) for term, (start, end) in metadata["ranges"].items()}
        rows = np.load(directory / "rows.npy", mmap_mode="r")
        weights = np.load(directory / "weights.npy", mmap_mode="r")
        return cls(metadata["num_docs"], ranges, rows, weights)
