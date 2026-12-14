"""Load one saved retrieval branch and search by question or query vector."""

import argparse
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import bm25s
import numpy as np

from .text import DIM, VectorArray, encode_query, tokenize

Method = Literal["bm25", "flat", "hnsw", "ivf", "ivfpq"]


@dataclass(frozen=True)
class Hit:
    """A ranked document with its internal row, original BEIR ID and branch score."""

    row_id: int
    doc_id: str
    score: float


class _HasRowId(Protocol):
    """Both branch hits and fused candidates identify a SQLite row."""

    @property
    def row_id(self) -> int: ...


def lookup(root: Path, hits: Sequence[_HasRowId]) -> list[str]:
    """Fetch question texts in ranking order, including repeated rows."""
    uri = (root / "corpus.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        return [
            db.execute("SELECT text FROM questions WHERE row_id=?", (hit.row_id,)).fetchone()[0]
            for hit in hits
        ]


class Searcher:
    """Keep a single index in memory for repeated queries."""

    def __init__(
        self, method: Method, root: Path = Path("artifacts"), *,
        device: str | None = None, ef_search: int = 128, nprobe: int = 32,
    ) -> None:
        """Open an index and configure its search depth.

        Args:
            method: Saved branch name.
            root: Directory produced by prepare and build.
            device: MiniLM device. Defaults to automatic selection.
            ef_search: HNSW search queue size.
            nprobe: Number of coarse lists visited for IVF and IVF-PQ.
        """
        self.method = method
        self.root = root
        self.ids = np.load(root / "doc_ids.npy", mmap_mode="r")
        self.vectors: VectorArray | None = None
        if method == "bm25":
            self.sparse = bm25s.BM25.load(str(root / "bm25"), mmap=True)
            count = self.sparse.scores["num_docs"]
        elif method in ("flat", "hnsw", "ivf", "ivfpq"):
            if ef_search < 1 or nprobe < 1:
                raise ValueError("Search depth must be positive")
            self.device = device
            import faiss

            self.index = faiss.read_index(str(root / f"{method}.index"))
            count = self.index.ntotal
            if method == "hnsw":
                self.index.hnsw.efSearch = ef_search
            elif method in ("ivf", "ivfpq"):
                self.index.nprobe = min(nprobe, self.index.nlist)
        else:
            raise ValueError(f"Unknown search method: {method}")
        if count != len(self.ids):
            raise ValueError("Index size does not match doc_ids.npy")

    def search(
        self, query: str, k: int = 100, *, exclude_id: str | None = None,
        rescore: bool = False,
    ) -> list[Hit]:
        """Rank a question, optionally removing its BEIR ID before truncation.

        Args:
            query: Raw English question.
            k: Maximum number of hits.
            exclude_id: Original document ID to omit, never a row number.
            rescore: Recompute cosine scores for the best 1,000 IVF-PQ candidates.

        Returns:
            Hits in descending score order. Blank queries return no hits.
        """
        if k < 1:
            raise ValueError("k must be positive")
        if rescore and self.method != "ivfpq":
            raise ValueError("Rescoring requires IVF-PQ")
        if not query.strip():
            return []
        if self.method != "bm25":
            vector = encode_query(query, self.device)
            return self.search_vector(vector, k, exclude_id=exclude_id, rescore=rescore)

        tokens = [word for word in tokenize(query) if word in self.sparse.vocab_dict]
        if not tokens:
            return []
        scores = self.sparse.get_scores(tokens)
        # Keep ties at the cutoff so row ID can resolve them deterministically.
        limit = min(k + 1, len(scores))
        threshold = np.partition(scores, -limit)[-limit]
        rows = np.flatnonzero((scores > 0) & (scores >= threshold))
        return self._rank(rows, scores[rows], k, exclude_id)

    def search_vector(
        self, vector: VectorArray, k: int = 100, *, exclude_id: str | None = None,
        rescore: bool = False,
    ) -> list[Hit]:
        """Search without running the text encoder.

        Args:
            vector: One 384-dimensional query. Normalized before search.
            k: Maximum number of hits.
            exclude_id: Optional original BEIR ID to skip.
            rescore: Use exact cosine scores on IVF-PQ candidates.

        Returns:
            Ranked hits, excluding any missing neighbors returned by FAISS.
        """
        if self.method == "bm25":
            raise ValueError("BM25 requires text")
        if k < 1 or (rescore and self.method != "ivfpq"):
            raise ValueError("Use positive k and enable rescoring only for IVF-PQ")
        query = np.asarray(vector, dtype=np.float32)
        norm = np.linalg.norm(query)
        if query.shape != (DIM,) or not np.isfinite(norm) or norm == 0:
            raise ValueError(f"Expected a finite nonzero vector of shape ({DIM},)")
        query = query / norm
        depth = max(k, 1000) if rescore else k
        scores, rows = self.index.search(query[None, :], min(depth + 1, len(self.ids)))
        valid = rows[0] >= 0  # FAISS pads missing neighbors with -1.
        hits = self._rank(rows[0, valid], scores[0, valid], depth, exclude_id)
        if not rescore or not hits:
            return hits
        if self.vectors is None:
            self.vectors = np.load(self.root / "embeddings_384.npy", mmap_mode="r")
        candidates = np.array([hit.row_id for hit in hits])
        return self._rank(candidates, self.vectors[candidates] @ query, k, None)

    def _rank(
        self, rows: np.ndarray, scores: VectorArray, k: int, exclude_id: str | None,
    ) -> list[Hit]:
        """Sort by descending score and ascending row ID, skipping self matches."""
        hits: list[Hit] = []
        for i in np.lexsort((rows, -scores)):
            row = int(rows[i])
            key = str(self.ids[row])
            if key != exclude_id:
                hits.append(Hit(row, key, float(scores[i])))
                if len(hits) == k:
                    break
        return hits


def main() -> None:
    """Print scores, original IDs and texts for one query."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("bm25", "flat", "hnsw", "ivf", "ivfpq"))
    parser.add_argument("query")
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("-k", type=int, default=10)
    parser.add_argument("--exclude-id")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--rescore", action="store_true")
    parser.add_argument("--nprobe", type=int, default=32)
    parser.add_argument("--ef-search", type=int, default=128)
    args = parser.parse_args()
    if args.rescore and args.method != "ivfpq":
        parser.error("--rescore requires ivfpq")
    if min(args.k, args.ef_search, args.nprobe) < 1:
        parser.error("k, ef-search and nprobe must be positive")
    engine = Searcher(
        args.method, args.root, device=args.device,
        ef_search=args.ef_search, nprobe=args.nprobe,
    )
    hits = engine.search(args.query, args.k, exclude_id=args.exclude_id, rescore=args.rescore)
    for hit, text in zip(hits, lookup(args.root, hits)):
        print(f"{hit.score:.4f}\t{hit.doc_id}\t{text}")


if __name__ == "__main__":
    main()
