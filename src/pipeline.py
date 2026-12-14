"""Combine BM25 and dense search, then optionally rerank the fused questions."""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Literal, get_args

from .fusion import FusedHit, fuse
from .rerank import score_pairs
from .search import Hit, Searcher, lookup

DenseMethod = Literal["flat", "hnsw", "ivf", "ivfpq"]


@dataclass(frozen=True)
class RankedHit(FusedHit):
    """A final result with its original ranks and optional cross-encoder score."""

    text: str
    ce_score: float | None

    @property
    def score(self) -> float:
        """Return the score used for the final ranking."""
        return self.rrf_score if self.ce_score is None else self.ce_score


@dataclass(frozen=True)
class SearchResult:
    """Full branch and fusion rankings, final top k and per-request latencies."""

    bm25: list[Hit]
    dense: list[Hit]
    fused: list[FusedHit]
    hits: list[RankedHit]
    timings_ms: dict[str, float]


class SearchEngine:
    """Reuse BM25 and one dense index across hybrid searches."""

    def __init__(
        self, dense_method: DenseMethod = "flat", root: Path = Path("artifacts"), *,
        candidate_k: int = 100, fusion_k: int = 50, device: str | None = None,
        ef_search: int = 128, nprobe: int = 32, rescore: bool = False, batch_size: int = 32,
    ) -> None:
        """Configure branch depth, fusion cutoff and cross-encoder batch size."""
        if dense_method not in get_args(DenseMethod):
            raise ValueError(f"Unknown dense method: {dense_method}")
        if rescore and dense_method != "ivfpq":
            raise ValueError("Rescoring requires IVF-PQ")
        if min(candidate_k, fusion_k, ef_search, nprobe, batch_size) < 1:
            raise ValueError("Search depths and batch size must be positive")

        self.root = root
        self.candidate_k = candidate_k
        self.fusion_k = fusion_k
        self.device = device
        self.rescore = rescore
        self.batch_size = batch_size
        self.bm25 = Searcher("bm25", root)
        self.dense = Searcher(
            dense_method, root, device=device, ef_search=ef_search, nprobe=nprobe,
        )

    def search(
        self, query: str, k: int = 10, *, exclude_id: str | None = None, rerank: bool = True,
    ) -> SearchResult:
        """Exclude an original BEIR ID in both branches and return up to k questions.

        Dense timing includes query encoding. Skipped stages take zero milliseconds.
        """
        if k < 1:
            raise ValueError("k must be positive")
        timings = dict.fromkeys(("bm25", "dense", "fusion", "lookup", "rerank", "total"), 0.0)
        if not query.strip():
            return SearchResult([], [], [], [], timings)

        start = perf_counter()
        bm25 = self.bm25.search(query, k=self.candidate_k, exclude_id=exclude_id)
        after_bm25 = perf_counter()
        dense = self.dense.search(
            query, k=self.candidate_k, exclude_id=exclude_id, rescore=self.rescore,
        )
        after_dense = perf_counter()
        fused = fuse(bm25, dense, limit=self.fusion_k)
        after_fusion = perf_counter()
        timings["bm25"] = (after_bm25 - start) * 1000
        timings["dense"] = (after_dense - after_bm25) * 1000
        timings["fusion"] = (after_fusion - after_dense) * 1000

        hits = []
        if fused:
            texts = lookup(self.root, fused)
            after_lookup = perf_counter()
            timings["lookup"] = (after_lookup - after_fusion) * 1000
            scores = (
                score_pairs(query, texts, device=self.device, batch_size=self.batch_size)
                if rerank else [None] * len(fused)
            )
            hits = [
                RankedHit(**asdict(hit), text=text, ce_score=score)
                for hit, text, score in zip(fused, texts, scores, strict=True)
            ]
            if rerank:
                hits.sort(key=lambda hit: (-hit.score, hit.rrf_rank))
                timings["rerank"] = (perf_counter() - after_lookup) * 1000

        timings["total"] = (perf_counter() - start) * 1000
        return SearchResult(bm25, dense, fused, hits[:k], timings)


def main() -> None:
    """Print final results with their component scores, ranks and stage timings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--dense", choices=get_args(DenseMethod), default="flat")
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("-k", type=int, default=10)
    parser.add_argument("--candidate-k", type=int, default=100)
    parser.add_argument("--fusion-k", type=int, default=50)
    parser.add_argument("--exclude-id")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--ef-search", type=int, default=128)
    parser.add_argument("--nprobe", type=int, default=32)
    parser.add_argument("--rescore", action="store_true", help="Rescore IVF-PQ candidates")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-rerank", action="store_true", help="Return results in RRF order")
    args = parser.parse_args()
    if args.k < 1:
        parser.error("k must be positive")
    try:
        engine = SearchEngine(
            args.dense, args.root, candidate_k=args.candidate_k, fusion_k=args.fusion_k,
            device=args.device, ef_search=args.ef_search, nprobe=args.nprobe,
            rescore=args.rescore, batch_size=args.batch_size,
        )
    except ValueError as exc:
        parser.error(str(exc))
    result = engine.search(
        args.query, args.k, exclude_id=args.exclude_id, rerank=not args.no_rerank,
    )
    print("rank\tdoc_id\tce_score\trrf_score\trrf_rank\tbm25_rank\tdense_rank\ttext")
    for rank, hit in enumerate(result.hits, start=1):
        ce = "-" if hit.ce_score is None else f"{hit.ce_score:.4f}"
        print(
            rank, hit.doc_id, ce, f"{hit.rrf_score:.6f}", hit.rrf_rank,
            hit.bm25_rank or "-", hit.dense_rank or "-", hit.text, sep="\t",
        )
    print("ms", *(f"{name}={ms:.2f}" for name, ms in result.timings_ms.items()))


if __name__ == "__main__":
    main()
