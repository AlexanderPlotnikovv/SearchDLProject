"""Evaluate one retrieval or cascade configuration per process on BEIR Quora."""

import argparse
import csv
import json
import random
import sys
from hashlib import sha256
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from time import perf_counter

from . import text
from .metrics import (ann_recall_at_k, ndcg_at_k, percentiles_ms, precision_at_1,
                      recall_at_k, reciprocal_rank_at_k)
from .pipeline import SearchEngine
from .prepare import questions
from .resources import environment, peak_rss_bytes, size_bytes
from .search import Searcher, lookup

ANN = ("hnsw", "ivf", "ivfpq")
HYBRID = ("rrf", "rerank")


def load_queries(data: Path, split: str, limit: int, seed: int) -> list[tuple[str, str, set[str]]]:
    """Sample by query ID, retaining all non-self positives for each selected query."""
    queries = dict(questions(data / "queries.jsonl"))
    positives: dict[str, set[str]] = {}
    with (data / "qrels" / f"{split}.tsv").open(encoding="utf-8") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            qid, doc = row["query-id"], row["corpus-id"]
            if qid not in queries:
                raise ValueError(f"Unknown query {qid}")
            docs = positives.setdefault(qid, set())
            if qid != doc and float(row["score"]) > 0:
                docs.add(doc)
    if not positives or not all(positives.values()):
        raise ValueError(f"Empty split or query without a non-self positive in {split}")
    ids = sorted(positives)
    random.Random(seed).shuffle(ids)
    return [(qid, queries[qid], positives[qid]) for qid in ids[:limit]]


def quality(ranked: list[str], relevant: set[str], pool: list[str]) -> dict[str, float]:
    """Keep candidate recall independent of the final top-10 truncation."""
    return {"ndcg@10": ndcg_at_k(ranked, relevant),
            "precision@1": precision_at_1(ranked, relevant),
            "rr@10": reciprocal_rank_at_k(ranked, relevant),
            "recall@50": recall_at_k(pool, relevant)}


def summarize(rows: list[dict]) -> dict:
    """Macro-average per-query values. Include queries with no hits."""
    means = {key: fmean(row[key] for row in rows) for key in rows[0]}
    means["mrr@10"] = means.pop("rr@10")
    return means


def _device(device: str | None) -> str:
    """Inspect the already loaded encoder in its owning process."""
    return str(text._query_model(device).device)


def request(engine, qid: str, query: str, args) -> tuple[dict, dict]:
    """Time one uncached end-to-end search, excluding serialization and scoring."""
    start = perf_counter()
    if args.method in HYBRID:
        result = engine.search(query, exclude_id=qid, rerank=args.method == "rerank")
        times = {"end_to_end": (perf_counter() - start) * 1000}
        if args.method == "rerank":
            times["rerank"] = result.timings_ms["rerank"]
        rankings = dict(bm25=result.bm25, dense=result.dense, fused=result.fused, final=result.hits)
    else:
        hits = engine.search(query, k=100, exclude_id=qid, rescore=args.rescore)
        lookup(args.root, hits[:10])
        times = {"end_to_end": (perf_counter() - start) * 1000}
        rankings = {"final": hits}
    return {name: [h.doc_id for h in hits] for name, hits in rankings.items()}, times


def index_ms(engine, qid: str, query: str, args) -> float:
    """Repeat retrieval without timing MiniLM, fusion, SQLite or cross-encoding."""
    dense = engine.dense if args.method in HYBRID else engine
    if args.method != "bm25":
        vector = text.encode_query(query, args.device)
    start = perf_counter()
    if args.method in HYBRID:
        engine.bm25.search(query, k=100, exclude_id=qid)
    if args.method == "bm25":
        engine.search(query, k=100, exclude_id=qid)
    else:
        dense.search_vector(vector, k=100, exclude_id=qid, rescore=args.rescore)
    return (perf_counter() - start) * 1000


def id_digest(root: Path) -> str:
    """Detect an ID map replaced in place, even if the row count is unchanged."""
    with (root / "doc_ids.npy").open("rb") as file:
        digest = sha256()
        for block in iter(lambda: file.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def flat_reference(path: Path, args, ids: list[str]):
    """Stream saved exact rankings so the Flat index stays out of serving RSS."""
    config = json.loads((path / "config.json").read_text())
    if (config["method"] != "flat" or config["split"] != args.split
            or config["query_ids"] != ids or config.get("id_digest") != id_digest(args.root)
            or config.get("encoder") != text.MODEL):
        raise ValueError("Flat reference must use the same corpus, split and ordered query IDs")
    with (path / "rankings.jsonl").open() as file:
        for qid in ids:
            row = json.loads(file.readline())
            if row["query_id"] != qid or len(row["final"]) != 100:
                raise ValueError(f"Expected 100 Flat neighbors for query {qid}")
            yield row["final"]


def prewarm(args) -> int:
    """Read mapped files once so that the previous run does not decide page cache misses."""
    paths = [args.root / "corpus.sqlite", args.root / "doc_ids.npy"]
    if args.method in ("bm25", *HYBRID):
        paths.extend(sorted((args.root / "bm25").iterdir()))
    if args.rescore:
        paths.append(args.root / "embeddings_384.npy")
    total = 0
    for path in paths:
        with path.open("rb") as file:
            while block := file.read(1 << 20):
                total += len(block)
    return total


def evaluate(args) -> Path:
    """Run one method, saving the IDs, settings, per-query rankings and measurements."""
    import faiss

    faiss.omp_set_num_threads(args.threads)
    queries = load_queries(args.data, args.split, args.limit, args.seed)
    ids = [qid for qid, _, _ in queries]
    reference = flat_reference(args.flat_run, args, ids) if args.flat_run else None
    method = args.dense if args.method in HYBRID else args.method
    options = dict(device=args.device, ef_search=args.ef_search, nprobe=args.nprobe)
    if args.method in HYBRID:
        engine = SearchEngine(method, args.root, **options, rescore=args.rescore,
                              batch_size=args.batch_size)
    else:
        engine = Searcher(method, args.root, **options)
    warmed = prewarm(args)

    run = args.run_dir or args.output / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ_") + args.method
    )
    run.mkdir(parents=True)
    config = {**vars(args), "root": str(args.root.resolve()), "query_ids": ids,
              "id_digest": id_digest(args.root), "encoder": text.MODEL,
              "environment": environment(), "faiss_threads": faiss.omp_get_max_threads()}
    (run / "config.json").write_text(json.dumps(config, default=str, indent=2))
    print(f"Writing {run}", flush=True)

    warmup = queries[-args.warmup:] if args.warmup else []
    for qid, query, _ in warmup:
        request(engine, qid, query, args)
    rows, baseline, timings = [], [], []
    with (run / "rankings.jsonl").open("w") as out:
        for i, (qid, query, relevant) in enumerate(queries):
            ranks, times = request(engine, qid, query, args)
            if i < args.timed:
                timings.append({"query_id": qid, **times})
            pool = ranks.get("fused", ranks["final"])
            metrics = quality(ranks["final"], relevant, pool)
            if reference is not None:
                metrics["ann_recall@100"] = ann_recall_at_k(ranks["final"], next(reference))
            row = {"query_id": qid, **ranks, "metrics": metrics}
            if args.method == "rerank":
                row["before_rerank"] = quality(pool, relevant, pool)
                baseline.append(row["before_rerank"])
            rows.append(metrics)
            print(json.dumps(row), file=out)

    for qid, query, _ in warmup:
        index_ms(engine, qid, query, args)
    for timing, (qid, query, _) in zip(timings, queries):
        timing["index"] = index_ms(engine, qid, query, args)
    with (run / "timings.jsonl").open("w") as out:
        for timing in timings:
            print(json.dumps(timing), file=out)

    indexes = ["bm25", method] if args.method in HYBRID else [method]
    sizes = {name: size_bytes(args.root / ("bm25" if name == "bm25" else f"{name}.index"))
             for name in indexes}
    summary = dict(queries=len(rows), warmup=len(warmup), timed=len(timings),
                   quality=summarize(rows), index_bytes=sizes, peak_rss_bytes=peak_rss_bytes(),
                   prewarmed_bytes=warmed,
                   latency_ms={key: percentiles_ms([t[key] for t in timings])
                               for key in timings[0] if key != "query_id"})
    if method != "bm25":
        if sys.platform == "darwin":
            worker = text._worker()
            summary["device"] = worker.submit(_device, args.device).result()
            summary["worker_peak_rss_bytes"] = worker.submit(peak_rss_bytes).result()
        else:
            summary["device"] = _device(args.device)
    if args.rescore:
        summary["mapped_vectors_bytes"] = size_bytes(args.root / "embeddings_384.npy")
    if baseline:
        before = summarize(baseline)
        summary["before_rerank"] = before
        summary["delta"] = {key: summary["quality"][key] - before[key]
                            for key in ("ndcg@10", "mrr@10", "precision@1")}
    report = json.dumps(summary, indent=2)
    (run / "summary.json").write_text(report)
    print(report)
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("bm25", "flat", *ANN, *HYBRID))
    parser.add_argument("--dense", choices=("flat", *ANN), default="flat", help="Hybrid branch")
    parser.add_argument("--flat-run", type=Path, help="Matching Flat run for ANN Recall@100")
    parser.add_argument("--data", type=Path, default=Path("data/quora"))
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--output", type=Path, default=Path("results"))
    destination.add_argument("--run-dir", type=Path, help="Exact new directory for a suite member")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--limit", type=int, help="Default all 5000 dev or 10000 test queries")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--timed", type=int, help="Timed requests. Default all queries")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--threads", type=int, default=8, help="FAISS CPU threads")
    parser.add_argument("--batch-size", type=int, default=32, help="Cross-encoder pairs per batch")
    parser.add_argument("--ef-search", type=int, default=128)
    parser.add_argument("--nprobe", type=int, default=32)
    parser.add_argument("--rescore", action="store_true")
    parser.add_argument("--cache-note", default="unspecified", help="Describe OS page cache conditions")
    args = parser.parse_args()
    if args.limit is None:
        args.limit = 5000 if args.split == "dev" else 10000
    if args.timed is None:
        args.timed = args.limit
    if args.warmup < 0 or min(args.limit, args.timed, args.threads, args.batch_size,
                              args.ef_search, args.nprobe) < 1:
        parser.error("Use positive sizes and a nonnegative warmup")
    if args.timed > args.limit:
        parser.error("--timed cannot exceed --limit")
    if args.rescore and (args.dense if args.method in HYBRID else args.method) != "ivfpq":
        parser.error("--rescore requires IVF-PQ")
    if args.method in ANN and not args.flat_run:
        parser.error("Standalone ANN evaluation requires --flat-run results/<flat_run_id>")
    if args.method not in ANN and args.flat_run:
        parser.error("--flat-run applies only to standalone hnsw, ivf and ivfpq")
    evaluate(args)


if __name__ == "__main__":
    main()
