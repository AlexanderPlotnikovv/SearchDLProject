"""Build independent retrieval artifacts from the prepared SQLite corpus."""

import argparse
import json
import sqlite3
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import bm25s
import numpy as np

from .resources import environment, peak_rss_bytes, size_bytes
from .text import DIM, encode, load_model, tokenize


def read_texts(root: Path) -> list[str]:
    """Read questions in the order shared by SQLite, BM25 and FAISS."""
    uri = (root / "corpus.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        return [row[0] for row in db.execute("SELECT text FROM questions ORDER BY row_id")]


def build_embeddings(root: Path, batch_size: int, device: str | None) -> dict:
    """Encode length-sorted batches and restore original IDs when saving.

    Args:
        root: Prepared corpus directory, also used for embeddings_384.npy.
        batch_size: Maximum number of questions per MiniLM forward pass.
        device: PyTorch device, or None for automatic selection.
    """
    texts = read_texts(root)
    model = load_model(device)
    print(f"Encoding {len(texts)} documents on {model.device}", flush=True)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    temp = root / "embeddings_384.partial.npy"
    vectors = np.lib.format.open_memmap(
        temp, mode="w+", dtype=np.float32, shape=(len(texts), DIM)
    )
    chunk = 16384
    start = perf_counter()
    for offset in range(0, len(order), chunk):
        ids = order[offset:offset + chunk]
        batch = encode(model, [texts[i] for i in ids], batch_size)
        if not np.allclose(np.linalg.norm(batch, axis=1), 1, atol=1e-5):
            raise ValueError("Invalid embedding norms")
        vectors[ids] = batch
        print(f"{offset + len(ids)}/{len(order)} in {perf_counter() - start:.1f}s", flush=True)
    encode_seconds = perf_counter() - start
    vectors.flush()
    del vectors
    temp.replace(root / "embeddings_384.npy")
    return dict(encode_seconds=encode_seconds, device=str(model.device),
                encoder_peak_rss_bytes=peak_rss_bytes())


def build_bm25(root: Path) -> None:
    """Persist the inverted index. Document positions are SQLite row IDs."""
    index = bm25s.BM25()
    index.index([tokenize(text) for text in read_texts(root)], show_progress=False)
    index.save(str(root / "bm25"))


def build_dense(root: Path, name: str, *, nlist: int = 1024, bits: int = 8, threads: int = 8) -> None:
    """Build one dense index or the IVF pair from existing normalized vectors.

    Args:
        root: Prepared artifact directory.
        name: One of flat, hnsw or ivf (includes IVF-PQ).
        nlist: Number of coarse clusters for both IVF variants.
        threads: Number of FAISS worker threads.
        bits: Bits per PQ subquantizer. Use smaller values for tiny test fixtures.
    """
    import faiss

    faiss.omp_set_num_threads(threads)
    vectors = np.load(root / "embeddings_384.npy", mmap_mode="r")
    ids = np.load(root / "doc_ids.npy", mmap_mode="r")
    if vectors.dtype != np.float32 or vectors.shape != (len(ids), DIM):
        raise ValueError("Embeddings must match the prepared corpus and MiniLM dimension")

    def save(index: faiss.Index, filename: str) -> None:
        """Add vectors in corpus order and publish the completed index."""
        index.add(vectors)
        temp = root / f"{filename}.partial"
        faiss.write_index(index, str(temp))
        temp.replace(root / f"{filename}.index")

    if name == "flat":
        save(faiss.IndexFlatIP(DIM), name)
    elif name == "hnsw":
        graph = faiss.IndexHNSWFlat(DIM, 32, faiss.METRIC_INNER_PRODUCT)
        graph.hnsw.efConstruction = 200
        save(graph, name)
    elif name == "ivf":
        if len(vectors) < max(nlist, 2**bits):
            raise ValueError("Too few documents for the IVF and PQ codebooks")
        # A fixed uniform sample keeps training affordable on a laptop.
        rng = np.random.default_rng(42)
        sample = rng.choice(len(vectors), min(100_000, len(vectors)), replace=False)
        training = vectors[sample]
        coarse = faiss.IndexFlatIP(DIM)
        ivf = faiss.IndexIVFFlat(coarse, DIM, nlist, faiss.METRIC_INNER_PRODUCT)
        ivf.train(training)
        save(ivf, "ivf")
        del ivf
        # The populated quantizer is reused, so only PQ codes need training.
        pq = faiss.IndexIVFPQ(coarse, DIM, nlist, 48, bits, faiss.METRIC_INNER_PRODUCT)
        pq.train(training)
        save(pq, "ivfpq")
    else:
        raise ValueError(f"Unknown index: {name}")


def main() -> None:
    """Run all stages by default, or rebuild selected artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    stages = ("bm25", "encode", "flat", "hnsw", "ivf")
    parser.add_argument("--stages", nargs="+", choices=stages, default=stages)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"))
    parser.add_argument("--threads", type=int, default=8, help="FAISS CPU threads")
    parser.add_argument("--report", type=Path, help="Write a new JSON build report")
    args = parser.parse_args()
    if args.report and args.report.exists():
        parser.error("Choose a new report path")
    if args.batch_size < 1 or args.threads < 1:
        parser.error("Batch size and thread count must be positive")
    measurements = {}
    files = {"bm25": ["bm25"], "encode": ["embeddings_384.npy"],
             "flat": ["flat.index"], "hnsw": ["hnsw.index"], "ivf": ["ivf.index", "ivfpq.index"]}
    for stage in stages:
        if stage not in args.stages:
            continue
        stats = {}
        start = perf_counter()
        if stage == "bm25":
            build_bm25(args.root)
        elif stage == "encode":
            # On macOS, keep PyTorch and FAISS in separate processes.
            if sys.platform == "darwin" and len(args.stages) > 1:
                with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
                    stats = pool.submit(
                        build_embeddings, args.root, args.batch_size, args.device
                    ).result()
            else:
                stats = build_embeddings(args.root, args.batch_size, args.device)
        else:
            build_dense(args.root, stage, threads=args.threads)
        seconds = perf_counter() - start
        print(f"{stage} completed in {seconds:.1f}s", flush=True)
        if args.report:
            sizes = {name: size_bytes(args.root / name) for name in files[stage]}
            measurements[stage] = dict(seconds=seconds, files_bytes=sizes, **stats)
    if args.report:
        report = dict(stages=measurements, peak_rss_bytes=peak_rss_bytes(),
                      environment=environment(), config=vars(args))
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x") as file:
            json.dump(report, file, indent=2, default=str)


if __name__ == "__main__":
    main()
