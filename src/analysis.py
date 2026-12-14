"""Inspect MiniLM vectors on dev and trace example searches through the cascade."""

import json
from pathlib import Path

import numpy as np

from . import text
from .evaluate import load_queries
from .search import Hit, lookup


def distribution(values: np.ndarray, bins: np.ndarray) -> dict:
    """Summarize norms or cosine similarities with fixed histogram boundaries."""
    counts, edges = np.histogram(values, bins=bins)
    return dict(count=int(values.size), mean=float(values.mean(dtype=np.float64)),
                min=float(values.min()), max=float(values.max()),
                edges=edges.tolist(), counts=counts.tolist())


def inspect_vectors(cfg: dict) -> dict:
    """Compare every labeled dev pair with one random unlabeled pair per positive."""
    if cfg["split"] != "dev":
        raise ValueError("Vector inspection uses dev only")
    root = Path(cfg["root"])
    vectors = np.load(root / "embeddings_384.npy", mmap_mode="r")
    ids = np.load(root / "doc_ids.npy", mmap_mode="r")
    if vectors.shape != (len(ids), text.DIM):
        raise ValueError("Unexpected corpus vector dimensions")
    norms = np.concatenate([np.linalg.norm(vectors[i:i + 8192], axis=1)
                            for i in range(0, len(ids), 8192)])
    if not np.allclose(norms, 1, atol=1e-5, rtol=0):
        raise ValueError("Non-unit corpus embeddings")
    queries = load_queries(Path(cfg["data"]), "dev", cfg["limit"], cfg["seed"])
    wanted = set().union(*(docs for _, _, docs in queries))
    rows = {doc: i for i, doc in enumerate(ids.tolist()) if doc in wanted}
    model = text.load_model(cfg["device"], offline=True)
    encoded = text.encode(model, [q for _, q, _ in queries], 64)
    rng = np.random.default_rng(cfg["seed"])
    positives, random_pairs = [], []
    for (qid, _, docs), vector in zip(queries, encoded, strict=True):
        for doc in sorted(docs):
            positives.append(vector @ vectors[rows[doc]])
            other = rng.integers(len(ids))
            while ids[other] in docs or ids[other] == qid:
                other = rng.integers(len(ids))
            random_pairs.append(vector @ vectors[other])
    bins = np.linspace(-1, 1, 41)
    return dict(corpus_norms=distribution(norms, np.linspace(0.99999, 1.00001, 21)),
                queries=len(queries), seed=cfg["seed"], device=str(model.device),
                duplicate_cosines=distribution(np.clip(positives, -1, 1), bins),
                random_cosines=distribution(np.clip(random_pairs, -1, 1), bins))


def traces(path: Path, cfg: dict) -> dict:
    """Find a top-ranked success and a miss, showing one labeled ID at each step."""
    labels = {qid: (q, docs) for qid, q, docs in load_queries(
        Path(cfg["data"]), cfg["split"], cfg["limit"], cfg["seed"]
    )}
    examples, informative = {}, set()
    with path.open() as file:
        for line in file:
            row = json.loads(line)
            query, docs = labels[row["query_id"]]
            final = row["final"]
            if final and final[0] in docs:
                case, doc = "success", final[0]
                changed = doc not in row["fused"][:10]
            elif docs.isdisjoint(final):
                case = "miss"
                doc = next((d for d in row["fused"] if d in docs), min(docs))
                changed = doc in row["fused"][:10]
            else:
                continue
            if case in informative or (case in examples and not changed):
                continue
            ranks = {stage: row[stage].index(doc) + 1 if doc in row[stage] else None
                     for stage in ("bm25", "dense", "fused", "final")}
            examples[case] = dict(query_id=row["query_id"], query=query, doc_id=doc, ranks=ranks)
            if changed:
                informative.add(case)
            if len(informative) == 2:
                break
    root = Path(cfg["root"])
    ids = np.load(root / "doc_ids.npy", mmap_mode="r")
    for example in examples.values():
        doc = example["doc_id"]
        index = int(np.flatnonzero(ids == doc)[0])
        example["text"] = lookup(root, [Hit(index, doc, 0.0)])[0]
    return examples
