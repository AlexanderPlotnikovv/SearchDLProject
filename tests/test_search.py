"""Small, offline integration tests using real SQLite, BM25S and FAISS."""

import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pytest

from src import build, search
from src.prepare import prepare, questions
from src.search import Searcher, lookup
from src.text import DIM, VectorArray, tokenize


def write_jsonl(path: Path, rows: list[tuple[str, str]]) -> None:
    """Create a BEIR fixture preserving input order."""
    with path.open("w", encoding="utf-8") as file:
        for key, text in rows:
            print(json.dumps({"_id": key, "text": text}), file=file)


@pytest.fixture()
def corpus(tmp_path: Path) -> Path:
    """Prepare a miniature dataset containing duplicates and overlapping IDs."""
    docs = [("09", "Python tips?"), ("2", "Python tips?"), ("01", "Java?")]
    docs.extend((str(i), f"Question {i}") for i in range(10, 207))
    write_jsonl(tmp_path / "corpus.jsonl", docs)
    write_jsonl(tmp_path / "queries.jsonl", [docs[0], ("q", "What is Java?")])
    (tmp_path / "qrels").mkdir()
    for split, pair in [("dev", "09\t2"), ("test", "q\t01")]:
        (tmp_path / "qrels" / f"{split}.tsv").write_text(
            f"query-id\tcorpus-id\tscore\n{pair}\t1\n", encoding="utf-8"
        )
    root = tmp_path / "out"
    assert prepare(tmp_path, root) == dict(documents=200, queries=2, overlap=1, dev=1, test=1)
    return root


def test_sparse(corpus: Path) -> None:
    """Check tokenization, ties, unknown words, original IDs and text lookup."""
    assert tokenize("Python! I’m 42.") == ["python", "i", "m", "42"]
    build.build_bm25(corpus)
    engine = Searcher("bm25", corpus)
    hits = engine.search("PYTHON!", k=3)
    assert [(h.row_id, h.doc_id) for h in hits] == [(0, "09"), (1, "2")]
    assert lookup(corpus, hits) == ["Python tips?"] * 2
    assert engine.search("python", k=1, exclude_id="09") == hits[1:]
    assert engine.search("???") == engine.search("missing") == []
    with pytest.raises(ValueError):
        engine.search("python", k=0)


@pytest.mark.parametrize("text", ["", "valid"])
def test_invalid_corpus(tmp_path: Path, text: str) -> None:
    """Reject blank text and repeated IDs."""
    path = tmp_path / "corpus.jsonl"
    write_jsonl(path, [("x", text), ("x", "duplicate")])
    with pytest.raises(ValueError):
        list(questions(path))


def test_missing_judgment(corpus: Path) -> None:
    """Invalid judgments must fail before replacing the prepared database."""
    data = corpus.parent
    with (data / "qrels/dev.tsv").open("a") as file:
        file.write("09\tmissing\t1\n")
    with pytest.raises(ValueError, match="Unknown ID"):
        prepare(data, corpus)
    assert len(build.read_texts(corpus)) == 200


def test_dense(corpus: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check sorted encoding, common centroids and retrieval without network access."""
    texts = build.read_texts(corpus)
    vectors = np.random.default_rng(42).normal(size=(len(texts), DIM)).astype("float32")
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors[1] = vectors[0]
    by_text = dict(zip(texts, vectors))

    class Encoder:
        """Stand in for MiniLM with deterministic unit vectors."""

        device = "cpu"

        def encode(self, batch: list[str], **kwargs: Any) -> VectorArray:
            """Return known fixture vectors in the requested order."""
            return np.stack([by_text[text] for text in batch])

    monkeypatch.setattr(build, "load_model", lambda device: Encoder())
    monkeypatch.setattr(search, "encode_query", lambda text, device: by_text[text])
    build.build_embeddings(corpus, 16, "cpu")
    np.testing.assert_array_equal(np.load(corpus / "embeddings_384.npy"), vectors)
    for name in ("flat", "hnsw", "ivf"):
        build.build_dense(corpus, name, nlist=4, bits=2, threads=1)
    for name in ("flat", "hnsw", "ivf", "ivfpq"):
        engine = Searcher(name, corpus)
        hits = engine.search(texts[0], k=4, exclude_id="09", rescore=name == "ivfpq")
        assert len(hits) == 4 and hits[0].doc_id == "2"
        assert hits[0].score == pytest.approx(1.0)
        assert all(hit.doc_id != "09" for hit in hits)
        if name == "flat":
            exact = hits
        if name == "ivfpq":
            assert [h.row_id for h in hits] == [h.row_id for h in exact]
            assert isinstance(engine.vectors, np.memmap)
        if name == "ivf":
            centers = engine.index.quantizer.reconstruct_n(0, 4)
        if name == "ivfpq":
            np.testing.assert_array_equal(centers, engine.index.quantizer.reconstruct_n(0, 4))
    with pytest.raises(ValueError):
        engine.search_vector(np.zeros(DIM, dtype=np.float32))
