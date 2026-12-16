"""Offline checks for binary rankings, split selection, and evaluation reports."""

import json
import sys
from math import log2
from types import SimpleNamespace

import pytest

from src import build, evaluate
from src.metrics import ann_recall_at_k, ndcg_at_k, percentiles_ms, recall_at_k, reciprocal_rank_at_k
from src.prepare import prepare


def test_single_positive():
    ranked = ["9", "09"]
    assert ndcg_at_k(ranked, {"09"}) == pytest.approx(1 / log2(3))
    assert reciprocal_rank_at_k(ranked, {"09"}) == 0.5
    assert recall_at_k(ranked, {"09"}) == 1


def test_multiple_positives():
    ranked = ["a", "x", "b"]
    relevant = {"a", "b", "c"}
    assert ndcg_at_k(ranked, relevant) == pytest.approx(1.5 / (1.5 + 1 / log2(3)))
    assert reciprocal_rank_at_k(ranked, relevant) == 1
    assert recall_at_k(ranked, relevant) == pytest.approx(2 / 3)
    assert ndcg_at_k(ranked, relevant, k=1) == 1


def test_cutoffs_and_misses():
    docs = [str(i) for i in range(1, 52)]
    assert reciprocal_rank_at_k(docs, {"10"}) == 0.1
    assert ndcg_at_k(docs, {"11"}) == reciprocal_rank_at_k(docs, {"11"}) == 0
    assert recall_at_k(docs, {"50", "51"}) == 0.5
    perfect = evaluate.quality(["1"], {"1"}, docs)
    miss = evaluate.quality([], {"1"}, [])
    assert evaluate.summarize([perfect, miss]) == {
        "ndcg@10": 0.5, "mrr@10": 0.5, "precision@1": 0.5, "recall@50": 0.5,
    }


def test_precision_at_1_uses_final_ranking():
    relevant = {"09", "11"}
    pool = ["09", "9", "11"]
    assert evaluate.quality(pool, relevant, pool)["precision@1"] == 1
    assert evaluate.quality(["9", "09"], relevant, pool)["precision@1"] == 0
    assert evaluate.quality([], relevant, pool)["precision@1"] == 0


def test_rerank_pool():
    pool = [str(i) for i in range(50)]
    missed = evaluate.quality(pool[:10], {"49"}, pool)
    recovered = evaluate.quality(["49"], {"49"}, pool)
    assert missed["recall@50"] == recovered["recall@50"] == 1
    assert missed["precision@1"] == 0 and recovered["precision@1"] == 1
    assert missed["rr@10"] == 0 and recovered["rr@10"] == 1


def test_ann_recall():
    exact = [str(i) for i in range(101)]
    assert ann_recall_at_k(exact[5:], exact) == 0.95
    assert ann_recall_at_k(["1"], exact) == 0.01
    with pytest.raises(ValueError):
        ann_recall_at_k(["x"], [])


def test_invalid_rankings():
    for metric in (ndcg_at_k, reciprocal_rank_at_k, recall_at_k):
        with pytest.raises(ValueError):
            metric(["x", "x"], {"x"})
        with pytest.raises(ValueError):
            metric([], {"x"}, k=0)


def test_percentiles():
    assert percentiles_ms(list(range(101))) == {"p50": 50, "p95": 95}
    for invalid in ([], [-1], [float("nan")], [float("inf")]):
        with pytest.raises(ValueError):
            percentiles_ms(invalid)


@pytest.fixture()
def dataset(tmp_path):
    (tmp_path / "qrels").mkdir()
    for name, ids in (("queries", ["09", "1", "t"]), ("corpus", ["09", "9", "x"])):
        rows = [json.dumps({"_id": key, "text": "Python" if key != "x" else "Java"}) for key in ids]
        (tmp_path / f"{name}.jsonl").write_text("\n".join(rows))
    header = "query-id\tcorpus-id\tscore\n"
    (tmp_path / "qrels/dev.tsv").write_text(
        header + "09\t09\t1\n09\t9\t1\n09\t9\t1\n09\tx\t0\n1\tx\t1\n"
    )
    (tmp_path / "qrels/test.tsv").write_text(header + "t\tx\t1\n")
    return tmp_path


def test_split(dataset):
    sampled = evaluate.load_queries(dataset, "dev", 2, 42)
    assert sorted(sampled) == [("09", "Python", {"9"}), ("1", "Python", {"x"})]
    assert evaluate.load_queries(dataset, "dev", 1, 42) == sampled[:1]
    assert evaluate.load_queries(dataset, "test", 1, 42) == [("t", "Python", {"x"})]


def test_flat_reference(dataset):
    args = SimpleNamespace(root=dataset, split="dev")
    (dataset / "doc_ids.npy").write_bytes(b"09,9,x")
    config = dict(method="flat", id_digest=evaluate.id_digest(dataset), encoder=evaluate.text.MODEL,
                  split="dev", query_ids=["09"])
    (dataset / "config.json").write_text(json.dumps(config))
    docs = [str(i) for i in range(100)]
    (dataset / "rankings.jsonl").write_text(json.dumps({"query_id": "09", "final": docs}))
    assert list(evaluate.flat_reference(dataset, args, ["09"])) == [docs]
    with pytest.raises(ValueError):
        list(evaluate.flat_reference(dataset, args, ["9"]))
    (dataset / "doc_ids.npy").write_bytes(b"9,09,x")
    with pytest.raises(ValueError):
        list(evaluate.flat_reference(dataset, args, ["09"]))
    (dataset / "doc_ids.npy").write_bytes(b"09,9,x")
    args.split = "test"
    with pytest.raises(ValueError):
        list(evaluate.flat_reference(dataset, args, ["09"]))


def test_build_and_evaluate_cli(dataset, monkeypatch):
    root, output = dataset / "artifacts", dataset / "results"
    prepare(dataset, root)
    report = dataset / "build.json"
    monkeypatch.setattr(sys, "argv", ["build", "--root", str(root), "--stages", "bm25",
                                     "--report", str(report)])
    build.main()
    stage = json.loads(report.read_text())["stages"]["bm25"]
    assert stage["files_bytes"]["bm25"] > 0 and stage["seconds"] >= 0
    monkeypatch.setattr(sys, "argv", ["evaluate", "bm25", "--root", str(root), "--data",
                                     str(dataset), "--output", str(output), "--warmup", "1",
                                     "--timed", "1", "--limit", "2"])
    evaluate.main()
    run, = output.iterdir()
    records = [json.loads(row) for row in (run / "rankings.jsonl").read_text().splitlines()]
    assert len(records) == 2
    assert next(row for row in records if row["query_id"] == "09")["final"] == ["9"]
    assert len((run / "timings.jsonl").read_text().splitlines()) == 1
    summary = json.loads((run / "summary.json").read_text())
    assert summary["quality"] == {"ndcg@10": 0.5, "mrr@10": 0.5, "precision@1": 0.5, "recall@50": 0.5}
    assert summary["index_bytes"] == stage["files_bytes"]
    assert summary["warmup"] == summary["timed"] == 1
    assert summary["prewarmed_bytes"] >= stage["files_bytes"]["bm25"]


@pytest.mark.parametrize("extra, timed", [([], 2), (["--timed", "3"], None)])
def test_timed_defaults_to_all_queries(monkeypatch, extra, timed):
    seen = {}
    monkeypatch.setattr(evaluate, "evaluate", lambda args: seen.update(timed=args.timed))
    monkeypatch.setattr(sys, "argv", ["evaluate", "bm25", "--limit", "2", *extra])
    if timed is None:
        with pytest.raises(SystemExit):
            evaluate.main()
    else:
        evaluate.main()
        assert seen["timed"] == timed
