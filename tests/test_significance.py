"""Checks for paired per-query differences without models or indexes."""

import csv
import json

import numpy as np
import pytest

from src import significance


def rankings(path, scores):
    path.mkdir()
    rows = [json.dumps({"query_id": qid, "metrics": {"ndcg@10": score}}) for qid, score in scores]
    (path / "rankings.jsonl").write_text("\n".join(rows))


def test_scores_follow_suite_order(tmp_path):
    rankings(tmp_path / "flat", [("4", 0), ("04", 1)])
    path = tmp_path / "flat/rankings.jsonl"
    assert significance.scores(path, ["04", "4"]).tolist() == [1, 0]
    with pytest.raises(ValueError, match="differ"):
        significance.scores(path, ["04", "9"])
    path.write_text(path.read_text() + "\n" + path.read_text())
    with pytest.raises(ValueError, match="Duplicate"):
        significance.scores(path, ["04", "4"])


def test_bootstrap_interval():
    delta = np.array([-.2, .4, .1, .0])
    rng = np.random.default_rng(42)
    means = [delta[rng.integers(0, 4, (100, 4))].mean(axis=1) for _ in range(3)]
    expected = np.percentile(np.concatenate(means), [2.5, 97.5])
    np.testing.assert_allclose(significance.bootstrap(delta, draws=300), expected)
    assert significance.bootstrap(np.zeros(5)) == (0, 0)


def test_sign_test():
    assert significance.sign_test(0, 4) == significance.sign_test(4, 0) == 0.125
    assert significance.sign_test(0, 0) == significance.sign_test(3, 3) == 1
    assert significance.sign_test(1, 9) == pytest.approx(22 / 1024)
    assert significance.sign_test(3000, 7000) < 1e-300


def test_pairs_skip_self_comparisons():
    pairs = significance.pairs({"dense": "hnsw_128", "hnsw": "hnsw_128"})
    assert pairs == [("hnsw_128", "bm25"), ("rrf_hnsw_128", "hnsw_128"),
                     ("rerank_hnsw_128", "rrf_hnsw_128"), ("rerank_hnsw_128", "hnsw_128"),
                     ("hnsw_128", "flat")]
    assert len(significance.pairs({"dense": "flat", "hnsw": "hnsw_128"})) == 5
    assert len(significance.pairs({"dense": "ivf_64", "hnsw": "hnsw_128"})) == 7


def test_compare_counts_ties(tmp_path):
    ids = ["1", "2", "3"]
    scores = {"bm25": [0, .5, 1], "flat": [1, .5, 1], "hnsw_128": [1, .5, .5],
              "rrf_flat": [1, .5, 1], "rerank_flat": [0, .5, 1]}
    for name, values in scores.items():
        rankings(tmp_path / name, zip(ids, values))
    rows = significance.compare(tmp_path, {"dense": "flat", "hnsw": "hnsw_128"}, ids)
    first = rows[0]
    assert (first["method"], first["baseline"], first["wins"], first["ties"], first["losses"]) == (
        "flat", "bm25", 1, 2, 0)
    assert first["delta_ndcg"] == pytest.approx(1 / 3) and first["ci_low"] >= 0
    hnsw = next(r for r in rows if r["method"] == "hnsw_128")
    assert (hnsw["delta_ndcg"], hnsw["losses"], hnsw["sign_p"]) == (pytest.approx(-1 / 6), 1, 1)
    significance.save(tmp_path / "paired.csv", rows)
    with (tmp_path / "paired.csv").open() as file:
        assert [r["method"] for r in csv.DictReader(file)] == [r["method"] for r in rows]
