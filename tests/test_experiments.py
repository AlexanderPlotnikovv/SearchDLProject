"""Validate the README grid, dev selection and frozen test replay without model downloads."""

import argparse
import json
from dataclasses import asdict

import numpy as np
import pytest

from src import analysis, experiments as exp, report


def sample(quality=.9, latency=10, recall=.99):
    return {
        "quality": {"ndcg@10": quality, "mrr@10": .8, "precision@1": .7, "recall@50": .92, "ann_recall@100": recall},
        "latency_ms": {"index": {"p50": latency/3, "p95": latency/2},
                       "end_to_end": {"p50": latency/2, "p95": latency}},
        "index_bytes": {"index": 2**20}, "peak_rss_bytes": 100 * 2**20,
    }


def test_protocol_grid():
    methods = exp.grid()
    assert len({m.name for m in methods}) == len(methods) == 14
    assert {m.ef_search for m in methods if m.method == "hnsw"} == {128, 256, 512}
    for depth in (8, 32, 64):
        group = {(m.method, m.rescore) for m in methods
                 if m.method in ("ivf", "ivfpq") and m.nprobe == depth}
        assert group == {("ivf", False), ("ivfpq", False), ("ivfpq", True)}


def test_p95_quality_band():
    results = {"flat": sample(.91, 8), "ivf_8": sample(.8999, 1), "ivf_32": sample(.90, 3)}
    candidates = [m for m in exp.grid() if m.name in results]
    assert exp.choose(candidates, results).name == "ivf_32"


@pytest.mark.parametrize("top, expected, passed", [(.95, 256, True), (.94, 512, False)])
def test_hnsw_guard_and_fallback(top, expected, passed):
    results = {m.name: sample() for m in exp.grid()}
    results["hnsw_128"] = sample(.90, 1, .92)
    results["hnsw_256"] = sample(.90, 2, top)
    results["hnsw_512"] = sample(.90, 3, top + .005)
    eligible, info = exp.dense_selection(results)
    assert [m.ef_search for m in eligible if m.method == "hnsw"] == [expected]
    assert info["hnsw_target_met"] is passed
    assert info["hnsw_shortfall"] == pytest.approx(0 if passed else .005)


def test_branch_inheritance_and_final_choice(tmp_path, monkeypatch):
    results = {m.name: sample() for m in exp.grid()}
    results["ivfpq_64_rescore"] = sample(.92, 3)
    calls = []

    def score(run, cfg, method):
        calls.append(method)
        return sample(.94 if method.method == "rerank" else .93, 30 if method.method == "rerank" else 6)

    monkeypatch.setattr(exp, "evaluate_one", score)
    plan = exp.finish_dev(tmp_path, {}, results)
    assert calls == [exp.Method(stage, "ivfpq", nprobe=64, rescore=True) for stage in exp.HYBRID]
    assert plan["dense"] == "ivfpq_64_rescore"
    assert plan["selected"] == "rrf_ivfpq_64_rescore"
    assert plan == exp.read(tmp_path / "selection.json")


def test_recall_guard_covers_ivf_and_index_latency_decides():
    results = {m.name: sample(.80) for m in exp.grid()}
    results["flat"] = sample(.90)
    results["flat"]["latency_ms"] = {"index": {"p50": 4, "p95": 5}, "end_to_end": {"p50": 1, "p95": 2}}
    results["ivf_64"] = sample(.895, recall=.96)
    results["ivf_64"]["latency_ms"] = {"index": {"p50": 1, "p95": 2}, "end_to_end": {"p50": 9, "p95": 20}}
    results["ivf_32"] = sample(.895, recall=.93)
    results["ivf_32"]["latency_ms"] = {"index": {"p50": .5, "p95": 1}, "end_to_end": {"p50": 1, "p95": 1}}
    eligible, info = exp.dense_selection(results)
    assert info["dense"] == "ivf_64"
    assert "ivf_32" in info["below_recall"] and "ivf_32" not in {m.name for m in eligible}
    assert "ivf_64" not in info["below_recall"] and "flat" in {m.name for m in eligible}


def test_replay_never_reselects(tmp_path, monkeypatch):
    methods = exp.grid() + [exp.Method(s) for s in exp.HYBRID]
    frozen = {"selected": "flat", "dense": "flat", "methods": [asdict(m) for m in methods]}
    calls = []

    def evaluate(run, cfg, method):
        calls.append(method.name)
        return sample(.99 if method.method == "bm25" else .75)

    monkeypatch.setattr(exp, "evaluate_one", evaluate)
    monkeypatch.setattr(exp, "finish_dev", lambda *args: pytest.fail("Test data used for selection"))
    monkeypatch.setattr(report, "report", lambda *args: None)
    run = tmp_path / "test"
    exp.run_suite(run, {"profile_build": False, "split": "test"}, frozen)
    assert exp.read(run / "selection.json") == frozen
    assert calls == [m.name for m in methods]


def test_reject_incomplete_smoke_or_changed_plan(tmp_path):
    cfg = {"split": "dev", "smoke": False, "root": str(tmp_path)}
    exp.write(tmp_path / "config.json", cfg)
    with pytest.raises(ValueError):
        exp.frozen_plan(tmp_path)
    (tmp_path / "doc_ids.npy").write_bytes(b"ids")
    cfg["id_digest"] = exp.id_digest(tmp_path)
    exp.write(tmp_path / "config.json", cfg)
    exp.write(tmp_path / "selection.json", {"selected": "flat"})
    exp.write(tmp_path / "summary.json", {"selection": {"selected": "bm25"}})
    with pytest.raises(ValueError):
        exp.frozen_plan(tmp_path)
    exp.write(tmp_path / "summary.json", {"selection": {"selected": "flat"}})
    assert exp.frozen_plan(tmp_path)[1]["selected"] == "flat"
    exp.write(tmp_path / "config.json", dict(cfg, smoke=True))
    with pytest.raises(ValueError):
        exp.frozen_plan(tmp_path)


def test_compared_sizes_are_separate():
    result = sample()
    result["worker_peak_rss_bytes"] = 20 * 2**20
    result["index_bytes"]["second"] = 2**20
    row, = report.comparison({"rrf_flat": result})
    assert (row["index_mib"], row["peak_rss_mib"], row["worker_peak_rss_mib"]) == (2, 100, 20)


def test_cosine_distribution():
    stats = analysis.distribution(np.array([-1., 0., 1.]), np.linspace(-1, 1, 5))
    assert stats["count"] == sum(stats["counts"]) == 3
    assert stats["mean"] == 0


def test_lexical_recovery(tmp_path, monkeypatch):
    fused = ["a", "x", "b"]
    rows = {"rrf_flat": dict(query_id="q", bm25=["b", "c"], dense=["a", "x"], fused=fused, final=["x", "b"]),
            "rerank_flat": dict(query_id="q", fused=fused, final=["b", "a"])}
    for name, row in rows.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "rankings.jsonl").write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(analysis, "load_queries", lambda *_: [("q", "text", {"a", "b", "c", "d"})])
    cfg = dict(data=tmp_path, split="dev", limit=1, seed=42)
    stats = analysis.lexical_recovery(tmp_path, "flat", cfg)
    assert stats == dict(queries=1, positives=4, missed_by_dense=3, found_by_bm25=2,
                         queries_with_recovery=1, in_fused_pool=1, in_rrf_top10=1,
                         in_reranked_top10=1, dense_top10=1, dropped_by_rrf=1,
                         added_by_rrf=1, first_hit_gained=1, first_hit_lost=0)
    rows["rerank_flat"]["fused"] = ["b"]
    (tmp_path / "rerank_flat" / "rankings.jsonl").write_text(json.dumps(rows["rerank_flat"]))
    with pytest.raises(ValueError):
        analysis.lexical_recovery(tmp_path, "flat", cfg)


def test_suite_member_writes_stable_run_dir(tmp_path, monkeypatch):
    cfg = dict(root="artifacts", data="data/quora", split="dev", seed=42, limit=4, warmup=1,
               timed=3, threads=8, batch_size=32, device="mps", cache_note="warm",
               query_ids=["09", "1", "3", "7"], id_digest="digest")

    def launch(cmd, **kwargs):
        assert cmd[2:4] == ["src.evaluate", "ivfpq"]
        assert cmd[cmd.index("--flat-run") + 1] == str(tmp_path / "flat")
        assert cmd[cmd.index("--nprobe") + 1] == "64" and "--rescore" in cmd
        target = exp.Path(cmd[cmd.index("--run-dir") + 1])
        target.mkdir()
        exp.write(target / "config.json", cfg)
        exp.write(target / "summary.json", dict(queries=4, warmup=1, timed=3))

    monkeypatch.setattr(exp.subprocess, "run", launch)
    result = exp.evaluate_one(tmp_path, cfg, exp.Method("ivfpq", nprobe=64, rescore=True))
    assert result["queries"] == 4


def test_html_and_csv(tmp_path, monkeypatch):
    cfg = {"split": "dev", "smoke": True, "limit": 4, "warmup": 1, "timed": 3, "threads": 8,
           "query_ids": ["1", "2"]}
    (tmp_path / "flat").mkdir()
    exp.write(tmp_path / "flat/config.json",
              {"environment": {"ram_bytes": None, "cpu": "test", "python": "3.12"}})
    results = {name: sample() for name in ("flat", "rrf_flat", "rerank_flat")}
    results["flat"]["device"] = "cpu"
    ce = results["rerank_flat"]
    ce["latency_ms"]["rerank"] = {"p50": 1., "p95": 2.}
    ce.update(before_rerank=sample()["quality"], delta={"ndcg@10": .01, "mrr@10": .02, "precision@1": -.03})
    monkeypatch.setattr(report, "traces", lambda *_: {})
    paired = [dict(method="rerank_flat", baseline="rrf_flat", queries=2, delta_ndcg=-.25,
                   ci_low=-.5, ci_high=0., wins=0, ties=1, losses=1, sign_p=1.)]
    monkeypatch.setattr(report, "compare", lambda *_: paired)
    monkeypatch.setattr(report, "lexical_recovery", lambda *_: dict(
        queries=2, positives=4, missed_by_dense=2, found_by_bm25=1, queries_with_recovery=1,
        in_fused_pool=1, in_rrf_top10=0, in_reranked_top10=1, dense_top10=2, dropped_by_rrf=1))
    report.report(tmp_path, cfg, results, {"dense": "flat", "selected": "rrf_flat"})
    assert len((tmp_path / "summary.csv").read_text().splitlines()) == 4
    assert (tmp_path / "paired.csv").read_text().splitlines()[1].startswith("rerank_flat,rrf_flat")
    page = (tmp_path / "report.html").read_text()
    assert "precision@1" in (tmp_path / "summary.csv").read_text().splitlines()[0]
    assert "<th>Precision@1</th>" in page and "Δ Precision@1 -0.03000" in page
    assert page.count("<circle ") == 3 and "Smoke check" in page
    assert "0 / 1 / 1" in page and "BM25 found 1 of them" in page
    assert exp.read(tmp_path / "summary.json")["reranking"]["stage_ms"]["p95"] == 2.


def test_vector_inspection_excludes_known_positives(tmp_path, monkeypatch):
    docs = np.eye(2, analysis.text.DIM, dtype=np.float32)
    np.save(tmp_path / "embeddings_384.npy", docs)
    np.save(tmp_path / "doc_ids.npy", np.array(["09", "9"]))
    cfg = dict(root=tmp_path, split="dev", data=tmp_path, limit=1, seed=42, device="cpu")
    monkeypatch.setattr(analysis, "load_queries", lambda *_: [("q", "test", {"09"})])
    monkeypatch.setattr(analysis.text, "load_model", lambda *a, **k: argparse.Namespace(device="cpu"))
    monkeypatch.setattr(analysis.text, "encode", lambda *_: docs[:1])
    stats = analysis.inspect_vectors(cfg)
    assert stats["duplicate_cosines"]["mean"] == 1
    assert stats["random_cosines"]["mean"] == 0
    with pytest.raises(ValueError):
        analysis.inspect_vectors(dict(cfg, split="test"))
