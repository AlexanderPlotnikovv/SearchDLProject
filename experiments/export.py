"""Publish the three Quora runs without modifying the original experiment logs."""

import argparse
import csv
import json
from pathlib import Path

from src.analysis import lexical_recovery
from src.evaluate import load_queries
from src.metrics import percentiles_ms, precision_at_1


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def precision(run, method, labels):
    """Support runs recorded before Precision@1 was added to the evaluator."""
    hits = 0
    with (run / method / "rankings.jsonl").open(encoding="utf-8") as file:
        for qid, line in zip(labels, file, strict=True):
            row = json.loads(line)
            if row["query_id"] != qid:
                raise ValueError(f"Unexpected query order in {run.name}/{method}")
            score = precision_at_1(row["final"], labels[qid])
            if score != (row["metrics"]["rr@10"] == 1):
                raise ValueError(f"First result disagrees with saved RR for {method}/{qid}")
            hits += score
    return hits / len(labels)


def export(dev, test, latency, output):
    runs = [dev, test, latency]
    configs = [read(run / "config.json") for run in runs]
    summaries = [read(run / "summary.json") for run in runs]
    expected = [("dev", 5000), ("test", 10000), ("test", 1000)]
    for run, cfg, summary, (split, count) in zip(runs, configs, summaries, expected):
        if (cfg["split"], cfg["limit"]) != (split, count) or cfg["timed"] != count:
            raise ValueError(f"Unexpected split or sample size in {run}")
        if split == "test" and Path(cfg["dev_run"]).name != dev.name:
            raise ValueError(f"{run} uses another dev run")
        for key in ("seed", "id_digest", "device", "threads", "warmup", "batch_size"):
            if cfg[key] != configs[0][key]:
                raise ValueError(f"Inconsistent {key} in {run}")
        if summary["selection"] != summaries[0]["selection"]:
            raise ValueError(f"Inconsistent dev selection in {run}")
        if summary["environment"] != summaries[0]["environment"]:
            raise ValueError(f"Different environment in {run}")
    if configs[1]["query_ids"][:1000] != configs[2]["query_ids"]:
        raise ValueError("Latency sample differs from the start of test")
    if set(configs[0]["query_ids"]).intersection(configs[1]["query_ids"]):
        raise ValueError("Overlapping dev and test query IDs")
    if not summaries[0]["build"]:
        raise ValueError("Dev build profile required")

    tables = {}
    for run, cfg, summary in zip(runs, configs, summaries):
        name = "latency" if run == latency else cfg["split"]
        rows = summary["rows"]
        if name != "latency":
            queries = load_queries(Path(cfg["data"]), name, cfg["limit"], cfg["seed"])
            labels = {qid: docs for qid, _, docs in queries}
            if list(labels) != cfg["query_ids"]:
                raise ValueError(f"Query set changed for {run}")
            for row in rows:
                row["precision@1"] = precision(run, row["method"], labels)
        tables[name] = {row["method"]: row for row in rows}
        if len(tables[name]) != 16 or tables[name].keys() != tables["dev"].keys():
            raise ValueError(f"Expected the same 16 configurations in {run}")

    quality = ["ndcg@10", "mrr@10", "precision@1", "recall@50", "ann_recall@100"]
    timing = [k for k in summaries[2]["rows"][0] if k.endswith(("_ms", "_mib"))]
    # Compare identical request IDs across the two measurement sessions.
    for key, row in tables["latency"].items():
        with (test / key / "timings.jsonl").open() as file:
            prefix = [json.loads(next(file)) for _ in configs[2]["query_ids"]]
        if [r["query_id"] for r in prefix] != configs[2]["query_ids"]:
            raise ValueError(f"Timing sample differs for {key}")
        row["full_run_first_1000_p95_ms"] = percentiles_ms([r["end_to_end"] for r in prefix])["p95"]
        row["full_run_p95_ms"] = tables["test"][key]["end_to_end_p95_ms"]
    timing_extra = ["full_run_first_1000_p95_ms", "full_run_p95_ms"]
    recovery = lexical_recovery(test, summaries[1]["selection"]["dense"], configs[1])
    if not summaries[1]["lexical_recovery"].items() <= recovery.items():
        raise ValueError("Recovery counts differ from the full test summary")

    output.mkdir(parents=True, exist_ok=True)
    for name, fields in [("dev", quality + timing), ("test", quality), ("latency", timing + timing_extra)]:
        with (output / f"{name}.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, ["method", *fields], extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(tables[name][key] for key in tables["dev"])
    (output / "paired.csv").write_text((test / "paired.csv").read_text())
    build = summaries[0]["build"]
    for stage in build.values():
        for key in ("root", "report"):
            stage["config"].pop(key, None)
    for name, data in [("build", build), ("vectors", summaries[0]["vectors"]),
                       ("lexical_recovery", recovery)]:
        (output / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dev", "test", "latency", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    export(args.dev, args.test, args.latency, args.output)
