"""Reproduce the five README comparisons, selecting on dev before held-out evaluation."""

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from .evaluate import ANN, HYBRID, id_digest, load_queries


@dataclass(frozen=True)
class Method:
    """One retrieval configuration, optionally followed by fusion or reranking."""

    method: str
    dense: str = "flat"
    ef_search: int = 128
    nprobe: int = 32
    rescore: bool = False

    @property
    def name(self) -> str:
        if self.method in HYBRID:
            branch = Method(self.dense, ef_search=self.ef_search, nprobe=self.nprobe,
                            rescore=self.rescore)
            return f"{self.method}_{branch.name}"
        if self.method == "hnsw":
            return f"hnsw_{self.ef_search}"
        if self.method in ("ivf", "ivfpq"):
            return f"{self.method}_{self.nprobe}" + ("_rescore" if self.rescore else "")
        return self.method

    def hybrid(self, stage: str) -> "Method":
        return Method(stage, self.method, self.ef_search, self.nprobe, self.rescore)


def grid() -> list[Method]:
    """The two baselines, three HNSW depths and three matched IVF triples."""
    methods = [Method("bm25"), Method("flat")]
    methods.extend(Method("hnsw", ef_search=ef) for ef in (128, 256, 512))
    for n in (8, 32, 64):
        methods.extend([Method("ivf", nprobe=n), Method("ivfpq", nprobe=n),
                        Method("ivfpq", nprobe=n, rescore=True)])
    return methods


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


def profile_build(run: Path, cfg: dict) -> None:
    """Measure each stage in a fresh process without overwriting serving indexes."""
    reports = run / "build"
    reports.mkdir()
    with TemporaryDirectory(dir=run) as tmp:
        for name in ("corpus.sqlite", "doc_ids.npy"):
            copyfile(Path(cfg["root"]) / name, Path(tmp) / name)
        for stage in ("bm25", "encode", "flat", "hnsw", "ivf"):
            cmd = [sys.executable, "-m", "src.build", "--root", tmp, "--stages", stage,
                   "--threads", str(cfg["threads"]), "--report", str(reports / f"{stage}.json")]
            if cfg["device"]:
                cmd.extend(["--device", cfg["device"]])
            with (reports / f"{stage}.log").open("w") as log:
                print(f"Profiling {stage}", flush=True)
                subprocess.run(cmd, check=True, stdout=log)


def evaluate_one(run: Path, cfg: dict, method: Method) -> dict:
    """Run a configuration in a fresh process, with isolated memory accounting."""
    target = run / method.name
    cmd = [sys.executable, "-m", "src.evaluate", method.method,
           "--run-dir", str(target), "--dense", method.dense,
           "--ef-search", str(method.ef_search), "--nprobe", str(method.nprobe)]
    for key in ("split", "root", "data", "seed", "limit", "warmup", "timed",
                "threads", "batch_size", "device", "cache_note"):
        if cfg[key] is not None:
            cmd.extend(["--" + key.replace("_", "-"), str(cfg[key])])
    if method.rescore:
        cmd.append("--rescore")
    if method.method in ANN:
        cmd.extend(["--flat-run", str(run / "flat")])
    print(f"Running {method.name}", flush=True)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    recorded = read(target / "config.json")
    if recorded["query_ids"] != cfg["query_ids"] or recorded["id_digest"] != cfg["id_digest"]:
        raise ValueError(f"{method.name} used a different sample or corpus")
    summary = read(target / "summary.json")
    if (summary["queries"], summary["warmup"], summary["timed"]) != (
            cfg["limit"], cfg["warmup"], cfg["timed"]):
        raise ValueError(f"Incomplete run for {method.name}")
    return summary


def configuration(root, data, device, threads, batch_size, cache_note, split, limit, smoke):
    """Preselect query IDs once before the first method runs."""
    queries = load_queries(data, split, limit, 42)
    if len(queries) != limit:
        raise ValueError(f"{split} needs {limit} eligible queries")
    return dict(root=str(root.resolve()), data=str(data.resolve()), seed=42, split=split,
                limit=limit, timed=3 if smoke else limit, warmup=1 if smoke else 20,
                smoke=smoke, threads=threads, batch_size=batch_size, device=device,
                cache_note=cache_note, id_digest=id_digest(root), query_ids=[q[0] for q in queries])


def choose(candidates: list[Method], results: dict, stage: str = "end_to_end") -> Method:
    """Minimize the p95 of one stage within 0.01 absolute nDCG@10 of the best."""
    def quality(m):
        return results[m.name]["quality"]["ndcg@10"]

    cutoff = max(map(quality, candidates)) - 0.01
    eligible = [m for m in candidates if quality(m) >= cutoff]
    return min(eligible, key=lambda m: (results[m.name]["latency_ms"][stage]["p95"],
                                        -quality(m), m.name))


def dense_selection(results: dict) -> tuple[list[Method], dict]:
    """Apply one recall guard to every ANN index, then compare retrieval time.

    Dense branches share query encoding and text lookup, so only index latency
    separates them. Their end-to-end differences are run-to-run noise.
    """
    methods = grid()
    graph = [m for m in methods if m.method == "hnsw"]

    def recall(m):
        return results[m.name]["quality"]["ann_recall@100"]

    qualified = [m for m in graph if recall(m) >= 0.95]
    candidates = qualified or [m for m in graph if recall(m) == max(map(recall, graph))]
    hnsw = min(candidates, key=lambda m: results[m.name]["latency_ms"]["index"]["p95"])
    excluded = [m.name for m in methods if m.method in ("ivf", "ivfpq") and recall(m) < 0.95]
    eligible = [m for m in methods if (m.method != "hnsw" or m == hnsw) and m.name not in excluded]
    dense = choose([m for m in eligible if m.method != "bm25"], results, "index")
    info = dict(hnsw=hnsw.name, hnsw_recall=recall(hnsw), hnsw_target_met=bool(qualified),
                hnsw_shortfall=max(0.0, 0.95 - recall(hnsw)), below_recall=excluded,
                dense=dense.name)
    return eligible, info


def finish_dev(run: Path, cfg: dict, results: dict) -> dict:
    """Lock the dense branch first, then decide whether fusion or reranking pays off."""
    eligible, info = dense_selection(results)
    branch = next(m for m in eligible if m.name == info["dense"])
    hybrids = [branch.hybrid(stage) for stage in HYBRID]
    for method in hybrids:
        results[method.name] = evaluate_one(run, cfg, method)
    winner = choose([Method("bm25"), branch, *hybrids], results)
    info["selected"] = winner.name
    info["methods"] = [asdict(m) for m in grid() + hybrids]
    write(run / "selection.json", info)
    return info


def run_suite(run: Path, cfg: dict, frozen: dict | None = None) -> None:
    """Never tune on test. Replay exactly the predeclared configurations."""
    from .analysis import inspect_vectors
    from .report import report

    if (cfg["split"] == "test") != (frozen is not None):
        raise ValueError("Held-out evaluation requires a frozen dev plan")
    run.mkdir(parents=True)
    write(run / "config.json", cfg)
    if frozen is None:
        results = {m.name: evaluate_one(run, cfg, m) for m in grid()}
        selection = finish_dev(run, cfg, results)
    else:
        write(run / "selection.json", frozen)
        selection = frozen
        methods = [Method(**m) for m in frozen["methods"]]
        results = {m.name: evaluate_one(run, cfg, m) for m in methods}
    if cfg["profile_build"]:
        profile_build(run, cfg)
    if cfg["split"] == "dev":
        write(run / "vectors.json", inspect_vectors(cfg))
    report(run, cfg, results, selection)


def frozen_plan(dev: Path) -> tuple[dict, dict]:
    """Accept only a completed non-smoke dev suite with a matching ID map."""
    cfg = read(dev / "config.json")
    if cfg["split"] != "dev" or cfg["smoke"] or not (dev / "summary.json").is_file():
        raise ValueError("A completed dev run is required before test")
    if id_digest(Path(cfg["root"])) != cfg["id_digest"]:
        raise ValueError("The corpus ID map changed after dev")
    selection = read(dev / "selection.json")
    if selection != read(dev / "summary.json")["selection"]:
        raise ValueError("Dev selection changed after the report was written")
    return cfg, selection


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all", action="store_true", help="Run the full dev protocol")
    mode.add_argument("--smoke", action="store_true", help="Check all paths with four dev queries")
    mode.add_argument("--test-from", type=Path, help="Replay a completed dev suite on test")
    parser.add_argument("--test-size", type=int, choices=(1000, 10000), default=10000)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--data", type=Path, default=Path("data/quora"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--skip-build", action="store_true", help="Omit isolated build profiling")
    parser.add_argument("--cache-note", default="Sequential runs, OS page cache retained, "
                                                "mapped files read before warmup")
    args = parser.parse_args()
    frozen = None
    if args.test_from:
        previous, frozen = frozen_plan(args.test_from)
        cfg = configuration(Path(previous["root"]), Path(previous["data"]), previous["device"],
                            previous["threads"], previous["batch_size"], args.cache_note,
                            "test", args.test_size, False)
        cfg["dev_run"] = str(args.test_from.resolve())
    else:
        if min(args.threads, args.batch_size) < 1:
            parser.error("Use positive thread and batch counts")
        cfg = configuration(args.root, args.data, args.device, args.threads, args.batch_size,
                            args.cache_note, "dev", 4 if args.smoke else 5000, args.smoke)
    cfg["profile_build"] = args.all and not args.skip_build
    suffix = "smoke" if args.smoke else cfg["split"]
    run = args.output / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ_") + suffix)
    print(f"Writing {run}", flush=True)
    run_suite(run, cfg, frozen)


if __name__ == "__main__":
    main()
