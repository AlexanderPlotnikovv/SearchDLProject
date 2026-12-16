"""Paired per-query nDCG@10 comparisons with bootstrap intervals and exact sign tests."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def scores(path: Path, ids: list[str]) -> np.ndarray:
    """Align per-query nDCG@10 with the suite's query order."""
    values = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            if row["query_id"] in values:
                raise ValueError(f"Duplicate query {row['query_id']} in {path}")
            values[row["query_id"]] = row["metrics"]["ndcg@10"]
    if values.keys() != set(ids):
        raise ValueError(f"Query IDs in {path} differ from the suite")
    return np.array([values[qid] for qid in ids], dtype=float)


def bootstrap(delta: np.ndarray, draws: int = 10_000, seed: int = 42) -> tuple[float, float]:
    """Percentile 95% interval of the mean difference, resampling whole queries."""
    rng = np.random.default_rng(seed)
    means = np.empty(draws)
    for start in range(0, draws, 100):
        batch = means[start:start + 100]
        batch[:] = delta[rng.integers(0, len(delta), (len(batch), len(delta)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided binomial p-value over the queries whose score changed."""
    n = wins + losses
    term = tail = 1
    for i in range(min(wins, losses)):
        term = term * (n - i) // (i + 1)
        tail += term
    return min(1.0, 2 * tail / 2**n)


def pairs(selection: dict) -> list[tuple[str, str]]:
    """Each cascade stage against the previous one, plus the dense trade-offs."""
    dense, hnsw = selection["dense"], selection["hnsw"]
    fusion, rerank = f"rrf_{dense}", f"rerank_{dense}"
    candidates = [(dense, "bm25"), (fusion, dense), (rerank, fusion), (rerank, dense),
                  (hnsw, "flat"), (dense, "flat"), (hnsw, dense)]
    return list(dict.fromkeys(pair for pair in candidates if pair[0] != pair[1]))


def compare(run: Path, selection: dict, ids: list[str]) -> list[dict]:
    """Report ties separately. A few changed queries can make an interval misleading."""
    values: dict[str, np.ndarray] = {}
    rows = []
    for method, baseline in pairs(selection):
        for name in (method, baseline):
            if name not in values:
                values[name] = scores(run / name / "rankings.jsonl", ids)
        delta = values[method] - values[baseline]
        low, high = bootstrap(delta)
        wins, losses = int((delta > 0).sum()), int((delta < 0).sum())
        rows.append(dict(method=method, baseline=baseline, queries=len(ids),
                         delta_ndcg=float(delta.mean()), ci_low=low, ci_high=high,
                         wins=wins, ties=len(ids) - wins - losses, losses=losses,
                         sign_p=sign_test(wins, losses)))
    return rows


def save(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Completed dev or test suite directory")
    args = parser.parse_args()
    cfg = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    selection = json.loads((args.run / "selection.json").read_text(encoding="utf-8"))
    rows = compare(args.run, selection, cfg["query_ids"])
    save(args.run / "paired.csv", rows)
    for row in rows:
        print(f"{row['method']} vs {row['baseline']}: {row['delta_ndcg']:+.5f} "
              f"[{row['ci_low']:+.5f}, {row['ci_high']:+.5f}] "
              f"W/T/L {row['wins']}/{row['ties']}/{row['losses']} sign p={row['sign_p']:.3g}")


if __name__ == "__main__":
    main()
