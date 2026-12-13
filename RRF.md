# Connecting retrieval to reciprocal rank fusion

[Searcher](src/search.py) returns the two rankings needed for RRF. Fusion itself is a follow-up task. Run the [local build](README.md#run-locally) first. Both searchers must use artifacts built from the same corpus in the same order.

## Get the two rankings

Save this example as a Python file in the project root and run it inside the virtual environment. The main guard lets macOS start a separate MiniLM worker safely. For a service or evaluation loop, create both searchers once and reuse them.

```python
from src.search import Hit, Searcher, lookup


def retrieve(
    sparse: Searcher,
    dense: Searcher,
    query: str,
    query_id: str | None = None,
) -> tuple[list[Hit], list[Hit]]:
    """Return BM25 and dense hits after excluding the original query ID."""
    return (
        sparse.search(query, k=100, exclude_id=query_id),
        dense.search(query, k=100, exclude_id=query_id),
    )


if __name__ == "__main__":
    sparse = Searcher("bm25")
    dense = Searcher("hnsw", ef_search=128)
    rankings = retrieve(sparse, dense, "How can I learn Python fast?")
    for branch, hits in zip(("bm25", "hnsw"), rankings):
        print(branch, len(hits), lookup(sparse.root, hits[:1]))
```

For a live query, leave `query_id` unset. During evaluation pass the original BEIR query ID as a string. Each branch requests an extra candidate internally, removes the matching ID and keeps up to 100 hits. Identical texts with distinct IDs remain eligible.

| Field | Type | Use in fusion |
|---|---|---|
| `Hit.row_id` | `int` | Join rankings and fetch text from SQLite. Zero is a valid ID. |
| `Hit.doc_id` | `str` | Preserve the original ID for qrels and result exports. |
| `Hit.score` | `float` | Keep for debugging. Compute RRF from positions alone. |

Switch the dense constructor to `Searcher("flat")`, `Searcher("ivf", nprobe=32)` or `Searcher("ivfpq", nprobe=32)` as needed. For exact rescoring, add `rescore=True` to the IVF-PQ search call. It reranks up to 1,000 valid candidates before returning the requested hits. Use this final ranking for fusion.

## Proposed fusion contract

The following signature describes the function to implement. It is not currently exported by the package.

```python
from collections.abc import Sequence
from src.search import Hit


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Hit]],
    k: int = 60,
    top_n: int = 50,
) -> list[Hit]:
    """Return unique hits ordered by descending RRF score and ascending row ID."""
    ...
```

1. For each ranking, assign ranks with `enumerate(hits, start=1)`. Keep each branch's rank by row ID for the demo.
2. Sum `1 / (k + rank)` for each occurrence of a row across branches. Here `k=60` is the fusion constant. The separate `search(k=100)` argument controls retrieval depth.
3. Create one new `Hit` per row, retaining its original IDs and putting the fused score in `score`. Sort by `(-hit.score, hit.row_id)` and keep the first 50.
4. Fetch candidate texts with `lookup(sparse.root, fused_hits)`. The returned strings follow the same order. Display the first ten or pass the 50 candidates to the optional reranker.

## Worked example for a unit test

Suppose BM25 returns rows `[7, 4, 9]` and dense returns `[4, 7, 2]`.

| Row | BM25 rank | Dense rank | RRF score |
|---:|---:|---:|---:|
| 4 | 2 | 1 | 1/62 + 1/61 |
| 7 | 1 | 2 | 1/61 + 1/62 |
| 2 | — | 3 | 1/63 |
| 9 | 3 | — | 1/63 |

Expected order is `[4, 7, 2, 9]`. Both ties resolve by ascending row ID. An absent row contributes zero for that branch. BM25 can return an empty list for unknown tokens, in which case the dense ordering survives. Two empty rankings should yield an empty result.
