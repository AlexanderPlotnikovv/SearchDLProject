# Quora retrieval architecture

BM25 matches words and MiniLM finds paraphrases by vector similarity across 522,931 English questions.

The [Streamlit demo](app.py) uses [SearchEngine](src/pipeline.py) for retrieval, fusion, text lookup and optional reranking. The [experiment suite](src/experiments.py) uses the same engine.

## How the offline build works

```text
BEIR Quora
  corpus.jsonl ─────┐
  queries.jsonl ────┼── prepare.py ── validate IDs, text and relevance labels
  qrels/*.tsv ──────┘       │
                            │ corpus questions in file order
                            ├── doc_ids.npy      row ID → BEIR ID
                            └── corpus.sqlite    row ID → BEIR ID and question
                                      │
                  ┌───────────────────┴────────────────────┐
                  │                                        │
          Lowercase and split                     MiniLM + L2 normalization
                  │                                        │
           BM25S postings                        embeddings_384.npy
                  │                                        │
                bm25/                  ┌───────────┬───────┴────────────┐
                                       │           │                    │
                                    Flat IP       HNSW          Shared IVF centroids
                                                                   ┌────┴────┐
                                                                IVF-Flat   IVF-PQ
```

### Data and identity

[prepare.py](src/prepare.py) uses the official BEIR splits for tuning (5,000 queries) and held-out evaluation (10,000 queries). MiniLM uses pretrained weights. FAISS learns clusters and compression codebooks from corpus vectors alone.

Preparation rejects duplicate IDs, empty texts and judgments with missing records. The local build found disjoint dev and test IDs, no query–corpus ID overlap and at least one non-self positive per query.

The zero-based corpus line number (`row_id`) identifies the SQLite row, BM25 posting, embedding row and FAISS result. The original `doc_id` remains a string for BEIR comparisons. Identical texts with distinct IDs remain separate.

Row `55775` maps to BEIR ID `"57533"` and “How can I learn Python faster and effectively?” Rebuild all artifacts together if you replace or reorder the corpus.

### Lexical path

The [tokenizer](src/text.py) lowercases queries and documents and extracts Unicode word sequences, including numbers, single letters and common words.

```text
How can I learn Python fast? → [how, can, i, learn, python, fast]
```

[build.py](src/build.py) sends tokens to BM25S. Its compressed sparse column matrix stores document rows and precomputed BM25 contributions for each term. The saved index has 5,745,581 term–document entries.

BM25S sums contributions for known terms. The searcher keeps positive scores and breaks ties by ascending row ID. Queries with no known terms return no hits.

### Dense path

The encoder uses the `sentence-transformers/all-MiniLM-L6-v2` tokenizer on the original text. It sorts questions by length to reduce padding, encodes batches of up to 256 and restores corpus order. The matrix has shape `(522931, 384)` and dtype `float32`.

All four FAISS indexes use the same matrix. Unit normalization makes the inner product of query and document vectors equal to cosine similarity.

| Index | How it retrieves candidates | Configuration |
|---|---|---|
| Flat | Scores every full vector. Provides the exact reference ranking. | `IndexFlatIP` |
| HNSW | Traverses a graph of neighboring questions using full vectors. | `M=32`, `efConstruction=200`, default `efSearch=128` |
| IVF-Flat | Selects nearby clusters and scores their full vectors. | 1,024 lists, default `nprobe=32` |
| IVF-PQ | Searches the same cluster layout using compressed vector codes. | 48 subquantizers, 8 bits each, default `nprobe=32` |

Both IVF variants train on 100,000 corpus vectors sampled uniformly without replacement (seed 42). IVF-PQ reuses the coarse centroids learned by IVF-Flat and trains its own compression codebooks. Both then index every document using the same partition.

PQ reduces each vector from 1,536 to 48 bytes (32×). Index files also store metadata, IDs and codebooks.

## What happens during a search

[Searcher](src/search.py) loads one index. The first dense text request loads cached MiniLM. Later requests reuse the model and encode each query. On macOS, a separate worker avoids PyTorch and FAISS OpenMP conflicts. Pass a 384-dimensional vector to `search_vector` to skip encoding.

1. `search(query, k=100, exclude_id=...)` allows one extra result for self-exclusion when given the original BEIR ID.
2. For a top-100 request with `rescore=True`, IVF-PQ reranks up to 1,000 valid candidates by exact cosine similarity using their memory-mapped original vectors.
3. The ranked `list[Hit]` contains `row_id: int`, `doc_id: str` and `score: float`. Ranks start at one. BM25 and dense scores use different scales.
4. `lookup(root, hits)` fetches only the requested SQLite texts in rank order.

### Hybrid cascade

[SearchEngine](src/pipeline.py) runs BM25 and dense retrieval sequentially. Each returns up to 100 hits and excludes the query ID during evaluation.

1. [Fusion](src/fusion.py) groups hits by row ID. Each branch contributes `1 / (60 + rank)` for the first occurrence (ranks start at 1) or zero for a miss. Exact fractions preserve ties. Lower row IDs win ties.
2. The top 50 retain both branch ranks and their RRF rank. SQLite supplies their texts. Without reranking, the top ten follow RRF order.
3. [Reranking](src/rerank.py) scores only the fused candidates with `cross-encoder/quora-distilroberta-base` (default batch size 32). Results sort by descending score (0 to 1), then by RRF rank.
4. `SearchResult` holds both branch rankings, the fused pool, final hits and stage timings. The app requests up to 50 hits to reuse their texts, displays ten and fetches missing comparison texts outside the timer.

Streamlit caches one engine configuration. A lock serializes requests. Changing the index or search depth can reload the engine. Toggling reranking reuses the indexes.

### Example from the local build

Run both searches from the repository root in the [prepared environment](README.md#run-locally).

```bash
python -m src.search bm25 "How can I learn Python fast?" -k 1
python -m src.search ivfpq "How can I learn Python fast?" --rescore -k 1
```

| Method | BEIR ID | First result | Score |
|---|---|---|---:|
| BM25 | 35962 | How can I learn advanced Python? | 7.9679 |
| IVF-PQ with rescoring | 57533 | How can I learn Python faster and effectively? | 0.9353 |

All four dense indexes ranked the same question first. [Results for 10,000 test queries](experiments/README.md)

## Evaluation protocol

[experiments.py](src/experiments.py) runs each configuration in a separate process against the full corpus. All methods use the same query order. The evaluator sorts IDs as strings, shuffles them with seed 42 and takes the requested prefix.

| Method | Sweep | Runs |
|---|---|---:|
| BM25 and exact Flat | One baseline each | 2 |
| HNSW | efSearch 128, 256, 512 | 3 |
| IVF-Flat, IVF-PQ and IVF-PQ with exact rescoring | nprobe 8, 32, 64 for each | 9 |
| RRF and RRF with cross-encoder | Same selected dense branch | 2 |

### Selection and replay

1. On 5,000 dev queries, keep the fastest HNSW setting by index p95 with ANN Recall@100 ≥ 0.95. If none qualifies, minimize index p95 among settings tied for highest recall. Drop all IVF variants below 0.95, including PQ and rescored variants.
2. Compare that HNSW setting, eligible IVF variants and exact Flat. Among methods within 0.01 nDCG@10 of the best, minimize **index p95**. Dense methods share encoding and lookup costs.
3. Compare BM25, the selected dense branch and both hybrids built from it. Within 0.01 nDCG@10 of this group’s best score, minimize **end-to-end p95**.

In steps 2 and 3, latency ties favor higher nDCG@10, then ascending method name.

Both test runs replay all 16 configurations from one completed dev plan. The runner verifies the saved selection and a digest of document IDs only. Keep the indexes, model cache and data unchanged. The [published results](experiments/README.md) use 10,000 test queries for quality and a subset of 1,000 for latency.

### Quality and statistical comparisons

[Evaluation](src/evaluate.py) uses positive, non-self judgments and averages over all queries, including misses. The [metrics module](src/metrics.py) scores nDCG@10, MRR@10 and Precision@1 before and after the cross-encoder reranks the same candidates.

- Binary nDCG@10 rewards labeled duplicates near the top.
- MRR@10 averages reciprocal ranks of the first labeled hit, with zero for a miss in the top ten.
- Precision@1 scores one for a labeled first hit and zero otherwise, including empty rankings.
- Recall@50 measures the share of a query’s labeled duplicates retrieved in the first 50 candidates before reranking.
- ANN Recall@100 measures overlap with the exact Flat top 100.

[Analysis](src/analysis.py) checks dev vector norms and similarities, traces dense top-100 misses through BM25, fusion and reranking, and counts dense top-ten hits displaced by fusion.

[Significance](src/significance.py) pairs nDCG@10 by query ID. It resamples differences with replacement 10,000 times (seed 42). Percentiles 2.5 and 97.5 of the means give the 95% interval. The exact two-sided sign test compares wins and losses, excluding ties. The suite saves comparisons in `paired.csv` and recovery counts in `summary.json`.

### Timing and resources

Before warm-up, the evaluator reads SQLite and the ID map, BM25 files for lexical or hybrid runs, and original vectors for exact rescoring. The OS page cache stays enabled. Each pass warms up on the last 20 queries, then times every query individually, including those 20. Smoke runs use one warm-up and three timed queries.

- End-to-end timing includes retrieval, any query encoding and text lookup, plus fusion and optional reranking for hybrids.
- Index timing covers retrieval alone, including both branches in sequence for hybrids.

Both passes exclude metrics, serialization and Streamlit rendering. Percentiles use linear interpolation over request times.

The dev profiler copies the ID map and SQLite database to temporary storage and rebuilds each stage in a fresh process without modifying serving indexes. [Index sizes and peak RSS by process](experiments/README.md#build-and-serving-resources)

## Verification

In a separate Apple Silicon build, HNSW (80 s) and the two IVF indexes (21 s combined) built concurrently. MPS encoding took about 151 s and Flat took 0.3 s. The published profile ran stages sequentially. Both exclude downloads and dataset preparation.

Run `python -m pytest -q`. The [small tests](tests/test_search.py) use deterministic vectors and real indexes. The [full build test](tests/test_full.py) reloads all branches and checks norms, self-exclusion, shared IVF centroids and cosine scores against the source matrix. The cascade test checks reranking and exclusion. Add `-rs` to see which integration tests lack artifacts or weights. See the [full suite instructions](README.md#reproduce-the-experiments).
