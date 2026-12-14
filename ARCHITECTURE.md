# Quora retrieval architecture

The project indexes **522,931 English questions** and supports two ways to find duplicates. BM25 ranks questions by matching words. MiniLM represents questions as vectors so that paraphrases can match even when their wording differs. Both paths return the same document identifiers, which makes their results directly comparable.

The implementation covers dataset preparation, offline indexing, search, optional IVF-PQ rescoring and text lookup. The [Streamlit demo](app.py) uses [SearchEngine](src/pipeline.py) for fusion and optional cross-encoder reranking. The [experiment suite](src/experiments.py) evaluates the same cascade.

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

[prepare.py](src/prepare.py) uses the official BEIR splits. Every index contains the entire corpus. The 5,000 development queries and 10,000 test queries are held separately for tuning and final evaluation. The relevance labels are used for validation only. MiniLM uses pretrained weights, and FAISS learns its clusters and compression codebooks from corpus vectors alone.

Preparation rejects duplicate IDs, empty texts and relevance judgments that reference missing records. The local build found no overlap between query and corpus IDs. Every query had at least one relevant document other than itself. The development and test sets were disjoint.

Each corpus line gets a zero-based integer `row_id`. The same number identifies the SQLite row, BM25 posting, embedding matrix row and FAISS result. The original `doc_id` stays a string for comparison with BEIR labels. Equal texts with different IDs remain separate documents.

For example, row `55775` maps to BEIR ID `"57533"` and the question “How can I learn Python faster and effectively?” A change to corpus order would change this mapping. Rebuild all artifacts together after replacing or reordering the corpus.

### Lexical path

The shared [tokenizer](src/text.py) lowercases text and extracts Unicode word sequences. It keeps numbers, single letters and common words. The same function processes documents and queries.

```text
How can I learn Python fast? → [how, can, i, learn, python, fast]
```

[build.py](src/build.py) passes those tokens to BM25S. Its inverted index uses a compressed sparse column matrix. Each term points to document rows and precomputed BM25 contributions. The saved index contains **5,745,581 term–document entries**.

At search time, BM25S sums the contributions for known query terms. The searcher keeps positive scores and resolves ties by ascending row ID. A query containing only unknown terms produces an empty ranking.

### Dense path

The encoder processes the original question text with the tokenizer bundled with `sentence-transformers/all-MiniLM-L6-v2`. It sorts questions by length to reduce padding, encodes batches of 256 and writes each vector back to its original row. The saved matrix has shape `(522931, 384)` and dtype `float32`.

Each vector is normalized to unit length. The inner product of a normalized query and document equals their cosine similarity. All four FAISS indexes use this metric and start from the same matrix.

| Index | How it retrieves candidates | Configuration |
|---|---|---|
| Flat | Scores every full vector. Provides the exact reference ranking. | `IndexFlatIP` |
| HNSW | Traverses a graph of neighboring questions using full vectors. | `M=32`, `efConstruction=200`, default `efSearch=128` |
| IVF-Flat | Selects nearby clusters and scores their full vectors. | 1,024 lists, default `nprobe=32` |
| IVF-PQ | Searches the same cluster layout using compressed vector codes. | 48 subquantizers, 8 bits each, default `nprobe=32` |

Both IVF variants train on one uniform sample of 100,000 corpus vectors drawn without replacement with seed 42. IVF-Flat learns the coarse centroids first. IVF-PQ reuses them and trains its compression codebooks. Sharing centroids lets us compare compression with the same partition of the corpus. Every document is added after training.

A full vector takes 1,536 bytes. A PQ code takes 48 bytes, a 32-fold reduction in the vector payload. The complete files also contain index metadata, IDs and codebooks.

## What happens during a search

[Searcher](src/search.py) loads one selected index. The first dense text request loads the cached MiniLM model. On macOS, a separate worker keeps PyTorch and FAISS from loading conflicting OpenMP runtimes in one process. Subsequent requests reuse the model and encode each new query. Call `search_vector` with a 384-dimensional vector to bypass text encoding.

1. `search(query, k=100, exclude_id=...)` ranks candidates and allows one extra result for self-exclusion. The optional exclusion uses the original BEIR ID.
2. With `rescore=True`, IVF-PQ retrieves up to 1,000 valid candidates for a top-100 request. It memory-maps the original embeddings, reads the candidate rows and sorts them by exact cosine score. Rescoring can change their order but cannot recover a document outside the candidate set.
3. The caller receives a ranked `list[Hit]`. Each hit contains `row_id: int`, `doc_id: str` and `score: float`. Rank is the one-based list position. BM25 and dense scores use different scales.
4. `lookup(root, hits)` reads texts from SQLite in ranking order. Keeping lookup separate lets callers fetch only the rows they need.

### Hybrid cascade

[SearchEngine](src/pipeline.py) runs BM25 and one dense searcher sequentially. Both branches use the same row IDs. The engine requests up to 100 hits per branch and excludes the original query ID during evaluation.

1. [Fusion](src/fusion.py) groups hits by row ID. Each branch contributes `1 / (60 + rank)` for the first occurrence of a document, starting at rank 1. A missing hit contributes zero. Exact rational arithmetic preserves ties, which are resolved by ascending row ID.
2. The top 50 fused candidates retain both branch ranks and their RRF rank. SQLite supplies their texts. With reranking disabled, the first ten stay in RRF order.
3. [Reranking](src/rerank.py) scores each query–candidate pair with `cross-encoder/quora-distilroberta-base` in batches of 32 by default. Scores range from 0 to 1. The engine sorts by descending score and uses RRF rank for ties. A candidate missing from the fused pool cannot be recovered.
4. The returned `SearchResult` contains both original rankings, the fused pool, final hits and stage timings. The app requests up to 50 final hits for text reuse and displays ten. It fetches missing comparison texts separately, outside the pipeline timer.

The Streamlit resource cache keeps one engine configuration at a time. A lock serializes requests to the shared engine. Changing the index or search depth can reload the engine. Switching reranking on or off reuses the same indexes.

### Example from the local build

Run these commands from the repository root in the [prepared environment](README.md#run-locally).

```bash
python -m src.search bm25 "How can I learn Python fast?" -k 1
python -m src.search ivfpq "How can I learn Python fast?" --rescore -k 1
```

| Method | BEIR ID | First result | Score |
|---|---|---|---:|
| BM25 | 35962 | How can I learn advanced Python? | 7.9679 |
| IVF-PQ with rescoring | 57533 | How can I learn Python faster and effectively? | 0.9353 |

All four dense indexes returned the same first question in this example. This single query illustrates the two retrieval paths. Aggregate retrieval quality remains to be measured.

## Evaluation protocol

[experiments.py](src/experiments.py) runs each configuration in a separate process. All methods use the same sampled query IDs (seed 42) and full corpus. The suite compares 14 single-branch configurations and two hybrid variants.

| Method | Sweep | Runs |
|---|---|---:|
| BM25 and exact Flat | One baseline each | 2 |
| HNSW | efSearch 128, 256, 512 | 3 |
| IVF-Flat, IVF-PQ and IVF-PQ with exact rescoring | nprobe 8, 32, 64 for each | 9 |
| RRF and RRF with cross-encoder | Same selected dense branch | 2 |

On development data the suite keeps the HNSW setting with the lowest index p95 among those reaching ANN Recall@100 of 0.95. If none qualifies, it keeps the fastest among those with the highest recall. The dense branch is then selected by lowest end-to-end p95 within 0.01 absolute nDCG@10 of the best eligible dense method. The same quality tolerance and latency rule select the final method across eligible baselines and both hybrid variants.

The test run replays all configurations from the completed development plan. It checks the ID map digest and the saved selection. Keep the indexes, model cache and data unchanged between runs. The digest covers document IDs only.

[Evaluation](src/evaluate.py) measures Recall@50 on the candidate pool before final truncation. For reranking, nDCG@10 and MRR@10 are computed before and after scoring the same pool. [Analysis](src/analysis.py) inspects embedding norms, compares labeled pairs with random unlabeled pairs and traces example documents through the cascade.

## Verification

On the local Apple Silicon Mac, encoding took about 151 seconds on MPS. Flat took 0.3 seconds, HNSW took 80 seconds and the two IVF indexes took 21 seconds together. These are individual build observations. The HNSW and IVF builds ran concurrently. Downloads and dataset preparation are excluded.

Run `python -m pytest -q` to reproduce the checks. The [small tests](tests/test_search.py) use deterministic vectors and real indexes. The [full build test](tests/test_full.py) checks vector norms, reloads every branch, verifies self-exclusion, compares the IVF centroids and checks cosine scores against the source matrix. The full cascade test also checks reranking and document exclusion. Run with `-rs` to identify skipped integration tests when artifacts or model weights are missing. See the [run instructions](README.md#reproduce-the-experiments) for the full suite.
