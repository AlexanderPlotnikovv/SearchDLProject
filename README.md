# Duplicate Question Search on Quora

[Deep Learning for Search course project](https://go.teachbase.ru/education/listener/course_player/sessions/1408127/materials/3812031) · Fall 2026

**Status** — Design and evaluation plan. Implementation and benchmark results are pending.

The application will suggest ten existing questions as a forum user types a question in English. For example, a search for *How can I learn Python fast?* should rank *What is the quickest way to master Python?* above *How can I learn Java fast?* The corpus contains questions only.

The main experiment asks how much memory and latency we can save while preserving retrieval quality. A second experiment tests whether lexical matching recovers duplicates missed by dense retrieval.

## Dataset

Use the full [BEIR Quora corpus](https://github.com/beir-cellar/beir#available-datasets) of approximately 523,000 questions, above the 500,000-object minimum. [Download the dataset](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/quora.zip).

| File | Purpose |
|---|---|
| corpus.jsonl | Indexable questions with original document IDs |
| queries.jsonl | Evaluation queries |
| qrels/dev.tsv | Relevance judgments for tuning |
| qrels/test.tsv | Held-out judgments for final evaluation |

Check unique IDs, empty texts, relevance coverage and overlap between query and document IDs. During evaluation, request 101 hits per branch, remove the query itself by original ID and keep the first 100 valid hits. Preserve distinct IDs for genuine duplicates.

## Search architecture

```text
                        Question
                       /        \
              Tokenization             MiniLM → L2
                    |                         |
                  BM25                    FAISS index
                    |                         |
                Top 100                   Top 100
                     \                       /
                      Reciprocal rank fusion
                                |
                         Top 50 candidates
                                |
                        SQLite text lookup
                                |
                      Optional cross-encoder
                                |
                       Top 10 in Streamlit
```

### Offline indexing

1. Store question text in SQLite. Give every document a stable integer row ID and keep a mapping to the original BEIR ID. Both retrieval branches use the same row IDs.
2. Lowercase and tokenize questions consistently across indexing and search. Build an inverted index with BM25S.
3. Encode questions in batches with [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). Save L2-normalized 384-dimensional float32 embeddings.
4. Build FAISS IndexFlatIP for exact search and IndexHNSWFlat for approximate graph search. Both use inner product, which equals cosine similarity for unit vectors.
5. Train IVF-Flat and IVF-PQ on the same normalized vectors. Use the same coarse centroids and inner-product metric to isolate the effect of compression.

### Online retrieval

Each branch returns ranked row IDs and scores. Reciprocal rank fusion (RRF) adds up `1 / (60 + rank)` across lists containing each document. Ranks start at 1. Break ties by row ID. This avoids calibrating BM25 scores against cosine similarities.

Fetch the top 50 texts from SQLite. Return the first ten by RRF score or rerank the 50 query–question pairs with a cross-encoder. The demo will show BM25, dense and hybrid results side by side, including latency and the original ranks of each candidate.

## Storage

| Artifact | Role |
|---|---|
| artifacts/corpus.sqlite | Question text keyed by row ID |
| artifacts/doc_ids.npy | Original document IDs in index order |
| artifacts/bm25/ | Sparse index |
| artifacts/embeddings_384.npy | Source vectors for rebuilding indexes and exact rescoring |
| artifacts/{flat,hnsw,ivf,ivfpq}.index | Saved FAISS configurations |

Load one FAISS configuration at a time. Flat, HNSWFlat and IVF-Flat store full vectors in RAM. IVF-PQ stores compressed codes. For exact rescoring, memory-map the original embeddings and read only the candidate rows.

## Evaluation

### Main comparisons

| Iteration | Methods | Question |
|---|---|---|
| 1 | BM25 and Flat | How do lexical and exact dense retrieval compare? |
| 2 | HNSW and IVF-Flat | How much latency can approximate search save at a given recall? |
| 3 | IVF-PQ with and without exact rescoring | How much memory does compression save, and how much quality can rescoring recover? |
| 4 | BM25 + dense retrieval with RRF | Does fusion improve on each branch alone? |

Use the same 384-dimensional MiniLM embeddings throughout. Inspect vector norms and similarity distributions for random pairs and labeled duplicates on development data. Select the dense branch on development data before testing fusion.

### Protocol

- Use up to 1,000 development queries for tuning. Target all 10,000 test queries. If compute is limited, preselect 1,000 test queries with seed 42 and use the same IDs for all methods. Keep the full corpus in every run.
- Set HNSW M to 32 and efConstruction to 200. Sweep efSearch over 128, 256 and 512. Choose the fastest setting with ANN Recall@100 of at least 0.95 on development data. If none qualifies, report the shortfall and use the highest-recall setting.
- Rank methods by nDCG@10 and report MRR@10. Measure Recall@50 against relevance judgments before reranking. Separately compute ANN Recall@100 as the mean fraction of exact Flat neighbors recovered by the approximate index.
- Warm up with 20 queries, then time 200 individual requests. Report p50 and p95 for index search and for the complete request including query encoding and text lookup. Disable query embedding caching for end-to-end measurements.
- Measure build time, index file size and peak process RSS for building and serving in separate processes. Record encoding time, hardware, accelerator, thread count, batch size and package versions.
- On development data, choose the lowest end-to-end p95 among methods within 0.01 absolute nDCG@10 of the best. Freeze the choice before test evaluation. Save query IDs, configuration, per-query rankings and metrics under `results/<run_id>/`.

### IVF and rescoring

**Compressed retrieval and exact rescoring.** Use 1,024 lists for both IVF indexes. Configure IVF-PQ with 48 subquantizers and 8 bits per code. Try nprobe values of 8, 32 and 64. Retrieve 1,000 valid candidates, read the corresponding original vectors through NumPy memory mapping and recompute exact cosine similarities. Keep the top 100 for RRF. Compare quality before and after rescoring. Record cache conditions because the OS can keep mapped pages in memory.

### Optional reranking

Score the top 50 RRF candidates with a [Quora cross-encoder](https://huggingface.co/cross-encoder/quora-distilroberta-base). Compare with plain RRF on identical queries. Report the sample size, ranking quality and added latency.

## Planned implementation

| File | Responsibility |
|---|---|
| src/prepare.py | Corpus validation, SQLite, ID mapping and evaluation splits |
| src/build.py | Encoding and index construction |
| src/search.py | Sparse and dense retrieval, fusion, optional rescoring and reranking |
| src/evaluate.py | Quality metrics, resource measurements and run logs |
| app.py | Interactive Streamlit demo |

## Final analysis

Present the user problem, one live query, the architecture and the rationale for each component. Compare all runs in a table and plot nDCG@10 against p95 latency with memory usage indicated. Trace one successful retrieval and one failure through the cascade. Explain the final configuration choice and report hardware requirements separately for index construction and serving.
