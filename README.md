# Duplicate Question Search on Quora

[Deep Learning for Search course project](https://go.teachbase.ru/education/listener/course_player/sessions/1408127/materials/3812031) · Fall 2026

**Status** — Offline indexing, BM25, dense retrieval and IVF-PQ rescoring are implemented. Fusion, reranking, evaluation and the demo are planned.

The application will suggest ten existing questions as a forum user types a question in English. For example, a search for *How can I learn Python fast?* should rank *What is the quickest way to master Python?* above *How can I learn Java fast?* The corpus contains questions only.

The main experiment asks how much memory and latency we can save while preserving retrieval quality. A second experiment tests whether lexical matching recovers duplicates missed by dense retrieval.

## Run locally

Use Python 3.12 from the repository root. Allow about 3.3 GiB for the full artifacts, plus the dataset, model cache and Python environment. The first build needs internet access.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.prepare --download
python -m src.build
python -m pytest -q
```

Preparation assigns zero-based row IDs in corpus file order and validates both supplied splits. If you already extracted Quora under `data/quora/`, omit `--download`. Rebuild all indexes after changing the corpus or its order. Keep `data/`, `artifacts/` and `.venv/` local. Git ignores them.

The encoder selects a device automatically. On Apple Silicon, use `--device mps` to explicitly request the GPU. The default batch size is 256. Reduce it with `--batch-size 64` if memory is tight. On macOS, the CLI isolates PyTorch from FAISS to avoid conflicting OpenMP libraries. MiniLM is cached in `data/hf/hub/` and search runs offline.

If you built the earlier lexical index, run `python -m src.build --stages bm25` once. The new [BM25 implementation](src/bm25.py) uses its own file format. Existing MiniLM embeddings and FAISS indexes remain compatible.

Rebuild individual stages using existing inputs. The `ivf` stage always builds both IVF variants from one set of centroids. Training uses a uniform sample of 100,000 vectors with seed 42. Every index contains the full corpus.

```bash
python -m src.build --stages bm25
python -m src.build --stages encode --device mps
python -m src.build --stages flat hnsw ivf --threads 8
```

### Search saved indexes

```bash
python -m src.search bm25 "How can I learn Python fast?" -k 5
python -m src.search flat "How can I learn Python fast?"
python -m src.search hnsw "How can I learn Python fast?" --ef-search 128
python -m src.search ivf "How can I learn Python fast?" --nprobe 32
python -m src.search ivfpq "How can I learn Python fast?" --nprobe 32 --rescore
```

The CLI prints score, original ID and text. The Python API defaults to 100 hits. Reuse a searcher across requests. On macOS, put calls in a main guard so the encoder worker can start safely.

```python
from src.search import Searcher, lookup

if __name__ == "__main__":
    engine = Searcher("ivfpq", nprobe=32)
    hits = engine.search("How can I learn Python fast?", k=100, rescore=True)
    for hit, text in zip(hits[:10], lookup(engine.root, hits[:10])):
        print(hit.row_id, hit.doc_id, hit.score, text)
```

Pass `exclude_id` as the original BEIR string ID to omit a self-match before truncation. BM25 returns only positive matches. A blank query returns an empty list. Use `engine.search_vector(vector, k=100)` with a 384-dimensional NumPy vector to measure dense search separately from encoding. The first text request loads the encoder. Later requests reuse the model and encode the query again.

Run `python -m pytest tests/test_bm25.py tests/test_search.py` for small offline tests. The full BM25 test runs as soon as the lexical index is built. The dense smoke test requires the FAISS indexes, embeddings and cached encoder.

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

The [implemented architecture](ARCHITECTURE.md) covers the offline build, retrieval paths and local checks. The diagram below also includes planned fusion, reranking and demo stages.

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
                  Quora DistilRoBERTa cross-encoder
                                |
                       Top 10 in Streamlit
```

### Offline indexing

1. Store question text in SQLite. Give every document a stable integer row ID and keep a mapping to the original BEIR ID. Both retrieval branches use the same row IDs.
2. Lowercase and tokenize questions consistently across indexing and search. Build the inverted index and precompute BM25 weights with our [Python implementation](src/bm25.py).
3. Encode questions in batches with [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). Save L2-normalized 384-dimensional float32 embeddings.
4. Build FAISS IndexFlatIP for exact search and IndexHNSWFlat for approximate graph search. Both use inner product, which equals cosine similarity for unit vectors.
5. Train IVF-Flat and IVF-PQ on the same normalized vectors. Use the same coarse centroids and inner-product metric to isolate the effect of compression.

### Online retrieval

Each branch returns ranked row IDs and scores. Reciprocal rank fusion (RRF) adds up `1 / (60 + rank)` across lists containing each document. Ranks start at 1. Break ties by row ID. This avoids calibrating BM25 scores against cosine similarities.

The planned reranker is [`cross-encoder/quora-distilroberta-base`](https://huggingface.co/cross-encoder/quora-distilroberta-base). We chose it because it was trained to identify duplicate questions on Quora. For example, questions about learning Python and learning Java share a topic but require different answers.

After RRF, fetch up to 50 candidate texts from SQLite. The cross-encoder will jointly encode each query–candidate pair and assign a duplicate score between 0 and 1. Sort by descending score, break ties by RRF rank and return the top 10.

The demo will show BM25, dense and hybrid results side by side, including latency and the original ranks of each candidate.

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
| 5 | RRF + Quora DistilRoBERTa | Does reranking improve the top 10 enough to justify the extra latency? |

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

### Reranking evaluation

Compare the original RRF top 10 with the reranked top 10 using the same queries and candidate pools. Report the sample size, changes in nDCG@10 and MRR@10, and added p50 and p95 latency. Since the model was trained on Quora, disclose any known training overlap with BEIR Quora and flag unverified overlap as a limitation.

## Project files

| File | Responsibility |
|---|---|
| src/prepare.py | Corpus validation, SQLite, ID mapping and evaluation splits |
| src/build.py | Encoding and index construction |
| src/bm25.py | Inverted index, BM25 weighting, persistence and scoring |
| src/search.py | Sparse and dense retrieval, optional exact rescoring |
| src/text.py | Shared BM25 tokenizer and MiniLM encoder |
| src/evaluate.py (planned) | Quality metrics, resource measurements and run logs |
| app.py (planned) | Interactive Streamlit demo |

## Final analysis

Present the user problem, one live query, the architecture and the rationale for each component. Compare all runs in a table and plot nDCG@10 against p95 latency with memory usage indicated. Trace one successful retrieval and one failure through the cascade. Explain the final configuration choice and report hardware requirements separately for index construction and serving.
