# Duplicate Question Search on Quora

The [Streamlit app](app.py) searches 522,931 English Quora questions for duplicates. The corpus contains no answers.

For *How can I learn Python fast?*, BM25 ranks *How can I learn advanced Python?* first. Exact vector search ranks *How can I learn Python faster and effectively?* first. The [architecture guide](ARCHITECTURE.md) explains how the two rankings combine.

## Search results

We selected **MiniLM with HNSW at efSearch 128** on 5,000 development queries. It ranked a labeled duplicate first on 8,036 of 10,000 test queries, three fewer than exact Flat.

| Method | nDCG@10 | MRR@10 | Precision@1 | Recall@50 | End-to-end p95 (ms) |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.7426 | 0.7377 | 0.6547 | 0.9273 | 4.44 |
| Flat | 0.8755 | 0.8675 | 0.8039 | 0.9889 | 20.41 |
| HNSW 128 | 0.8752 | 0.8672 | 0.8036 | 0.9884 | 4.55 |
| BM25 + HNSW 128 with RRF | 0.8343 | 0.8287 | 0.7533 | 0.9885 | 11.77 |
| RRF + cross-encoder | 0.8060 | 0.7807 | 0.6897 | 0.9885 | 120.43 |

The p95 values come from a separate run on the first 1,000 shuffled test queries on an Apple M4 Pro. Flat had lower p95 than HNSW in the full run. See the [experiment report](experiments/README.md) for all 16 configurations and the timing comparison.

## Run locally

Run from the repository root with Python 3.12. The first build needs internet access and about 3.3 GiB for artifacts, plus space for data, cached models and Python.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.prepare --download
python -m src.build
python -m src.rerank --download
python -m pytest -q -rs
python -m streamlit run app.py --server.address 127.0.0.1
```

If `data/quora/` already contains the extracted dataset, omit `--download`. Rebuild all indexes after replacing or reordering the corpus. Keep `data/`, `artifacts/` and `.venv/` local. Git ignores them.

The encoder picks a device automatically. On Apple Silicon, `--device mps` selects the GPU. If memory is tight, reduce the default batch of 256 with `--batch-size 64`. On macOS, the CLI runs PyTorch separately from FAISS to avoid OpenMP conflicts. Search uses the offline MiniLM cache in `data/hf/hub/`.

The `ivf` stage trains both variants on the same uniform sample of 100,000 vectors (seed 42). They share centroids and index the full corpus.

```bash
python -m src.build --stages bm25
python -m src.build --stages encode --device mps
python -m src.build --stages flat hnsw ivf --threads 8
```

## Streamlit demo

Open [localhost:8501](http://127.0.0.1:8501), enter a question and press **Search**, or choose an example. With indexes and models cached, restart from the repository root with `python -m streamlit run app.py`.

- **Top matches** lists each question, its ID and both branch ranks alongside its fused rank. Arrows show how far reranking moved it.
- **Compare rankings** displays the top ten from each stage side by side.
- **Stage timings** separates lexical search, dense retrieval, fusion, text lookup and reranking. The first request includes model loading.

The sidebar defaults to HNSW with reranking. Choose an index, adjust HNSW depth or IVF probes, or enable exact IVF-PQ rescoring. Press **Search** to apply changes. Disable reranking if you lack cross-encoder weights.

## Search architecture

```text
English question
    ├── BM25S lexical search ──────────────── top 100 ─┐
    └── MiniLM → FAISS → optional rescoring ─ top 100 ─┘
                          ↓
              Reciprocal rank fusion (top 50)
                          ↓
                 SQLite text lookup
                          ↓
             Optional Quora cross-encoder
                          ↓
                    Top 10 questions
```

[MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) encodes queries and documents as normalized 384-dimensional vectors. [FAISS](https://github.com/facebookresearch/faiss) supports Flat, HNSW, IVF-Flat and IVF-PQ. The [Quora cross-encoder](https://huggingface.co/cross-encoder/quora-distilroberta-base) scores each shortlisted question together with the query.

Add `--no-rerank` to inspect RRF alone.

```bash
python -m src.pipeline "How can I learn Python fast?" --dense hnsw -k 10
```

### Search saved indexes

```bash
python -m src.search bm25 "How can I learn Python fast?" -k 5
python -m src.search flat "How can I learn Python fast?"
python -m src.search hnsw "How can I learn Python fast?" --ef-search 128
python -m src.search ivf "How can I learn Python fast?" --nprobe 32
python -m src.search ivfpq "How can I learn Python fast?" --nprobe 32 --rescore
```

The CLI prints score, original ID and text. The Python API defaults to 100 hits. Reuse the searcher across requests. On macOS, guard the entry point so the encoder worker can start safely.

```python
from src.search import Searcher, lookup

if __name__ == "__main__":
    engine = Searcher("ivfpq", nprobe=32)
    hits = engine.search("How can I learn Python fast?", k=100, rescore=True)
    for hit, text in zip(hits[:10], lookup(engine.root, hits[:10])):
        print(hit.row_id, hit.doc_id, hit.score, text)
```

Pass the original BEIR string ID as `exclude_id` to remove self-matches before truncation. BM25 keeps only positive scores. Blank queries return an empty list.

Use `engine.search_vector(vector, k=100)` with a 384-dimensional NumPy vector to time retrieval alone. The first dense text request loads the encoder. Later requests reuse it and re-encode each query.

Run `python -m pytest tests/test_search.py` offline. With local artifacts, the full smoke test also checks every index and re-encodes a retrieved question.

## Dataset

The full [BEIR Quora corpus](https://github.com/beir-cellar/beir#available-datasets) contains 522,931 questions, above the 500,000-object minimum. [Download the dataset](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/quora.zip).

| File | Purpose |
|---|---|
| corpus.jsonl | Indexable questions with original document IDs |
| queries.jsonl | Evaluation queries |
| qrels/dev.tsv | Relevance judgments for tuning |
| qrels/test.tsv | Held-out judgments for final evaluation |

Preparation assigns zero-based row IDs in corpus order and checks both splits for ID uniqueness, empty text, relevance coverage and query–document ID overlap. Evaluation allows 101 hits per branch, removes the query by original ID and keeps up to 100. Identical texts with distinct IDs remain separate.

## Reproduce the experiments

The full suite requires prepared indexes and both models in the local cache.

| Command | Scope |
|---|---|
| `python -m src.experiments --smoke --device cpu` | Check all 16 configurations on four dev queries against the full corpus. Smoke runs cannot supply the test plan. |
| `python -m src.experiments --all` | Tune on 5,000 dev queries and profile a temporary rebuild. `--skip-build` reuses existing artifacts without measuring build costs. |
| `python -m src.experiments --test-from results/<dev_run_id>` | Supply the completed dev directory. Evaluate its frozen settings on 10,000 test queries for quality, paired statistics and BM25 recovery. |
| `python -m src.experiments --test-from results/<dev_run_id> --test-size 1000` | Replay the same dev plan on 1,000 test queries for latency. |

Each run creates a directory under `results/` with per-method settings, rankings and timings.

| Output | Contents |
|---|---|
| `report.html` | Interactive comparison |
| `summary.csv` | Metrics by method |
| `summary.json` | Selection, BM25 recovery counts and build profile when available |
| `paired.csv` | Paired nDCG@10 differences, bootstrap intervals and exact sign tests |

### Reading the results

- BEIR labels determine nDCG@10, MRR@10, Precision@1 (share of queries with a labeled duplicate at rank one) and candidate Recall@50. ANN Recall@100 measures overlap with exact Flat neighbors.
- After 20 warm-ups per configuration, full runs time each request sequentially. Index and end-to-end timings come from separate passes.
- Memory figures separate index size, peak process RSS and, on macOS, worker RSS. IVF-PQ rescoring also maps the original vectors into memory.
- Only dev results guide [parameter selection](ARCHITECTURE.md#evaluation-protocol).

## Code map

| Files | Responsibility |
|---|---|
| [prepare](src/prepare.py), [build](src/build.py), [text](src/text.py) | Data validation, SQLite, tokenization, embeddings and indexes |
| [search](src/search.py), [fusion](src/fusion.py), [rerank](src/rerank.py), [pipeline](src/pipeline.py) | Candidate retrieval, fusion, reranking and orchestration |
| [metrics](src/metrics.py), [evaluate](src/evaluate.py), [resources](src/resources.py) | Quality, latency and resource measurement |
| [experiments](src/experiments.py), [analysis](src/analysis.py), [significance](src/significance.py), [report](src/report.py) | Parameter selection, vector analysis, paired comparisons and reports |
| [experiments](experiments/README.md) | Published tables, plots and reproduction steps |
| [app.py](app.py), [tests](tests/) | Interactive demo and automated checks |
