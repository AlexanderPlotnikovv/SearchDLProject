# Duplicate Question Search on Quora

Find existing questions that express the same intent as an English query. The [Streamlit app](app.py) searches **522,931 Quora questions** and shows how word matching, semantic search and reranking change the top ten. The corpus contains questions only.

For *How can I learn Python fast?*, BM25 puts *How can I learn advanced Python?* first. Exact vector search retrieves *How can I learn Python faster and effectively?* first. The [architecture guide](ARCHITECTURE.md) traces the two paths and explains how their rankings are combined.

## Run locally

Use Python 3.12 from the repository root. Allow about 3.3 GiB for the full artifacts, plus the dataset, model cache and Python environment. The first build needs internet access.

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

Preparation assigns zero-based row IDs in corpus file order and validates both supplied splits. If you already extracted Quora under `data/quora/`, omit `--download`. Rebuild all indexes after changing the corpus or its order. Keep `data/`, `artifacts/` and `.venv/` local. Git ignores them.

The encoder selects a device automatically. On Apple Silicon, use `--device mps` to explicitly request the GPU. The default batch size is 256. Reduce it with `--batch-size 64` if memory is tight. On macOS, the CLI isolates PyTorch from FAISS to avoid conflicting OpenMP libraries. MiniLM is cached in `data/hf/hub/` and search runs offline.

Rebuild individual stages using existing inputs. The `ivf` stage always builds both IVF variants from one set of centroids. Training uses a uniform sample of 100,000 vectors with seed 42. Every index contains the full corpus.

```bash
python -m src.build --stages bm25
python -m src.build --stages encode --device mps
python -m src.build --stages flat hnsw ivf --threads 8
```

## Streamlit demo

Open [localhost:8501](http://127.0.0.1:8501). Enter a question and press **Search**, or select an example. With the indexes and model cache already in place, start the app directly from the repository root with `python -m streamlit run app.py`.

- **Top matches** shows each question, its document ID and its positions in both retrieval branches and the fused list. Arrows show how far each candidate moved after reranking.
- **Compare rankings** displays the top ten from each stage side by side.
- **Stage timings** separates lexical search, dense retrieval, fusion, text lookup and reranking. The first request includes model loading.

The sidebar defaults to HNSW with reranking enabled. Switch indexes to tune HNSW search depth, change IVF probe counts or enable exact rescoring for IVF-PQ. Press **Search** to apply changes. To run without cross-encoder weights, disable reranking. The full experiment suite requires both models in the local cache.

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

Run the hybrid cascade from the command line. Add `--no-rerank` to inspect RRF alone.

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

Run `python -m pytest tests/test_search.py` for small offline tests. The full smoke test additionally checks all saved indexes and re-encodes a retrieved question when the artifacts are available.

## Dataset

Use the full [BEIR Quora corpus](https://github.com/beir-cellar/beir#available-datasets) of approximately 523,000 questions, above the 500,000-object minimum. [Download the dataset](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/quora.zip).

| File | Purpose |
|---|---|
| corpus.jsonl | Indexable questions with original document IDs |
| queries.jsonl | Evaluation queries |
| qrels/dev.tsv | Relevance judgments for tuning |
| qrels/test.tsv | Held-out judgments for final evaluation |

Check unique IDs, empty texts, relevance coverage and overlap between query and document IDs. During evaluation, request 101 hits per branch, remove the query itself by original ID and keep the first 100 valid hits. Preserve distinct IDs for genuine duplicates.

## Reproduce the experiments

Run these commands from the repository root after preparing the indexes and caching both models.

| Command | Scope |
|---|---|
| `python -m src.experiments --smoke --device cpu` | Check all 16 configurations on four development queries using the full corpus. |
| `python -m src.experiments --all` | Tune on 1,000 development queries and profile a separate temporary rebuild. Add `--skip-build` to reuse existing artifacts without measuring build costs. |
| `python -m src.experiments --test-from results/<dev_run_id>` | Replace the path with the completed development run directory. Replay its frozen settings on 10,000 test queries. Add `--test-size 1000` for the smaller evaluation. |

Each run writes to a new directory under `results/`. Open `report.html` for the interactive comparison, `summary.csv` for the table or `summary.json` for the selection and paired reranking analysis. Each method has its own configuration, rankings and latency samples. A smoke run verifies integration and cannot serve as a frozen development plan.

### Reading the results

- **Search quality** uses nDCG@10, MRR@10 and candidate Recall@50 against BEIR judgments. ANN Recall@100 measures agreement with exact Flat neighbors.
- **Latency** covers index retrieval and end-to-end search separately. The standard protocol warms up on 20 queries and times 200 individual requests.
- **Memory** includes index file sizes and peak process RSS. On macOS, the report lists the model worker separately. IVF-PQ rescoring also accesses the original vectors through a memory map.
- **Selection** uses development data only. The [evaluation protocol](ARCHITECTURE.md#evaluation-protocol) describes the parameter sweep and selection rule.
- **Limitation** The cross-encoder was trained on Quora. Overlap between its training pairs and BEIR evaluation pairs has not been verified.

## Code map

| Files | Responsibility |
|---|---|
| [prepare](src/prepare.py), [build](src/build.py), [text](src/text.py) | Data validation, SQLite, tokenization, embeddings and indexes |
| [search](src/search.py), [fusion](src/fusion.py), [rerank](src/rerank.py), [pipeline](src/pipeline.py) | Candidate retrieval, fusion, reranking and orchestration |
| [metrics](src/metrics.py), [evaluate](src/evaluate.py), [resources](src/resources.py) | Quality, latency and resource measurement |
| [experiments](src/experiments.py), [analysis](src/analysis.py), [report](src/report.py) | Parameter selection, vector analysis and reports |
| [app.py](app.py), [tests](tests/) | Interactive demo and automated checks |
