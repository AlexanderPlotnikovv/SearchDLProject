# Quora duplicate search results

[Project](../README.md) | [Evaluation protocol](../ARCHITECTURE.md#evaluation-protocol) | [Dev](results/dev.csv) | [Test quality](results/test.csv) | [Latency](results/latency.csv) | [Paired comparisons](results/paired.csv)

We chose **MiniLM with HNSW at efSearch 128** on dev. On 10,000 test queries, HNSW ranked a labeled duplicate first 8,036 times, compared with 8,039 for exact Flat. Adding BM25 through reciprocal rank fusion (RRF) cut that count to 7,533. The cross-encoder reduced it to 6,897.

Latency comes from a separate run on 1,000 of the test queries. Numbers after HNSW and IVF denote efSearch and nprobe, respectively.

| Method | nDCG@10 | MRR@10 | Precision@1 | Recall@50 | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.7426 | 0.7377 | 0.6547 | 0.9273 | 3.16 | 4.44 |
| Flat | 0.8755 | 0.8675 | 0.8039 | 0.9889 | 12.06 | 20.41 |
| HNSW 128 | 0.8752 | 0.8672 | 0.8036 | 0.9884 | 3.91 | 4.55 |
| IVF-Flat 64 | 0.8734 | 0.8657 | 0.8024 | 0.9855 | 5.11 | 5.47 |
| IVF-PQ 64 | 0.8392 | 0.8281 | 0.7530 | 0.9800 | 3.97 | 4.34 |
| IVF-PQ 64 + rescore | 0.8734 | 0.8657 | 0.8024 | 0.9855 | 5.70 | 6.67 |
| RRF | 0.8343 | 0.8287 | 0.7533 | 0.9885 | 9.30 | 11.77 |
| RRF + cross-encoder | 0.8060 | 0.7807 | 0.6897 | 0.9885 | 84.70 | 120.43 |

![Test nDCG@10 versus end-to-end p95 on a logarithmic time axis. HNSW 128 is highlighted in green.](plots/quality-latency.svg)

Flat’s p95 was 4.48 times HNSW’s on 1,000 queries. [The ordering reversed in the longer run](#latency-across-runs), even for the same query IDs.

## Dataset and evaluation

Each index covers all 522,931 English questions in [BEIR Quora](https://github.com/beir-cellar/beir#available-datasets). We kept identical texts with distinct IDs, excluded self-matches and counted positive judgments as duplicates. Dev and test IDs are disjoint. All methods used the same shuffled order per run (seed 42).

| Run directory under `results/` | Queries | Published measurements |
|---|---:|---|
| `20261216T094743465892Z_dev` | 5,000 | Selection, vector analysis and build profile |
| `20261216T105106742637Z_test` | 10,000 | Quality, paired comparisons and BM25 recovery |
| `20261216T132058008294Z_test` | 1,000 | Latency and serving memory on the first 1,000 shuffled test IDs |

We average each [metric](../src/metrics.py) over all queries. Misses and empty rankings score zero.

| Metric | What counts |
|---|---|
| Binary nDCG@10 | Labeled duplicates earn more credit near the top. |
| MRR@10 | Reciprocal rank of the first labeled duplicate in the top ten. |
| Precision@1 | A labeled duplicate in first place. |
| Recall@50 | Fraction of the query’s labeled duplicates in the first 50 candidates before reranking. |
| ANN Recall@100 | Overlap with Flat’s exact top 100, independent of duplicate labels. |

## Embedding analysis

All 384-dimensional MiniLM corpus vectors had unit length within 0.00001, so we used inner products for cosine search.

Mean cosine similarity was 0.8715 for 7,626 labeled dev pairs and 0.0449 for random pairs. For each labeled pair we kept the query and drew one random document, excluding self-matches and known positives. Random pairs may include unlabeled duplicates. The comparison does not measure how well MiniLM separates close neighbors. [Histogram data](results/vectors.json)

![Distribution of cosine similarity for 7,626 labeled and 7,626 random dev pairs.](plots/similarity.svg)

## Experiment design and selection

We tested 16 configurations, including three HNSW depths (128, 256, 512) and three IVF variants at 8, 32 and 64 probes. Both hybrids used the dense branch selected on dev.

All three HNSW settings exceeded 0.95 dev ANN Recall@100. Only two of nine IVF settings met that threshold.

| Eligible dense method | Dev ANN Recall@100 | Dev nDCG@10 | Index p95 (ms) | End-to-end p95 (ms) |
|---|---:|---:|---:|---:|
| Flat | Reference | 0.87562 | 9.23 | 21.20 |
| HNSW 128 | 0.99283 | 0.87555 | 0.84 | 7.16 |
| IVF-Flat 64 | 0.95973 | 0.87429 | 2.02 | 9.82 |
| IVF-PQ 64 + rescore | 0.95694 | 0.87429 | 3.03 | 11.71 |

All four eligible methods scored within 0.01 nDCG@10 of the best. HNSW 128 had the lowest index p95.

The final comparison minimized end-to-end p95 within the same tolerance. Only HNSW 128 cleared 0.86555. BM25 scored 0.74166, RRF 0.83249 and the reranked cascade 0.80260. We froze the choice before both test runs. [All dev results](results/dev.csv)

## Retrieval experiments

### Lexical and exact dense retrieval

Flat put a labeled duplicate first on 1,492 more queries than BM25. Its full vector scan supplies the exact top 100 for ANN Recall@100.

### Approximate search

Raising HNSW efSearch from 128 to 512 nearly tripled index p95 (0.65 to 1.90 ms). ANN Recall@100 rose from 0.99250 to 0.99913, with little change in nDCG@10 (0.87517 to 0.87539).

For IVF-Flat, raising nprobe from 8 to 64 increased ANN Recall@100 from 0.82407 to 0.95932 and nDCG@10 from 0.85792 to 0.87336.

![HNSW neighbor recall, index p95 and end-to-end p95 at three search depths.](plots/hnsw.svg)

### Compression and exact rescoring

At 64 probes, PQ shrank the IVF-Flat index from 771.5 to 29.8 MiB. Test nDCG@10 fell from 0.8734 to 0.8392. Rescoring up to 1,000 candidates by exact cosine similarity and keeping the best 100 restored nDCG@10 to 0.8734. ANN Recall@100 still trailed IVF-Flat (0.95654 vs 0.95932).

![Index size, test nDCG@10 and request latency for IVF variants at 64 probes.](plots/compression.svg)

The 29.8 MiB index excludes the 766.0 MiB vector file needed for rescoring. With rescoring, peak main-process RSS rose from 115.1 to 882.7 MiB in the latency run.

## Fusion and reranking

BM25 and HNSW 128 returned up to 100 candidates each. [RRF](../src/fusion.py) summed reciprocal ranks with equal weights and offset 60, then kept 50 candidates. Relative to HNSW alone, Recall@50 rose by 0.00011 and nDCG@10 fell by 0.04088. The experiment cannot isolate BM25’s contribution from the effect of equal weighting.

The [Quora cross-encoder](https://huggingface.co/cross-encoder/quora-distilroberta-base) reranked the same 50 candidates per query. It gained 1,151 labeled first hits and lost 1,787, a net loss of 636 (6.36 percentage points of Precision@1). Reranking alone took 75.89 ms at p50 and 110.43 ms at p95.

![First-hit quality, nDCG and end-to-end p95 before and after each cascade stage.](plots/cascade.svg)

### What BM25 recovered

HNSW missed 394 of 15,675 labeled pairs in its top 100. BM25 recovered 98 across 67 queries. RRF kept 33 in the top 50. Of those, four reached the RRF top ten and 19 reached the reranked top ten.

![BM25 recovered 98 pairs missed by HNSW. The last two bars compare alternative rankings of the same pool.](plots/recovery.svg)

RRF displaced 1,038 of the 13,369 labeled pairs in HNSW’s top ten and added 414, a net loss of 624. The additions include documents HNSW ranked below tenth. [Pair and first-hit counts](results/lexical_recovery.json)

### Paired comparisons

We subtracted baseline nDCG@10 per query before rounding. We drew 10,000 bootstrap samples of 10,000 queries with replacement (seed 42). The middle 95% of the sample means give the interval. The exact two-sided sign test compares wins and losses, excluding ties. [Full precision results](results/paired.csv)

| Method vs baseline | Mean ΔnDCG@10 | 95% bootstrap interval | Wins / ties / losses | Sign test p |
|---|---:|---:|---:|---:|
| HNSW 128 vs BM25 | +0.13255 | [+0.12634, +0.13882] | 3,507 / 5,562 / 931 | <0.001 |
| RRF vs HNSW 128 | −0.04088 | [−0.04501, −0.03679] | 1,219 / 6,704 / 2,077 | <0.001 |
| Reranked vs RRF | −0.02828 | [−0.03452, −0.02202] | 2,129 / 5,264 / 2,607 | <0.001 |
| Reranked vs HNSW 128 | −0.06916 | [−0.07452, −0.06394] | 1,364 / 5,855 / 2,781 | <0.001 |
| HNSW 128 vs Flat | −0.00032 | [−0.00070, −0.00004] | 0 / 9,996 / 4 | 0.125 |

The bootstrap interval excludes zero for HNSW versus Flat, but just four queries differed, all in Flat’s favor. With four observations, the sign test (p = 0.125) gives little evidence either way. These results do not establish equivalence.

Intervals assume independent queries, with no multiple-comparison adjustment. The HNSW vs BM25 p-value is too small to represent as a float and appears as zero in the CSV.

### Two ranking errors

| Query ID → labeled document ID | BM25 rank | HNSW rank | RRF rank | Reranked |
|---|---:|---:|---:|---:|
| 351957 → 92002 | 80 | 4 | 17 | 1 |
| 304845 → 304846 | 1 | 1 | 1 | Outside top 10 |

For “What is the best course for learning data structures?”, RRF pushed “What are the good ways to learn Data Structures?” out of the top ten. The cross-encoder ranked it first.

For “How can I become more humorous?”, both branches ranked “How do you become more humorous?” first. The cross-encoder chose “How do I become funny?” (64531). This plausible match earned no credit because it lacks a positive judgment for that query.

## Build and serving resources

We ran FAISS with eight CPU threads on an Apple M4 Pro with 24 GiB unified memory. MPS handled MiniLM batches of up to 256 questions and cross-encoder batches of up to 32 pairs. [Build records](results/build.json) list Python and package versions.

| Separate build stage | Seconds | Peak RSS (MiB) |
|---|---:|---:|
| BM25 | 6.58 | 650.6 |
| MiniLM encoding | 400.05 | 1,561.3 |
| Flat | 0.41 | 1,588.6 |
| HNSW | 225.93 | 1,744.0 |
| IVF-Flat and IVF-PQ together | 15.23 | 2,342.9 |

Dev builds used temporary storage and one process per stage. Times exclude downloads and dataset preparation.

On 1,000 HNSW 128 queries, peak RSS reached 983.2 MiB in the main process and 568.2 MiB in the model worker. Peaks may occur at different times. These figures cannot establish minimum RAM or GPU memory requirements.

### Latency across runs

Each configuration ran in a fresh process with the OS page cache enabled. We read mapped files, warmed up on the last 20 queries, then timed all queries sequentially, including those 20.

End-to-end timing covers retrieval, lookup and any encoding, fusion or reranking. The index pass times retrieval alone. Both exclude Streamlit rendering.

| End-to-end p95 (ms) | Dedicated 1,000 | Same 1,000 IDs in full run | Full 10,000 |
|---|---:|---:|---:|
| Flat | 20.41 | 12.12 | 12.12 |
| HNSW 128 | 4.55 | 20.40 | 19.37 |
| RRF | 11.77 | 16.15 | 15.76 |
| RRF + cross-encoder | 120.43 | 186.72 | 227.54 |

The p95 ordering reversed even with identical timed queries. Warm-up queries differed, and we lack thermal telemetry. The runs cannot establish a stable speed ratio. [Latency by method and run](results/latency.csv)

## Recommendation and limits

For Quora, we recommend HNSW 128. The cascade put fewer labeled duplicates first and took longer in the 1,000-query run. IVF-PQ without rescoring trades ranking quality for a smaller index.

The cross-encoder trained on Quora. Overlap with BEIR evaluation pairs remains unverified. We tested one machine and one corpus size with sequential requests, so scaling and concurrent traffic remain untested.

## Reproduce the report

Follow the [setup instructions](../README.md#run-locally). Run from the project root without changing indexes, model cache or data. Allow about 3.3 GiB of temporary space for the rebuild. These commands use MPS on Apple Silicon.

```bash
python -m src.experiments --all --device mps
python -m src.experiments --test-from "results/<dev_run_id>"
python -m src.experiments --test-from "results/<dev_run_id>" --test-size 1000
```

Use the directories printed by the runner. Both test runs must use the same completed dev directory. The [exporter](export.py) recomputes Precision@1 from judgments, checks it against saved reciprocal ranks and strips local paths from the build profile.

```bash
python -m experiments.export "results/<dev_run_id>" "results/<test_run_id>" "results/<latency_run_id>" results/review
python -m experiments.plots results/review results/review-plots
```

Redraw all six figures with `python -m experiments.plots experiments/results results/review-plots`. If dev selects a branch other than HNSW 128, update the hybrid names and labels in the [plot script](plots.py).
