# Serving choices (phase 8)

Phase 8 chooses how the fine-tuned model (`paper-radar-bge-base-source2-step189`) is served:
the runtime of the encoder, the storage of the vectors in Qdrant with the search depth, and
the fusion with BM25. Every choice is made on A2 (1,995 synthetic queries, questions and
keyword queries, on held-out papers, section "Validation sets" of
[finetune.md](finetune.md)), A2 being the validation set closest to real use. A is
reported for the encoder. LitSearch and SCIDOCS are not used here.

## Rules set before any measure

These rules were written on 2026-12-02, before any measure of phase 8 on A2 or A.

Every difference d is paired (candidate minus reference), with a 95% bootstrap interval over
queries (2,000 resamples, `paper_radar.eval.metrics.paired_bootstrap`, as in phase 7).

### Encoder: ONNX int8 against torch

- **Candidate.** The model exported to ONNX (float32, opset 18) and quantized with the
  dynamic int8 quantization of ONNX Runtime, weights per channel. Per channel was chosen
  over per tensor on the cosine to torch of 200 corpus documents drawn with seed 777
  (median 0.989 against 0.966), before any measure on A2 or A.
- **Reference.** torch in float32 on CPU, as the current encoder service.
- **Setting.** Exact cosine search as in phase 7: A2 ranks the 200,000 pool papers, A the
  pool and the 5,000 A documents. The pool vectors are those of the corpus encoding on
  Kaggle (torch, float16 on T4), the vectors of the index. The A documents are encoded on
  CPU by torch. Two cases:
  - *queries*: the queries are encoded by the candidate, the documents are unchanged. This
    is the search path of the API.
  - *queries and new documents*: the relevant documents (the 1,995 A2 papers, the 5,000 A
    documents) are also encoded by the candidate, the other documents are unchanged. This
    is the case of a paper added by the daily sync, which goes through the encoder service.
- **Rule.** The encoder service moves to ONNX int8 if, in both cases, the interval of d
  (nDCG@10, int8 minus torch) on A2 is not entirely below 0. A is reported, not used for the
  choice. The vectors of the collection stay those of torch, and the model identity stays
  its name and the sha256 of its weights.
- **Also measured.** Latency of one query (batch of 1, p50 and p95 over the A2 queries),
  throughput of documents (1,000 corpus documents at 512 tokens, batching of the service),
  model size, all on the local CPU with the same number of threads.

### Vectors in Qdrant and search depth

- **Setting.** The 1,995 A2 queries search the whole rebuilt collection (3.27 million
  papers and the daily updates); the relevant document is the paper itself. Queries are
  encoded once, by torch, and shared by every configuration. Top 100.
- **Configurations.** Three storages, each crossed with `hnsw_ef` 64 and 128 (6 runs):
  - float32: the original vectors, memory tier `cold` (on disk), no quantization;
  - int8: scalar quantization (`int8`, quantile 0.99) in RAM (memory tier `pinned`), search
    with `rescore` on and `oversampling` 2.0;
  - binary: binary quantization, one bit per dimension, in RAM (`pinned`), search with
    `rescore` on and `oversampling` 3.0, the starting point given by the Qdrant
    documentation.

  The original vectors stay on disk in all three, and the HNSW parameters are those of
  the index (m 16, ef_construct 100). int8 and binary are built as dense-only collections
  from the same vectors.
- **Reference.** Exact search over the float32 vectors (full scan).
- **Rule.** A configuration is admissible if the intervals of d (configuration minus
  reference) on nDCG@10 and on Recall@100 are both not entirely below 0. Production takes
  the admissible configuration with the smallest vectors in RAM (binary, then int8, then
  float32), and among those the smaller `hnsw_ef`. If none is admissible, float32 with
  `hnsw_ef` 128.
- **Also measured.** Latency per query (p50, p95, sequential gRPC requests after a warm-up
  pass), size of the vectors held in RAM, size on disk.

### Fusion with BM25

- **Modes.** Dense only; RRF of dense and BM25 with equal weights; RRF with a BM25 weight of
  0.5, then of 0.25 (dense weight 1). RRF uses k = 60 and the top 100 of each side, as in
  phase 4; BM25 is the sparse option of phase 4. The dense side uses the configuration
  chosen above.
- **Rule.** The default mode of the API is the fusion with the highest mean nDCG@10 on A2
  among those whose d against dense only has an interval entirely above 0. If there is
  none, the default is dense only. The other modes stay available through the `mode`
  parameter.
- **Also measured.** Recall@100 and latency per query.

A2 queries were generated from the abstract (SmolLM3, phase 7), so they may share more words
with the abstract than queries of real users; this favors BM25 and is a limit of the
fusion result.

## Encoder: results

Measured on the local CPU (10 torch threads, the same number for ONNX Runtime), torch
2.15.0, transformers 5.24.1, ONNX Runtime 1.32.0 ([serving_encoder.json](serving_encoder.json)).
The ONNX files are written by `paper_radar.embed.onnx_encoder` (opset 18; two exports of the
float32 graph gave the same sha256). The torch reference gives back the scores of phase 7
(A2 nDCG@10 0.9586 against 0.9587 with the GPU vectors, A 0.5133 against 0.5130).

| | torch float32 | ONNX int8 |
|---|---:|---:|
| Model file | 438 MB | 110 MB |
| One query, p50 / p95 | 76.9 / 134.9 ms | 27.5 / 44.0 ms |
| Documents at 512 tokens | 3.25 per s | 5.88 per s |
| Cosine to torch, median (A2 queries, A documents) | 1 | 0.988, 0.989 |

nDCG@10, int8 minus torch, paired, 95% interval:

| Case | A2 (1,995) | A (5,000) |
|---|---|---|
| Queries | -0.0023 [-0.0041, -0.0005] | -0.0028 [-0.0049, -0.0006] |
| Queries and new documents | -0.0028 [-0.0050, -0.0006] | -0.0032 [-0.0058, -0.0005] |

Recall@100 does not move significantly (A2 +0.0005 [0.0000, +0.0015] for the queries).

**Decision under the written rule: the encoder service stays on torch.** The loss on A2 is
small (about a quarter of a point of nDCG@10) but significant in both cases. ONNX int8 is
2.8 times faster per query and 1.8 times faster per document; a query at 77 ms (p50) on
torch remains within the budget of an interactive search.

## Vectors in Qdrant: results

Raw numbers: [serving_qdrant.json](serving_qdrant.json). The three collections
`serving_float32`, `serving_int8` and `serving_binary` hold the 3,269,967 vectors of the
corpus encoding (the Kaggle run of the fine-tuned model), without the papers added since
by the daily sync, which the setting above had included; the A2 papers are all in the
corpus. Each was built in about 8 min of upload and 5 to 16 min of indexing (7 segments).

The exact reference is computed with numpy over the same float32 vectors, shard by shard
(`qdrant_grid.exact_rankings`): an exact search in Qdrant reads the 10 GB of cold vectors
for each query (8 s per query here). On 20 queries, the numpy and Qdrant exact top 100 were
identical, order included. Exact search gives nDCG@10 0.8688 and Recall@100 0.9795 on A2.

| Storage | `hnsw_ef` | nDCG@10 | d nDCG@10 | Recall@100 | d Recall@100 | p50 / p95 |
|---|---:|---:|---|---:|---|---:|
| float32 | 64 | 0.8360 | -0.0328 [-0.0406, -0.0251] | 0.9384 | -0.0411 [-0.0501, -0.0321] | 37.0 / 50.0 ms |
| float32 | 128 | 0.8503 | -0.0185 [-0.0246, -0.0131] | 0.9554 | -0.0241 [-0.0306, -0.0175] | 62.9 / 81.5 ms |
| int8 | 64 | 0.8551 | -0.0137 [-0.0192, -0.0089] | 0.9594 | -0.0201 [-0.0266, -0.0140] | 8.7 / 13.1 ms |
| int8 | 128 | 0.8590 | -0.0098 [-0.0144, -0.0057] | 0.9654 | -0.0140 [-0.0191, -0.0090] | 10.5 / 14.9 ms |
| binary | 64 | 0.8440 | -0.0248 [-0.0317, -0.0183] | 0.9479 | -0.0316 [-0.0396, -0.0241] | 9.9 / 14.3 ms |
| binary | 128 | 0.8538 | -0.0150 [-0.0205, -0.0103] | 0.9599 | -0.0196 [-0.0256, -0.0140] | 12.9 / 21.3 ms |

| Storage | Searched in RAM | Vectors on disk | HNSW graph |
|---|---:|---:|---:|
| float32 | none (vectors `cold`, read through the page cache) | 10.05 GB | 0.19 GB |
| int8 | 2.51 GB (`pinned`) | 10.05 GB + 2.52 GB | 0.19 GB |
| binary | 0.31 GB (`pinned`) | 10.05 GB + 0.31 GB | 0.21 GB |

**Decision under the written rule: float32 with `hnsw_ef` 128, the fallback, which is the
setting production already had.** No configuration is admissible: every one loses
significantly against exact search, on both metrics.

The loss comes from the HNSW search, not from the quantization:

- The quantized searches do better than float32 at the same `hnsw_ef`. With rescoring,
  Qdrant fetches `limit x oversampling` candidates (200 for int8, 300 for binary), which
  widens the graph search beyond `hnsw_ef`; float32 at `hnsw_ef` 256 lands close to int8 at
  128, which is consistent with that reading.
- A diagnostic outside the rule ([serving_qdrant_hnsw_ef.json](serving_qdrant_hnsw_ef.json),
  not used for the choice) searched `serving_float32` deeper: `hnsw_ef` 256 gives nDCG@10
  0.8580 (d -0.0108 [-0.0154, -0.0069]) at 114 ms p50, `hnsw_ef` 512 gives 0.8625
  (d -0.0064 [-0.0101, -0.0032]) at 205 ms p50. The gap shrinks with the depth but stays
  significant, so the graph built with `m` 16 and `ef_construct` 100 limits the recall at
  3.27 million vectors.
- The float32 latencies include reads of the cold vectors from disk (10 GB, more than the
  free page cache of the machine), which the quantized searches avoid until the rescoring
  of their candidates.

The fallback is worse than int8 with `hnsw_ef` 128 on quality (nDCG@10 -0.0087) and on
latency (63 ms against 10 ms at p50). Changing the rule, the grid or the HNSW parameters of
the index is a change of plan; the decision taken after these measures is in
[Storage chosen after the grid](#storage-chosen-after-the-grid).

## Fusion with BM25: results

Raw numbers: [serving_fusion.json](serving_fusion.json). The 1,995 A2 queries searched the
collection behind the alias (`arxiv_source2_step189`, 3,276,823 points with the daily
updates) through `paper_radar.search`, the code of the API, with the dense side chosen above
(float32, `hnsw_ef` 128). RRF `k` 60, top 100 of each side. Latency is the Qdrant request
only (query vectors encoded beforehand), measured while the five collections of the
machine (production, the previous one and the three of the grid) shared its 31 GiB of RAM,
so the dense latency is higher here than in the grid.

| Mode | nDCG@10 | d nDCG@10 | Recall@100 | d Recall@100 | p50 / p95 |
|---|---:|---|---:|---|---:|
| dense only | 0.8590 | | 0.9649 | | 116.2 / 141.2 ms |
| RRF, BM25 weight 1 | 0.9046 | +0.0456 [+0.0384, +0.0527] | 0.9930 | +0.0281 [+0.0206, +0.0356] | 123.9 / 149.1 ms |
| RRF, BM25 weight 0.5 | 0.9069 | +0.0478 [+0.0399, +0.0554] | 0.9940 | +0.0291 [+0.0216, +0.0366] | 125.4 / 150.6 ms |
| RRF, BM25 weight 0.25 | 0.9066 | +0.0476 [+0.0389, +0.0559] | 0.9920 | +0.0271 [+0.0201, +0.0346] | 127.3 / 153.4 ms |

**Decision under the written rule: the default mode of the API is RRF with a BM25 weight of
0.5** (`paper_radar.serving.production`: `DEFAULT_MODE = "hybrid"`, `bm25_weight = 0.5`).
All three fusions are significantly above dense only; weight 0.5 has the highest mean, by
0.0003 over weight 0.25 and 0.0023 over equal weights, differences far inside the noise.

Reading, without changing the decision:

- The gain is large on A2, whose queries were written from the abstract and share its words
  (see the caveat above). It is not measured on queries written by people.
- BM25 also makes up for the recall lost by the HNSW search: the hybrid Recall@100 (0.994)
  is above that of exact dense search (0.9795, previous section).
- The dense score here (0.8590) is higher than that of `serving_float32` at the same
  setting (0.8503). The two collections hold different HNSW graphs over almost the same
  vectors (the production one also holds the 6,856 papers of the daily sync and was updated
  by it); the gap was not analyzed further.

## Storage chosen after the grid

Decision of 2026-12-03, taken after the measures and outside the written rule.

**Why the rule is set aside.** The rule admitted a configuration only if its loss against
exact search was not significant. It had no non-inferiority margin: with 1,995 queries,
every HNSW search loses significantly against exact search, so the rule could admit nothing
and fell back to float32 with `hnsw_ef` 128. That fallback is dominated by int8 with
`hnsw_ef` 128, on quality (d nDCG@10 -0.0185 against -0.0098) and on latency (62.9 against
10.5 ms at p50). The rule thus picked a dominated option.

**Choice: int8 with `hnsw_ef` 128**, as measured in the grid: scalar int8, quantile 0.99,
`pinned` in RAM, `rescore` on, `oversampling` 2.0 (`paper_radar.serving.production`). The
grid was not extended.

**Applied in place** to `arxiv_source2_step189`, the collection behind the alias, by
`paper_radar.serving.apply_storage` (raw numbers:
[serving_storage.json](serving_storage.json)). The alias was not touched. The update of the
quantization took 1,824 s of optimization, with the collection searchable throughout.

| | Before | After |
|---|---:|---:|
| Points | 3,279,304 | 3,279,304 |
| Quantization | none | int8, quantile 0.99, `pinned` |
| Collection on disk (allocated) | 16.18 GB | 18.76 GB |
| Vectors searched in RAM | none | 2.52 GB |

New collections built by `paper_radar.index.build` take the same storage
(`store.create_collection` with `production.STORAGE`).

**Check on A2** ([serving_fusion_int8.json](serving_fusion_int8.json)): the fusion measure
was run again on the collection, with the int8 dense side, as a check. Same queries,
settings and code as [Fusion with BM25: results](#fusion-with-bm25-results); the five other
collections of phase 8 had been deleted by then, so the Qdrant latencies are not comparable
with that run. The last column is paired against the same mode on float32 (the first run).

| Mode | nDCG@10 | Recall@100 | p50 / p95 (Qdrant) | d nDCG@10 int8 minus float32 |
|---|---:|---:|---:|---|
| dense only | 0.8643 | 0.9724 | 10.8 / 13.2 ms | +0.0053 [+0.0020, +0.0089] |
| RRF, BM25 weight 1 | 0.9108 | 0.9930 | 18.5 / 24.2 ms | |
| RRF, BM25 weight 0.5 | 0.9128 | 0.9935 | 18.9 / 24.1 ms | +0.0060 [+0.0027, +0.0097] |
| RRF, BM25 weight 0.25 | 0.9131 | 0.9920 | 18.4 / 23.9 ms | |

- Dense only on int8 is above float32 on the same collection, on nDCG@10 and on Recall@100
  (+0.0075 [+0.0035, +0.0120]), consistent with the grid: the rescoring of 200 candidates
  widens the graph search.
- Applied as written to this run, the fusion rule would pick a BM25 weight of 0.25: d
  nDCG@10 0.25 minus 0.5 is +0.0003 [-0.0024, +0.0029], and d Recall@100 is -0.0015
  [-0.0035, 0.0000]. **The default stays RRF with a BM25 weight of 0.5**, the decision of
  the first run; this run is a check, and the two weights are equal within noise.

**Through the API** (300 A2 queries sent one at a time to `/search` from the host, after 50
warm-up requests, top 10): p50 / p95 105 / 232 ms for `dense`, 154 / 262 ms for `hybrid`,
17 / 22 ms for `bm25`. Before int8, `hybrid` took about 220 to 260 ms per request. The torch
query encoder (p50 76.9 ms, [Encoder: results](#encoder-results)) is now most of the dense
and hybrid time. `/health` reports the same model and sha256 for the index and the encoder,
and the live tests (`tests/integration/test_api_live.py`) pass.

## Production after phase 8

| Part | Setting |
|---|---|
| Encoder service | torch, float32, CPU (`paper-radar-encoder:0.2.0-finetuned`) |
| Dense vectors | float32 on disk (`memory: cold`) and int8 in RAM (`pinned`, quantile 0.99), HNSW `m` 16, `ef_construct` 100, searched with `hnsw_ef` 128, `rescore` on, `oversampling` 2.0 |
| Default mode of `/search` | hybrid, RRF `k` 60, weights dense 1 and BM25 0.5, top 100 of each side |
| Other modes | `dense`, `bm25`, through the `mode` parameter |
