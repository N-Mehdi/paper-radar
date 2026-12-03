# Corpus encoding and Qdrant indexing

Corpus: the `papers_latest` export of 2026-11-29 (cut-off 2026-11-29T23:37:52Z), 3,269,967
papers, `arxiv_corpus.parquet` with sha256 `384b1c83...6762a31`, 33 row groups of 100,000.
Model: `BAAI/bge-base-en-v1.5` at revision `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`, at most
512 tokens, CLS pooling and L2 normalization. Documents are the normalized
`title + " " + abstract`. Raw numbers are in [indexing_build.json](indexing_build.json),
[embedding_consistency.json](embedding_consistency.json),
[bm25_choice.json](bm25_choice.json), [indexing_checks.json](indexing_checks.json) and
[latency.json](latency.json).

## Encoding on Kaggle

| | |
|---|---|
| Dataset | `paper-radar-corpus`, version 1, private, CC0 |
| Code | commit `7df5bf9`, cloned from GitHub by the kernel |
| Hardware | 2 x Tesla T4, one process per GPU, float16 weights |
| Session | 2 h 01 (04:12 to 06:13 local time), wall time of the script 7,195 s |
| Throughput | 454 documents/s for the two GPUs, 233 per GPU (14,037 GPU seconds) |
| Output | 33 shards of float32 vectors, ids and manifests, plus the 5,000 dev queries, 9.5 GB |

The output was downloaded with `kaggle kernels output`, then checked against the local
export and code before any upload: run status, corpus sha256, model, revision, maximum
length, sha256 of the text code, dimension, shard checksums, ids equal to the corpus row
group of each shard, shape and dtype, and a single commit for all shards. No problem was
found. Vector norms are in [0.9999998, 1.0000001].

## CPU against GPU

200 corpus positions drawn with `random.Random(20261130).sample`, re-encoded on the local
CPU (torch 2.15.0, float32, 10 threads) and compared with the Kaggle vectors, which were
computed in float16 on the T4 (read from the shard manifests).

| Documents | Minimum cosine | Median cosine | Maximum cosine | Below 0.999 |
|---:|---:|---:|---:|---:|
| 200 | 0.9999995 | 0.9999998 | 0.9999999 | 0 |

The check passes. A gap of about 5e-7 is the expected size of float16 rounding: a relative
error near 1e-3 per component gives 1 - cos near 0.5 x (1e-3)^2.

## BM25: two options

Qdrant 1.20.2 (open source) offers two ways to run BM25, both measured:

- **sparse**: fastembed `Qdrant/bm25` computes the term frequency part on the client and
  stores sparse vectors; the collection applies the `idf` modifier, so IDF follows the corpus
  as it changes.
- **fulltext**: a full-text payload index with BM25 scoring (`TextIndexParams`, `scoring:
  bm25`) and a `TextQuery`; the text is stored in the payload and the statistics are kept per
  shard.

Both use `k = 1.2`, `b = 0.75`, lowercase words, English stopwords, the English Snowball
stemmer and a maximum token length of 40. The choice rule, set before the measurement, is
the higher nDCG@10 on the arXiv dev set (5,000 title queries, 100,000 abstracts, one relevant
document each); SCIDOCS is not used. The paired bootstrap interval is for fulltext minus
sparse.

| Option | nDCG@10 | MRR@10 | Recall@10 | Recall@100 | No hit in top 100 | Build | Query p50 / p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| sparse | 0.8892 | 0.8731 | 0.9388 | 0.9750 | 125 | 27.5 s | 4.5 / 6.9 ms |
| fulltext | 0.8886 | 0.8725 | 0.9384 | 0.9744 | 128 | 18.8 s | 6.4 / 11.8 ms |
| fulltext - sparse | -0.0005 [-0.0012, 0.0001] | -0.0006 | -0.0004 | -0.0006 | | | |

The two options are equal within noise: the interval of the nDCG@10 difference contains 0.
By the rule, **sparse** is kept. It is also faster to query and does not need the text in
the payload.

## Collection `arxiv`

| | |
|---|---|
| Points | 3,269,967, one per paper, id `uuid5(namespace, arxiv_id)` |
| `dense` | 768 float32, cosine, `memory: cold` (read from disk through mmap), HNSW `m=16`, `ef_construct=100` |
| `bm25` | sparse vectors, `idf` modifier, `avg_len` 107.06 measured on the corpus |
| Payload | `arxiv_id`, `version`, `title`, `primary_category`, `categories`, `first_submitted_at`, `update_date` |
| Payload indexes | keyword on `arxiv_id`, `primary_category`, `categories`; datetime on `update_date` |
| Hybrid | top 100 of each list, RRF with `k = 60` |

Indexing was off during the upload (`indexing_threshold: 0`) and set back to the default of
10,000 KB afterwards.

| Step | Time |
|---|---:|
| Output verification | 15 s |
| `avg_len` over the corpus (8 processes) | 335 s |
| BM25 encoding and upload (2,190 points/s) | 1,491 s |
| HNSW build until the collection is green | 2,632 s |
| Total | 74.5 min |

## Checks on the collection

- Exact count 3,269,967, equal to the corpus. The set of `arxiv_id` read back by scroll
  equals the corpus set: 0 missing, 0 unexpected, 0 point ids that differ from
  `uuid5(arxiv_id)`.
- Self-retrieval of the 5,000 dev titles, top 10. The documents contain the title, so this
  tests the index, not the search quality, which is measured on SCIDOCS in phase 5.

| Mode | Hit@10 | MRR@10 |
|---|---:|---:|
| dense | 0.9764 | 0.9417 |
| bm25 | 0.9824 | 0.9270 |
| hybrid | 0.9876 | 0.9464 |

Of the 118 dense misses, none has in its top 10 another paper whose normalized title is
identical to the query (0 also when case is ignored), so the misses are not explained by
duplicate titles.

## Latency

Machine: Intel Core i7-1365U, 12 logical CPUs, 31.0 GiB of RAM (33,270,456,320 bytes),
NVMe disk, Qdrant 1.20.2 in Docker, client qdrant-client 1.20.0 over gRPC on the same
machine. Qdrant disk use for the collection: 15.68 GB allocated (16.20 GB apparent).

| Part | GB |
|---|---:|
| Dense vectors | 10.05 |
| BM25 sparse vectors | 2.03 |
| BM25 inverted index | 1.28 |
| Payload | 1.07 |
| Payload indexes | 0.58 |
| HNSW graph | 0.52 |
| Ids and collection files | 0.16 |

Method: 1,000 dev titles drawn with seed 20261201, top 10, one query at a time, client-side
wall time. For each mode, Qdrant is stopped, the page cache of its files is dropped, and it
is started again. Pass 1 is measured cold, pass 2 is a warm-up that is not measured, pass 3 is
measured warm. The dense query vectors come from the Kaggle run, so query encoding is not
included (it is measured with the ONNX encoder in phase 8).

| Mode | Cold p50 | Cold p95 | Warm p50 | Warm p95 | Qdrant memory after |
|---|---:|---:|---:|---:|---:|
| dense | 24.9 ms | 68.8 ms | 7.0 ms | 13.0 ms | 2.87 GiB |
| bm25 | 10.8 ms | 14.9 ms | 10.6 ms | 14.6 ms | 2.83 GiB |
| hybrid | 23.4 ms | 71.0 ms | 17.4 ms | 23.2 ms | 2.88 GiB |

fastembed BM25 query encoding adds 0.02 ms at p50 and 0.04 ms at p95. The first calls are
slower (about 0.6 s in total), which raises the mean to 0.65 ms.

Notes:

- The page cache eviction (`dd iflag=nocache`, which calls `posix_fadvise DONTNEED`) does not
  drop pages that a running process maps. Checked with `mincore` on the collection files:
  65.8% of the pages stayed resident when evicting while Qdrant ran, and also after a plain
  stop; evicting after the stop left 0%, and 4.5% were resident 20 s after the start. A first
  latency run that evicted while Qdrant ran was discarded; the numbers above come from the
  corrected order.
- BM25 is as fast cold as warm. The HNSW graph (`hnsw_config.on_disk: false`) and the sparse
  index (default `memory: pinned`) are kept in RAM and loaded at start; the dense vectors
  (`memory: cold`) are read from disk on demand, which explains the cold cost of dense and
  hybrid.
- The cold pass is one pass of 1,000 queries: pages read by the first queries serve the
  later ones, so the cold p50 is lower than a lone first query would see, and the cold p95
  shows the disk reads.

## Collection `arxiv_source2_step189` (fine-tuned model)

The fine-tuned model of phase 7 (`paper-radar-bge-base-source2-step189`, weights sha256
`40ffd31f...ae123b`, not published) replaces bge-base in the index. Same corpus, same
documents and same settings as above; only the dense vectors change. Raw numbers are in
[indexing_build_finetuned.json](indexing_build_finetuned.json),
[embedding_consistency_finetuned.json](embedding_consistency_finetuned.json),
[indexing_checks_finetuned.json](indexing_checks_finetuned.json) and
[index_switch.json](index_switch.json).

Encoding on Kaggle: the same kernel as above, with the model source `finetuned`, reading the
weights from the output of `paper-radar-train-pilot-source2` and checking their sha256 before
encoding.

| | |
|---|---|
| Code | commit `0e09bb8`, cloned from GitHub by the kernel |
| Hardware | 2 x Tesla T4, one process per GPU, float16 weights |
| Wall time of the script | 7,209 s |
| Throughput | 454 documents/s for the two GPUs, 237 per GPU (13,818 GPU seconds) |
| Output | 33 shards, 3,269,967 vectors, 9.5 GB |

The output passed the same verification as the first encoding, with the fine-tuned model and
its sha256 in place of the Hub revision. Vector norms are in [0.9999998, 1.0000001].

CPU against GPU, same 200 positions (seed 20261130), the fine-tuned weights in float32 on the
local CPU against the float16 vectors of Kaggle: minimum cosine 0.9999983, median 0.9999989,
maximum 0.9999992, none below 0.999. The check passes.

The collection was built next to `arxiv`, with a datetime index on `first_submitted_at` added
for the date filter of the API.

| Step | Time |
|---|---:|
| Output verification | 29 s |
| `avg_len` over the corpus (8 processes) | 460 s |
| BM25 encoding and upload | 1,838 s |
| HNSW build until the collection is green | 4,753 s |

Checks: exact count 3,269,967, 0 missing, 0 unexpected, 0 wrong point ids. Self-retrieval of
the 5,000 dev titles, top 10 (BM25 does not depend on the model; its MRR@10 differs by 1e-4,
which was not traced):

| Mode | Hit@10 `arxiv` | Hit@10 new | MRR@10 `arxiv` | MRR@10 new |
|---|---:|---:|---:|---:|
| dense | 0.9764 | 0.9820 | 0.9417 | 0.9398 |
| bm25 | 0.9824 | 0.9824 | 0.9270 | 0.9269 |
| hybrid | 0.9876 | 0.9900 | 0.9464 | 0.9449 |

Switch (`paper_radar.index.switch`): with every check passed and the encoder service serving
the fine-tuned model (`/health` gives the same model, sha256, text code sha256 and dimension
as the metadata of the collection), the alias `arxiv_search` was moved from `arxiv` to
`arxiv_source2_step189` in one request. `arxiv` was kept (and deleted on 2026-12-03, after
phase 8). The API `/health` then reported the new collection with status `ok`.

The Airflow image was rebuilt (it holds the alias code) and the DAG `paper_radar_daily`,
paused during the rebuild, was resumed on 2026-12-02. Its first run on the new collection
(`scheduled__2026-12-02T08:00:00+00:00`) passed every task in 1 h 44. `index_qdrant`
applied the 10,750 papers updated since the export of the corpus, all encoded again by the
encoder service on CPU (6,121 s); `check_index` found 3,276,823 points, equal to
`papers_latest`, all 10,750 papers present with their version, and the 8 probe papers
encoded again with a cosine of at least 0.9999985 to their build vectors.
