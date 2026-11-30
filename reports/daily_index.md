# Daily indexing

The DAG `paper_radar_daily` now ends with `index_qdrant` and `check_index` (see the README
for what they do). Measured on 2026-11-30 on the machine of the latency report (Intel Core
i7-1365U, 12 logical CPUs, 31 GiB of RAM).

## Encoder service

| | |
|---|---|
| Image | `paper-radar-encoder:0.1.0`, python 3.11.14-slim, torch 2.15.0 CPU, transformers 5.24.1, FastAPI 0.163.1, 2.5 GB with the weights |
| Model | `BAAI/bge-base-en-v1.5` at `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`, float32, 10 torch threads |
| Text code sha256 | `7bd6176d...`, the same as the Kaggle encoding run |

Agreement with the Kaggle vectors: the 200 corpus documents of the phase 4 check (seed
20261130) encoded through `POST /embed` give a cosine with the Kaggle float16 vectors of at
least 0.9999995 (median 0.9999997), none below 0.999.

Throughput on those 200 documents (226.8 tokens on average after truncation at 512):

| Batching | Documents/s |
|---|---:|
| Direct, 65,536 tokens or 512 texts per batch (the GPU setting) | 1.36 |
| Direct, 8,192 tokens or 64 texts | 1.72 |
| Direct, 4,096 tokens or 32 texts | 1.67 |
| Service, 8,192 tokens or 64 texts, 64 texts per request, 3 runs | 2.00 to 2.06 |

The service uses 8,192 tokens or 64 texts per batch. A first service measurement gave 1.50
documents/s right after the images were rebuilt; three later runs gave 2.00, 2.06 and 2.00.

Threads are not the cause of the gap with the 3 documents/s first estimated: inside the
container, `os.cpu_count()` and the CPU affinity both give 12, there is no CPU quota
(`cpu.max` is `max`), and torch uses 10 threads, as on the host (the i7-1365U has 10 cores,
12 hardware threads). The 3 documents/s came from 400 old `math` papers of 139 tokens on
average, which the service encodes at 2.66 documents/s; the seeded sample averages 226.8
tokens. Throughput therefore depends on text length and on the load of the machine.

At 2 documents/s, a normal announcement day (about 2,300 papers, from the catch-up of
2026-11-28) takes about 19 minutes, and 6,000 papers about 50 minutes. `index_qdrant` has a
3-hour timeout; `synced_until` moves after each load, so a longer backlog continues where
the previous attempt stopped.

## Airflow image

fastembed 0.9.1 and qdrant-client are installed under the Airflow 3.3.2 constraints, which
pin qdrant-client to 1.19.0 (1.20.0 does not resolve). The 1.19 client is within one minor
version of the Qdrant 1.20.2 server and has every call the task uses. The packages that
shape BM25 sparse vectors match the local environment that built the collection: fastembed
0.9.1 and py-rust-stemmers 0.1.8 (mmh3 is 5.3.0 against 5.3.1, the same hash). The
`Qdrant/bm25` files are part of the image.

## First run

The collection `arxiv` got its state with `python -m paper_radar.index.state`:
`built_until` and `synced_until` at the export time (2026-11-28T18:54:02Z), `avg_len`
107.06228717.

The first check failed on the probe: sparse vectors recomputed in the Airflow container had
the same indices as the stored ones but values off by up to 1.5e-6 (relative). The build
report kept `avg_len` rounded to 107.062, while the build had encoded with the exact value.
Fixes: `build.py` keeps the exact value (a build resumed with `--start-shard` read the
rounded one), the state command measures it again on the export, and the state of `arxiv`
was corrected. The 4 papers synced with the rounded value were encoded again.

| Step | Result |
|---|---|
| `index_qdrant` | 4 papers from 1 load (the OAI day 2026-11-29), 4 encoded, 10.5 s |
| `check_index` | 3,269,967 points, equal to `papers_latest`; 4 of 4 present with their version |
| Probe | 8 papers with build vectors: cosine at least 0.9999996, 8 of 8 sparse vectors equal |
| Self-retrieval | 4 of 4 synced papers in the dense top 10 for their own title |
| Second run | 0 papers, nothing written |

Both tasks also ran through `airflow tasks test` on the run of 2026-11-29 (second run
above), and `check_index` took 50 s, mostly the seeded probe query over `papers_latest`.
