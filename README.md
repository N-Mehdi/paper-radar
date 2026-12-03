# paper-radar

Semantic search over arXiv papers (title and abstract), updated every day: dense search with
a fine-tuned `bge-base-en-v1.5`, BM25, and their fusion, served by a FastAPI service over
Qdrant.

## Data sources

- Initial load: arXiv metadata snapshot published on Kaggle (`Cornell-University/arxiv`, CC0).
- Daily updates: arXiv OAI-PMH (`https://oaipmh.arxiv.org/oai`, format `arXivRaw`).
  The client sends at most one request every 5 seconds over a single connection, with a
  descriptive User-Agent, and stops on HTTP 403. Only metadata (CC0) is stored, never PDFs.

Thank you to arXiv for use of its open access interoperability.

## Daily pipeline

The Airflow DAG `paper_radar_daily` runs at 08:00 UTC and handles the previous UTC day:

1. `harvest`: all records with that OAI datestamp, written to
   `s3://<bucket>/arxiv/daily/date=YYYY-MM-DD/records.parquet`. The snapshot prefix
   `arxiv/snapshot/` is never written by the DAG.
2. `quality_checks`: schema, empty fields, duplicates, datestamps, and volume on
   announcement days (holiday list in `src/paper_radar/quality/arxiv_calendar.py`, to
   update each year).
3. `load_postgres`: idempotent merge on `(arxiv_id, version)`. A record with OAI status
   `deleted` sets `papers.deleted_at` (its datestamp) on every version of that paper, and the
   view `papers_latest` leaves it out. Rows are kept. A later record with a newer
   `update_date` lists the paper again.
4. `index_qdrant`: every paper with a `papers` row updated after the `synced_until` of the
   collection behind the alias `arxiv_search` (kept in its Qdrant metadata) is applied. A new or changed text gets a
   dense vector from the encoder service and a BM25 sparse vector from fastembed; an
   unchanged text (same `text_sha256` in the payload) gets its payload only; a paper no longer
   in `papers_latest` is removed. `synced_until` moves only when every write succeeded.
   Before writing, the task checks that the model, its revision, the text code and the BM25
   settings of the collection match the encoder `/health` and the local code.
5. `check_index`: point count equal to `papers_latest`, every paper of the sync present with
   its version (or absent if deleted), unit vectors, and a probe of 8 papers that still hold
   their build vectors: encoded again, they must match (cosine at least 0.999, same sparse
   vector).

Catchup is on: days missed while the machine was off run one after the other on restart.
Since `index_qdrant` starts from `synced_until`, a failed day is applied by the next run.

### Encoder service

The compose service `encoder` (`paper_radar.encoder_service`, FastAPI, CPU, float32) holds
its model inside the image, chosen at build time (see [Model weights](#model-weights)).
`POST /embed` takes
`{"texts": [...], "kind": "document" | "query"}` (at most 256 texts) and returns unit
vectors in input order. Documents are encoded as given and must be built with
`paper_radar.text.normalize.document_text`; queries are normalized and get the bge
instruction. `GET /health` returns the source, the model, its revision and the sha256 of the
text code.
`docker/encoder/requirements.txt` is exported from `uv.lock` (groups `encode` and
`encoder`); CI checks that it matches. Throughput and the first run are in
[reports/daily_index.md](reports/daily_index.md). Local commands that call the service need
`ENCODER_URL=http://localhost:8001` in `.env`.

A collection built before the daily sync existed gets its state once with:

```bash
uv run --env-file .env python -m paper_radar.index.state
```

## Text and tokenization

Documents are `title + " " + abstract`, normalized by `paper_radar.text.normalize`: LaTeX
markup is removed and its content kept (`$\mathcal{O}(n)$` becomes `O(n)`, `\alpha` becomes
`alpha`, TeX accents become Unicode). Queries must go through the same function. The analysis
behind the sequence length and the normalization is in
[reports/tokenization.md](reports/tokenization.md). To reproduce it:

```bash
uv sync --group analysis
uv run --env-file .env python -m paper_radar.analysis.tokenization
uv run python -m paper_radar.analysis.tokenization_report
```

## Indexing

The corpus is `papers_latest`, exported to Parquet (one row group of 100,000 papers per
shard) and uploaded as the private Kaggle dataset `paper-radar-corpus`. The kernel
`kaggle/encode_corpus` encodes it on two T4 GPUs with the model source set by its constant
`MODEL_SOURCE` and writes float32 L2-normalized vectors, the arXiv ids in the same order and
a manifest per shard.
Searches and the daily sync use the alias `arxiv_search`. A rebuild goes into a new
collection, and `paper_radar.index.switch` moves the alias to it once its checks pass; the
previous collection is kept. The alias points to `arxiv_source2_step189`, which holds the
vectors of the fine-tuned model (section [Model weights](#model-weights)); the collection
`arxiv` of phase 4, with those of the base model, was deleted once the switch was checked.
Each collection holds one point per paper:

- `dense`: 768 float32 dimensions on disk, cosine, HNSW `m=16`, `ef_construct=100`, with an
  int8 copy in RAM (scalar quantization, quantile 0.99) searched first and rescored in
  float32 (phase 8; `paper_radar.serving.apply_storage` applies it to an existing
  collection);
- `bm25`: sparse vectors from fastembed `Qdrant/bm25` (`k=1.2`, `b=0.75`, English Snowball
  stemmer, `avg_len` measured on the corpus), with the Qdrant `idf` modifier;
- payload: `arxiv_id`, `version`, `title`, `primary_category`, `categories`,
  `first_submitted_at`, `update_date`, with keyword and datetime indexes.

Hybrid search fuses the top 100 of each list with RRF, `k=60`. The BM25 option (fastembed
sparse vectors or the Qdrant full-text index with BM25 scoring) was chosen on nDCG@10 on the
arXiv dev set. Results are in [reports/indexing.md](reports/indexing.md).

```bash
uv sync --all-groups
# Export and encoding (phase 4a)
uv run --env-file .env python -m paper_radar.embed.export
cd /tmp && kaggle kernels output <user>/paper-radar-encode-corpus -p <repo>/data/encode_index --page-size 200
# CPU against GPU vectors, build into a new collection, checks, alias, latency
uv run python -m paper_radar.embed.consistency
uv run --env-file .env python -m paper_radar.index.build --collection <name>
uv run --env-file .env python -m paper_radar.index.checks --collection <name>
uv run --env-file .env python -m paper_radar.index.switch --collection <name>
uv run --env-file .env python -m paper_radar.index.latency --collection <name>
```

`kernels output` lists 20 files per page by default, so `--page-size 200` is needed to get
every shard. The dependency group `encode` installs torch from the PyTorch CPU index and
is only used for the local consistency check; CI installs every group except this one.

## SCIDOCS

Evaluation uses SCIDOCS from BEIR (`BeIR/scidocs` and `BeIR/scidocs-qrels`, CC BY-SA 4.0),
pinned to Hub commits and checked by sha256 in `paper_radar.eval.scidocs`. It is downloaded
to `data/scidocs/` and never committed. Choices are made on the arXiv dev set, never on
SCIDOCS.

SCIDOCS papers that are also in the arXiv corpus are listed by arXiv id in
`splits/scidocs_leak/` (exact title match, and fuzzy match at ratio 0.95 or more among 20
BM25 candidates), to keep them out of fine-tuning. Details in
[reports/scidocs.md](reports/scidocs.md).

The Kaggle script `kaggle/encode_scidocs` encodes the documents and queries on one T4.
`paper_radar.eval.scidocs_eval` checks its output, builds the Qdrant collection `scidocs` and
reports nDCG@10 and Recall@100 for dense, BM25 and hybrid search, on all 1,000 queries and on
the 846 whose title matches no arXiv paper. Results are in
[reports/scidocs.md](reports/scidocs.md).

```bash
uv run --env-file .env python -m paper_radar.eval.scidocs_leaks
cd /tmp && kaggle kernels output <user>/paper-radar-encode-scidocs -p <repo>/data/kaggle_scidocs
uv run --env-file .env python -m paper_radar.eval.scidocs_eval
```

## Fine-tuning data

Phase 7 draws every set from the frozen export of phase 4. The arXiv dev set, the SCIDOCS and
LitSearch leak lists (`splits/scidocs_leak/`, `splits/litsearch_leak/`, arXiv ids only) and
the validation sets (`splits/validation/`, ids only) are reserved; training is the rest of
the export (`paper_radar.finetune.splits.training_ids`). LitSearch
(`princeton-nlp/LitSearch`) is used for evaluation only and downloaded to `data/litsearch/`.
Details and base model scores are in [reports/finetune.md](reports/finetune.md).

```bash
uv run --env-file .env python -m paper_radar.eval.litsearch_leaks
uv run --env-file .env python -m paper_radar.finetune.validation
uv run --env-file .env python -m paper_radar.finetune.measure_base
```

The Kaggle script `kaggle/gen_benchmark` measures the two candidate query generators
(throughput, non-finite logits, retention by format) on 2,000 training papers, and
`kaggle/gen_pairs` writes the pilot pairs (100,000 synthetic queries kept with Granite, the
same papers with their title) and the queries of validation A2 with SmolLM3.

## Model weights

The fine-tuned model of this project (`paper-radar-bge-base-source2-step189`, the retained
checkpoint of the source 2 pilot, [reports/finetune.md](reports/finetune.md)) is not
published. Its weights are the `best/` directory of the output of the Kaggle kernel
`paper-radar-train-pilot-source2`; `paper_radar.embedding_model` identifies the model by its
name and the sha256 of `model.safetensors`, which every loader checks. A collection records
the model of its vectors, and the daily sync writes only when the encoder serves the same.

Two sources, chosen with `ENCODER_MODEL_SOURCE` for the encoder image and `MODEL_SOURCE` in
`kaggle/encode_corpus`:

- `base`: `BAAI/bge-base-en-v1.5` from the Hub at its pinned commit. The default, and what
  the CI builds.
- `finetuned`: the local weights. The image takes them as an extra build context and
  checks their sha256.

Run the stack with the base model: keep the default, encode the corpus with
`MODEL_SOURCE = "base"` (version 1 of `paper-radar-encode-corpus`), then build a collection
and move the alias to it (section Indexing).

```bash
docker compose up -d --build
```

Train the model again: run the kernels in order, each on the pushed code, with the inputs
listed in its `kernel-metadata.json`: `kaggle/gen_pairs` (queries with Granite), the dataset
`kaggle/pairs_v2_dataset` (version 2 of the pairs, built by
`paper_radar.finetune.pairs_v2`), then `kaggle/train_pilot_source2`. The kept model is
`train_pilot/source2/best` of its output; training in fp16 on other hardware may not give
the same sha256, so update `INDEX_MODEL_SHA256` after checking the run. Then serve it:

```bash
cd /tmp && kaggle kernels output <user>/paper-radar-train-pilot-source2 -p <repo>/data/train_pilot_source2 --page-size 200
# in .env
ENCODER_MODEL_SOURCE=finetuned
ENCODER_WEIGHTS_DIR=./data/train_pilot_source2/train_pilot/source2/best
docker compose up -d --build encoder
```

## Search API

The compose service `api` (`paper_radar.api`, FastAPI) serves the collection behind the
alias `arxiv_search` on `http://127.0.0.1:8002`. The settings of production, chosen in
phase 8 ([reports/serving.md](reports/serving.md)), are in `paper_radar.serving.production`.

`GET /search` parameters:

| Parameter | Default | Meaning |
|---|---|---|
| `q` | required | free query, 1 to 1,000 characters |
| `mode` | `hybrid` | `dense`, `bm25`, or `hybrid` (RRF `k` 60, weights dense 1 and BM25 0.5, top 100 of each side) |
| `limit` | 10 | 1 to 100 |
| `category` | none | repeatable, at most 20; a paper matches if any of its categories (primary or cross-list) is listed |
| `date_from`, `date_to` | none | first submission date, UTC days, both ends included |

Each result gives `arxiv_id`, `version`, `title`, `primary_category`, `categories`,
`first_submitted_at`, `update_date`, `url` (the arXiv abstract page) and `score`. Dense and
hybrid searches need the encoder to serve the model of the collection and answer 503
otherwise; BM25 works without the encoder.

`GET /health` always answers 200, with `status` `ok` or `degraded`, the collection behind the
alias, the model and revision of the collection and of the encoder, the default mode and the
problems found.

```bash
docker compose up -d --build --wait
curl -s 'http://127.0.0.1:8002/health'
curl -s 'http://127.0.0.1:8002/search?q=sparse+attention+for+long+documents&category=cs.CL&date_from=2023-01-01&limit=5'
```

`docker/api/requirements.txt` is exported from `uv.lock` (groups `api` and `index`); CI checks
that it matches, and the compose job runs the live API tests
(`tests/integration/test_api_live.py`, with `API_URL`).

The phase 8 measures (groups `onnx`, `index` and `encode`) run with:

```bash
uv run python -m paper_radar.embed.onnx_encoder
uv run --env-file .env python -m paper_radar.serving.encoder_eval
for storage in float32 int8 binary; do
  uv run --env-file .env python -m paper_radar.serving.qdrant_grid --build "$storage"
done
uv run --env-file .env python -m paper_radar.serving.qdrant_grid
uv run --env-file .env python -m paper_radar.serving.fusion
uv run --env-file .env python -m paper_radar.serving.apply_storage --collection arxiv_source2_step189
uv run --env-file .env python -m paper_radar.serving.fusion --report reports/serving_fusion_int8.json
```

The grid collections (`serving_*`) were deleted after the measures.

The full stack is `postgres`, `seaweedfs`, `qdrant`, `encoder`, `api` and the Airflow
services. A new machine also needs the initial load, the corpus encoding on Kaggle and a
collection build (sections above) before searches return results.

## Results

Every choice below was made by a rule written before its measure. Details, intervals and
raw numbers are in the linked reports.

| Phase | Subject | Result | Report |
|---|---|---|---|
| 1 | Initial load | Kaggle snapshot of 2026-11-21, 3,261,651 records, loaded by Spark into Parquet on S3 and PostgreSQL | |
| 2 | Daily pipeline | Airflow DAG: OAI-PMH harvest, quality checks, idempotent merge; catchup on restart | |
| 3 | Tokenization | Documents at 512 tokens (256 would cut 35.6% of papers), queries at 64; LaTeX normalization divides the papers cut at 512 by 5 | [tokenization.md](reports/tokenization.md) |
| 4 | Indexing | 3,269,967 papers encoded on 2 T4 in 2 h; BM25 fastembed sparse kept over the Qdrant full-text index (nDCG@10 0.8892 against 0.8886 on the arXiv dev set, equal within noise); dense warm p50 7.0 ms | [indexing.md](reports/indexing.md) |
| 5 | SCIDOCS, base model | nDCG@10 dense 0.2173 (MTEB card 0.2173), BM25 0.1572, hybrid 0.1971; Recall@100 dense 0.4953 | [scidocs.md](reports/scidocs.md) |
| 6 | Daily indexing | CPU encoder service at about 2 documents/s; the sync and its checks run in the DAG | [daily_index.md](reports/daily_index.md) |
| 7 | Fine-tuning | `paper-radar-bge-base-source2-step189` against the base, nDCG@10: A2 0.9587 against 0.9212, A 0.5130 against 0.4654, LitSearch 0.4896 against 0.4529 (+0.0367 [+0.0200, +0.0539]); SCIDOCS 0.2094 against 0.2174 (-0.0080 [-0.0133, -0.0025]) | [finetune.md](reports/finetune.md) |
| 7 | Re-encoding | Corpus encoded again with the fine-tuned model, CPU against GPU cosine at least 0.9999983; alias moved to `arxiv_source2_step189`; the daily run on it passed | [indexing.md](reports/indexing.md) |
| 8 | ONNX int8 encoder | 110 MB against 438 MB, query p50 27.5 ms against 76.9 ms, but A2 nDCG@10 -0.0023 [-0.0041, -0.0005]: the service stays on torch | [serving.md](reports/serving.md) |
| 8 | Qdrant storage | On A2 over 3.27 M vectors (exact nDCG@10 0.8688), every HNSW search loses significantly, so the rule (no non-inferiority margin) admitted none; its fallback, float32 `hnsw_ef` 128 (-0.0185, p50 63 ms), is dominated by int8 `hnsw_ef` 128 (-0.0098, p50 10.5 ms). int8 chosen after the measures and applied in place: 2.52 GB in RAM, dense A2 nDCG@10 0.8643, +0.0053 [+0.0020, +0.0089] over float32 on the production collection | [serving.md](reports/serving.md) |
| 8 | Fusion | RRF with a BM25 weight of 0.5: A2 nDCG@10 0.9069 against 0.8590 for dense only (+0.0478 [+0.0399, +0.0554]) on float32; 0.9128 against 0.8643 on int8 (Qdrant p50 18.9 ms); default mode of the API | [serving.md](reports/serving.md) |
| 9 | API | `/search` (modes, category and date filters) and `/health`, in docker compose, with unit and live tests; p50 through the API 154 ms in `hybrid`, mostly the torch query encoder | this section |

A2 scores differ between phases 7 and 8: phase 7 ranks a pool of 200,000 papers by exact
search, phase 8 searches the whole collection of 3.27 million papers.

## Local maintenance

### SeaweedFS: reclaim space from overwritten files

Overwritten or deleted objects keep their space in the SeaweedFS volume files until the
volumes are compacted. The master compacts automatically when garbage exceeds 30%. To compact
by hand, for example after rerunning the initial load:

```bash
# Inspect volumes (sizes and deleted bytes)
docker compose exec seaweedfs sh -c 'echo "volume.list" | weed shell -master=localhost:9333'

# Compact every volume with more than 1% garbage
docker compose exec seaweedfs sh -c 'echo "volume.vacuum -garbageThreshold=0.01" | weed shell -master=localhost:9333'
```

The command fails if an automatic vacuum is already running. Run it again later.
