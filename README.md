# paper-radar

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
   collection `arxiv` (kept in its Qdrant metadata) is applied. A new or changed text gets a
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
`BAAI/bge-base-en-v1.5` at its pinned revision, inside the image. `POST /embed` takes
`{"texts": [...], "kind": "document" | "query"}` (at most 256 texts) and returns unit
vectors in input order. Documents are encoded as given and must be built with
`paper_radar.text.normalize.document_text`; queries are normalized and get the bge
instruction. `GET /health` returns the model, its revision and the sha256 of the text code.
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
`kaggle/encode_corpus` encodes it with `BAAI/bge-base-en-v1.5` on two T4 GPUs and writes
float32 L2-normalized vectors, the arXiv ids in the same order and a manifest per shard.
The Qdrant collection `arxiv` holds one point per paper:

- `dense`: 768 float32 dimensions, cosine, HNSW `m=16`, `ef_construct=100`;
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
cd /tmp && kaggle kernels output <user>/paper-radar-encode-corpus -p <repo>/data --page-size 200
# BM25 option on the dev set, build, checks, CPU against GPU vectors, latency
uv run --env-file .env python -m paper_radar.eval.bm25_choice
uv run --env-file .env python -m paper_radar.index.build
uv run --env-file .env python -m paper_radar.index.checks
uv run python -m paper_radar.embed.consistency
uv run --env-file .env python -m paper_radar.index.latency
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
