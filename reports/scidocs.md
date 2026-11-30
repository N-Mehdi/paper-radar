# SCIDOCS

SCIDOCS from BEIR: `BeIR/scidocs` at commit `acebceec772628c6679d76d6cff30ad517d17f4e` (corpus
and queries) and `BeIR/scidocs-qrels` at commit `735ea1048e37b1ebce14c6dc3d33a5edaf66d3dc`
(`test.tsv`), CC BY-SA 4.0. The files are checked against the sha256 pinned in
`paper_radar.eval.scidocs` and are never copied into the repository.

| | |
|---|---|
| Documents | 25,657 (title and abstract; 344 without abstract) |
| Queries | 1,000 paper titles |
| Relevant pairs (score 1) | 4,928, about 5 per query, 4,020 distinct documents |
| Judged non-relevant pairs (score 0) | 25,000 |

No query id is a document id, so no query can retrieve itself.

## Overlap with the arXiv corpus

Raw numbers: [scidocs_leaks.json](scidocs_leaks.json). Each of the 26,657 SCIDOCS titles is
compared with the 3,269,967 titles of the arXiv corpus export, through a title key:
`normalize_text`, accents removed, case folded, every run of punctuation replaced by a space.

- **Exact**: same title key.
- **Fuzzy**: `difflib.SequenceMatcher` ratio of the keys at least 0.95, among the 20 best
  BM25 candidates of the collection `arxiv` for that title. Counted only when there is no
  exact match.

| SCIDOCS papers | Count | Exact | Fuzzy only | Any |
|---|---:|---:|---:|---:|
| Queries | 1,000 | 152 | 2 | 154 (15.4%) |
| Relevant documents | 4,020 | 458 | 7 | 465 (11.6%) |
| Other documents | 21,637 | 2,183 | 59 | 2,242 (10.4%) |
| Total | 26,657 | 2,793 | 68 | 2,861 (10.7%) |

These papers map to 2,805 arXiv ids by exact match and 69 more by fuzzy match, 2,874 in
all, written to `splits/scidocs_leak/arxiv_ids_exact.txt` and `arxiv_ids_fuzzy.txt` (arXiv
ids only). Phase 7 removes all of them from the training pairs.

Checks on the method:

- **Blocking recall**: for 97.6% of the exact matches, the matching arXiv paper is among the
  20 BM25 candidates. A near-duplicate outside the candidates is not found by the fuzzy
  search; the 2.4% of exact matches outside them give an idea of that rate.
- **Manual review of the 69 fuzzy ids**: 62 are the same paper under a variant title
  (plural, article, hyphenation, typo, acronym added or removed); 3 are different papers
  whose title contains the other one (a variant method of a known one, a derived dataset);
  4 are unsure, all short generic titles (three of them surveys). False matches only drop a
  few papers from training.
- **Short titles**: 90 exact matches have at most 3 words, so some may be different papers
  with the same generic title. They are kept in the list for the same reason.
- **Ratio distribution of the 68 fuzzy-only matches**: 9 in [0.95, 0.96), 12 in
  [0.96, 0.97), 7 in [0.97, 0.98), 16 in [0.98, 0.99), 24 in [0.99, 1.00).

The arXiv dev set, used for the choices of phases 3 and 4 and as validation in phase 7,
contains 9 of these papers among its 5,000 queries and 106 among its 100,000 documents.

## Encoding

The Kaggle script `kaggle/encode_scidocs` (one T4, float16) downloads the pinned files,
encodes the documents (normalized title and abstract, 512 tokens) and the queries
(normalized title with the bge instruction, 64 tokens), and writes float32 unit vectors,
ids and manifests. SCIDOCS texts are not written to the output.

Run of 2026-11-30: commit `d22e0f7`, Tesla T4, 25,657 documents in 83.7 s and 1,000 queries
in 0.5 s, 123 s for the script, a Kaggle session of about 5 minutes. Before use, the output
was checked against the local code and the pinned files: model and revision, sha256 of the
text code, sources, file checksums, ids in the SCIDOCS file order, shapes, dtype and norms
(within [0.9999999, 1.0000001]). No problem was found.

## Retrieval

Raw numbers: [scidocs_eval.json](scidocs_eval.json). The Qdrant collection `scidocs` has the
same settings as `arxiv`: dense vectors with HNSW `m=16`, `ef_construct=100`, and BM25 sparse
vectors with the `idf` modifier, here with `avg_len` 116.30 and IDF measured on SCIDOCS.
Each query retrieves its top 100:

- dense: HNSW, as in production; dense exact: a full scan, as a reference;
- bm25: fastembed sparse query on the normalized title, without the instruction;
- hybrid: RRF with `k = 60` over the top 100 of dense (HNSW) and of BM25.

nDCG@10 and Recall@100 follow trec_eval (linear gain, log2 discount, score 0 not relevant).
Every metric is given on the 1,000 queries and on the 846 leak-free queries, whose title
matches none of the 2,874 arXiv ids of `splits/scidocs_leak/` (same title key, or ratio at
least 0.95). The split is rebuilt from those ids and the corpus export only; on the 1,000
queries it gives the same 154 leaked queries as the BM25 candidate search. The sha256 of the
sorted leak-free ids is in the JSON report, so phase 7 can check that it uses the same split.

| Mode | nDCG@10, all | nDCG@10, leak-free | Recall@100, all | Recall@100, leak-free |
|---|---:|---:|---:|---:|
| dense (HNSW) | 0.2173 | 0.2264 | 0.4953 | 0.5101 |
| dense (exact) | 0.2174 | 0.2265 | 0.4951 | 0.5099 |
| bm25 | 0.1572 | 0.1656 | 0.3621 | 0.3738 |
| hybrid | 0.1971 | 0.2064 | 0.4690 | 0.4840 |

The published MTEB score of `BAAI/bge-base-en-v1.5` on SCIDOCS (model card) is 0.21731 for
nDCG@10 and 0.49563 for Recall@100. The dense run gives 0.21733 and 0.49528, so the text
normalization, the query instruction and the float16 encoding reproduce it.

Paired differences, 2,000 bootstrap resamples of the queries, 95% interval:

| Difference | Subset | nDCG@10 | Recall@100 |
|---|---|---:|---:|
| bm25 - dense | all | -0.0601 [-0.0706, -0.0500] | -0.1332 [-0.1467, -0.1193] |
| bm25 - dense | leak-free | -0.0608 [-0.0720, -0.0497] | -0.1363 [-0.1506, -0.1207] |
| hybrid - dense | all | -0.0202 [-0.0280, -0.0130] | -0.0263 [-0.0342, -0.0182] |
| hybrid - dense | leak-free | -0.0201 [-0.0283, -0.0115] | -0.0261 [-0.0350, -0.0175] |
| hybrid - bm25 | all | +0.0399 [+0.0338, +0.0460] | +0.1069 [+0.0962, +0.1178] |
| hybrid - bm25 | leak-free | +0.0407 [+0.0343, +0.0476] | +0.1102 [+0.0980, +0.1222] |
| exact - HNSW | all | +0.0001 [-0.0000, +0.0003] | -0.0002 [-0.0012, +0.0008] |
| exact - HNSW | leak-free | +0.0001 [-0.0000, +0.0004] | -0.0002 [-0.0014, +0.0010] |

Findings:

- Dense is the best mode on SCIDOCS. BM25 is far behind, and hybrid RRF is 0.020 nDCG@10
  below dense, with an interval that excludes 0 on both subsets: equal-weight fusion with a
  much weaker list costs quality here. This is a measure, not a tuning target: fusion
  settings are not chosen on SCIDOCS.
- Fusion is compared in phase 8 on the arXiv dev set, in the same grid as `hnsw_ef` and
  vector quantization: dense alone, RRF with equal weights, and RRF with a BM25 weight of
  0.25 and of 0.5. That set favors BM25, since a title shares many words with its own
  abstract, so a fusion gain there is a weaker signal than it looks. Dense stays the
  default mode unless fusion shows a clear gain; the API exposes a `mode` parameter.
- HNSW loses nothing measurable against the exact scan on 25,657 points.
- The 846 leak-free queries score about 0.009 nDCG@10 higher than the full set for every
  mode, so the 154 leaked queries are slightly harder, not easier. The gap exists before any
  fine-tuning, so phase 7 compares the base and fine-tuned models within each subset, not
  across subsets.

The runs (top 100 ids per query and mode) are written to `data/scidocs/runs/`, which is not
versioned, for the paired comparisons of phase 7.
