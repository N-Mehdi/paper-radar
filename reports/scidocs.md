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
