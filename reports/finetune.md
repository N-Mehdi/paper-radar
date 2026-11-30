# Fine-tuning (phase 7)

Phase 7 compares two sources of training pairs at equal volume (100,000 each, on the same
papers): the title as query, and a short query written by an open instruction LLM from the
abstract. More synthetic pairs are generated only if source 2 wins. The choice is made on
validation sets A and A2, with C reported. SCIDOCS and LitSearch are measured only at the
end, on the retained model. This part (7a) covers the splits, the validation sets and the
base model on them; the choice rules below were written before any pilot was trained. Raw
numbers: [litsearch_leaks.json](litsearch_leaks.json),
[validation_base.json](validation_base.json).

## Rules set before any pilot result

- **A favors BM25.** On A, BM25 reaches an nDCG@10 of 0.514 against 0.467 for the dense base
  model (section "Base model on A and C"): the removed sentence shares words with the rest
  of its abstract, so A rewards lexical matching. A gain on A alone could come from a model
  that matches words better rather than one that searches better.
- **A2, synthetic queries on held-out papers.** 2,500 papers of the validation pool (never
  in training), half with a question and half with keyword queries, written by the generator
  that is not used for the training queries, so that A2 does not reward the style of the
  training generator. Only the shape checks apply, not the top-20 filter, so A2 does not
  keep only the queries the base model already answers; dropped queries are counted. The
  relevant document is the paper itself among the 200,000 pool papers. A2 is generated
  together with the full generation.
- **Choice between the two sources.** With d the paired difference source 2 minus
  source 1 (fine-tuned models, nDCG@10, 95% bootstrap interval over queries): source 2
  (synthetic queries) wins if d is positive on A2 and its interval on A is not entirely
  below 0. Otherwise source 1 (titles) wins. C is reported, not used for the choice.
  SCIDOCS and LitSearch are measured only at the end, on the retained model.
  A positive mean difference on A2 is enough, even when it is not significant: when the two
  sources are statistically tied, source 2 is preferred because its queries are closer to
  real use, and the guard on A protects against a real loss.

## Splits

Everything is drawn from the export of phase 4 (sha256 `384b1c83...`, 3,269,967 papers).

| Set | Papers | Versioned as |
|---|---:|---|
| arXiv dev set (phases 3 and 4) | 100,000 | `splits/arxiv_dev/` |
| SCIDOCS leak list | 2,874 | `splits/scidocs_leak/` |
| LitSearch leak list | 15,163 | `splits/litsearch_leak/` |
| Validation A and C, with their shared pool | 246,230 | `splits/validation/` |
| Reserved in all (the two leak lists share 248 papers, the dev set holds 578 of them) | 363,441 | |
| Training: the rest of the export | 2,906,526 | computed by `paper_radar.finetune.splits` |

The validation sets were drawn among the 3,152,756 papers outside the dev set and the leak
lists, so they share no paper with either; a unit test checks that training leaves out every
reserved paper.

## LitSearch leak list

LitSearch (`princeton-nlp/LitSearch`, commit `9573fb284a1026c998df47024b888a163f0f0e25`) has
597 questions and a corpus of 64,183 papers. Its Hub card states no license for the data
(the code on GitHub is MIT), so it is used for evaluation only and kept in `data/litsearch/`;
only the matched arXiv ids are versioned. The method is the one of SCIDOCS: same title key,
or difflib ratio of at least 0.95 among the 20 best BM25 candidates of the collection
`arxiv`.

| LitSearch papers | Count | Exact | Fuzzy only | Any |
|---|---:|---:|---:|---:|
| Gold papers of a question | 574 | 445 | 5 | 450 (78.4%) |
| Other papers of the corpus | 63,609 | 14,200 | 594 | 14,794 (23.3%) |

They map to 14,565 arXiv ids by exact match and 598 more by fuzzy match. For 99.2% of the
exact matches the arXiv paper is among the 20 BM25 candidates. 215 exact matches have a
title of 3 words or fewer. The list shares 248 ids with the SCIDOCS one, and the arXiv dev
set holds 21 of its papers among its queries and 480 among its documents.

## Validation sets

Seed 20261202. One shuffled order of the eligible papers: A takes the first suitable papers,
then C, then the pool of 200,000 distractors shared by both.

- **A, sentence to paper.** The query is one sentence of the abstract with 8 words or more,
  drawn per paper with a seed; the only relevant document is the same paper without that
  sentence (normalized title, then the other sentences). 5,000 queries, 205,000 candidates.
  127 papers were skipped for having one sentence or no long enough sentence.
- **C, related papers by author.** The query is the title of a paper P; the relevant
  documents are the other papers sharing an author key with P (last name and first initial),
  with the same primary category and a first submission within 3 years, 1 to 20 of them.
  24,071 author keys held by more than 100 eligible papers are ambiguous and ignored.
  5,000 queries, 36,468 relevant pairs (7.29 per query), 241,229 candidates per query (the
  query paper is left out).

Only ids are versioned: `a_queries.tsv` (arXiv id and sentence index), `c_qrels.tsv` (query
and relevant ids) and `pool_ids.txt`, with a manifest of seeds, rules and file hashes. Texts
come from the export and `paper_radar.finetune.validation`.

## Base model on A and C

`BAAI/bge-base-en-v1.5`, exact cosine search. Pool and C documents use the Kaggle vectors of
phase 4; the A documents and all queries were encoded on CPU (queries with the bge
instruction, 64 tokens), in 29 minutes. BM25 is the sparse option of the collection, in
throwaway Qdrant collections. Intervals are 95% bootstrap intervals of the mean over
queries.

| Set | Mode | nDCG@10 | Recall@100 |
|---|---|---:|---:|
| A | dense | 0.4668 [0.4549, 0.4793] | 0.7332 [0.7206, 0.7454] |
| A | bm25 | 0.5142 [0.5019, 0.5272] | 0.7704 [0.7592, 0.7820] |
| C | dense | 0.2093 [0.2018, 0.2169] | 0.3306 [0.3210, 0.3396] |
| C | bm25 | 0.2018 [0.1945, 0.2091] | 0.2972 [0.2883, 0.3062] |

- A is well under the 0.7 target (the arXiv dev set gives 0.915), with room for a fine-tuning
  gain to show: the half-width of the interval is 0.012 for one model, and a paired
  comparison of two models on the same queries is tighter.
- BM25 beats dense on A: the removed sentence shares words with the rest of its abstract.
- C is close to the SCIDOCS level of the base (0.2173), as expected from a related-paper task,
  with noisier labels (homonyms, authors changing topic).

## Query generation: measurement kernel

`kaggle/gen_benchmark` runs both candidate generators on 2,000 training papers (seed
20261203, 1,016 questions and 984 keyword queries by the hash of the arXiv id) and reports,
for each: throughput on the two T4 with transformers in float16, non-finite logits, shape
rejections and top-20 retention by format, and the timing of vLLM 0.32.0 if the driver
supports CUDA 12.9.

| Generator | License | Parameters | Revision |
|---|---|---:|---|
| `ibm-granite/granite-4.1-3b` | Apache 2.0 | 3.40 B | `c0650403e44e78ec0262dab1c90914c65b196c4e` |
| `HuggingFaceTB/SmolLM3-3B` (reasoning off) | Apache 2.0 | 3.08 B | `a07cc9a04f16550a088caea529712d1d335b0ac1` |

Prompts, formats and shape checks are in `paper_radar.finetune.query_gen`: greedy decoding,
abstract cut at 384 tokens, at most 48 new tokens for a question and 24 for keywords. The
SmolLM3 chat template writes the current date into the system prompt; `query_gen` replaces
that call with a fixed date (29 November 2026, the export day) for the benchmark and the
full generation, so that prompts and greedy outputs are reproducible. Results come after
this part is pushed.

### First measurement and the changes it led to

Kernel run of 2026-11-30 (commit `4719ec6`, 2 T4, transformers 5.20.2 in float16, 18.6
minutes), 2,000 training papers:

| | Granite 4.1 3B | SmolLM3 3B |
|---|---:|---:|
| Papers per second (both GPUs) | 6.38 | 6.89 |
| Non-finite logits | 0 | 0 |
| Questions kept (shape and top 20) | 66.9% | 58.8% |
| Keyword queries kept | 16.0% | 7.9% |

- Both models wrote keyword lists of 9 to 15 words instead of one query of 2 to 8 words. The
  keyword prompt now asks for "one search query of 2 to 8 words in total ... not a list, no
  commas" with three invented examples of the form from unrelated fields; generated queries
  that reuse an example are counted.
- 29% to 37% of the questions shared a run of 6 words with the abstract, mostly technical
  noun phrases. The copy threshold is now 8 words (895 and 832 questions of 1,016 pass the
  shape checks at 8, against 709 and 633 at 6).
- vLLM was not measured: the virtual environment could not be created. The driver reports
  CUDA 13.0, so the second measurement tries vLLM 0.33.0 (built for CUDA 13) once, in an
  environment created by uv. If it fails, the generation runs with transformers and resumes
  over two sessions if needed.
- The prompt is dominated by its input (311 prompt tokens and about 22 generated tokens per
  paper on average), so the throughput depends little on the format.

### Second measurement

Kernel run of 2026-11-30 (commit `ae904d4`, same 2,000 papers, 35 minutes):

| | Granite 4.1 3B | SmolLM3 3B |
|---|---:|---:|
| Papers per second, transformers float16 | 6.24 | 6.89 |
| Papers per second, vLLM 0.33.0 float16 | 11.64 | 13.42 |
| vLLM query equal to the transformers one (greedy) | 98.0% | 97.8% |
| Non-finite logits | 0 | 0 |
| Questions kept (shape and top 20) | 84.8% | 77.2% |
| Keyword queries kept | 77.5% | 80.3% |
| All queries kept | 81.3% | 78.7% |
| Queries that reuse an invented example | 0 of 2,000 | 0 of 2,000 |

vLLM 0.33.0 installed at the first attempt in a uv environment (driver CUDA 13.0). Most
keyword queries now have 5 to 7 words; 144 (Granite) and 75 (SmolLM3) still exceed 8 words.
At the 8-word threshold, 102 Granite questions and 172 SmolLM3 questions are rejected as
copies.

Choice: **Granite for the training queries** (higher retention, fewer copies, similar
throughput, no non-finite value), **SmolLM3 for A2**, **vLLM 0.33.0** as engine. For 100,000
kept pairs, about 129,000 papers are needed (5% margin), about 3.1 hours of generation on the
two T4 plus loading and the top-20 filter.

## Full generation

`kaggle/gen_pairs` with `paper_radar.finetune.generation`: training papers in one order
(seed 20261204), chunks of 5,000 written atomically (a stopped run resumes from the first
missing chunk, with its previous output attached), Granite until 100,000 pairs pass the shape
checks and the top-20 filter, then the 2,500 A2 queries of SmolLM3 (seed 20261205, 1,250 per
format, shape checks only). Prompts are passed to vLLM as token ids, so the special tokens
are those of the chat template.

Frozen outputs, with their sha256 in this report once the run is done:

- `generated.jsonl`: every generated training query, with arxiv_id, format, query, kept or
  not, and the reasons;
- `pairs_source2.jsonl`: the first 100,000 kept pairs in chunk order;
- `pairs_source1.jsonl`: the same 100,000 papers with their title as query;
- `a2.jsonl`: the A2 queries with the same fields as `generated.jsonl`.

The vLLM outputs can differ slightly between runs, so these files, not a new run, define the
pilot data.
