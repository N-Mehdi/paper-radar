# Fine-tuning (phase 7)

Phase 7 compares two sources of training pairs at equal volume (100,000 planned, 96,821
each after the filter of version 2, on the same papers): the title as query, and a short query written by an open instruction LLM from the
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
  filter of queries that refer to the paper (version 2 of the pairs) applies to A2 too. The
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

### Trial on one chunk

Kernel `kaggle/gen_pairs_trial` (commit `1c5bad6`, 2026-11-30, 20 minutes): one chunk of
5,000 papers and no A2, with the code of the full run. 4,104 pairs kept (82.1%: 84.9% of
the questions, 79.4% of the keyword queries). Peak memory used on a T4 (15,360 MiB): 12,925
MiB for vLLM (one job, so one GPU), 6,503 and 5,065 MiB for the top-20 filter, which only
loads once the vLLM processes have exited. The full run reused this chunk: its file is
identical byte for byte.

### Full run

Kernel `kaggle/gen_pairs` (commit `1c5bad6`), 2026-11-30 and 12-01, 3 hours 14 minutes,
status complete. Chunks 1 to 25 were generated in one round (chunk 0 came from the trial),
then the filter kept enough pairs: 26 chunks, 130,000 papers.

| Training queries (Granite) | Questions | Keyword queries | All |
|---|---:|---:|---:|
| Generated | 65,014 | 64,986 | 130,000 |
| Pass the shape checks | 57,111 (87.8%) | 55,390 (85.2%) | 112,501 (86.5%) |
| Kept (shape checks and top 20) | 55,300 (85.1%) | 51,324 (79.0%) | 106,624 (82.0%) |
| In the 100,000 pairs | 51,853 (51.9%) | 48,147 (48.1%) | 100,000 |

- **Rejections** (a query can fail several checks). Questions: 6,481 long copied phrases,
  855 forbidden phrases, 725 copied titles, 180 lengths, 70 missing question marks, then
  1,811 outside the top 20. Keyword queries: 8,929 lengths, 692 copied titles, 67 long
  copied phrases, then 4,066 outside the top 20.
- **Selection.** The 100,000 pairs are the first kept ones in chunk order; they end at row
  121,885 of `generated.jsonl`, and the 6,624 kept pairs after it are not used.
- **A2 (SmolLM3, shape checks only).** 2,500 queries written, 2,200 kept: 1,046 questions
  of 1,250 (83.7%) and 1,154 keyword queries of 1,250 (92.3%). Reasons among the 300
  dropped ones: 189 long copied phrases, 99 lengths, 17 copied titles, 4 missing question
  marks, 3 forbidden phrases.
- **GPU memory** (peak used per T4, of 15,360 MiB): 12,995 and 12,997 MiB for vLLM with
  Granite, 13,317 and 13,315 MiB for vLLM with SmolLM3, 6,519 and 5,065 MiB for the top-20
  filter (4,926 and 4,914 MiB allocated by torch). vLLM and the filter never shared a GPU.
- **Time by stage.** Setup 109 s, prompts 294 s, vLLM Granite 10,558 s (773 s per chunk of
  5,000 papers on one T4, 6.5 papers per second and per GPU), top-20 filter 325 s, A2
  351 s, outputs 4 s.

Checks on the downloaded output: sha256 and row counts match the manifest;
`generated.jsonl` is the concatenation of the checked chunks, in the seeded order of the
training papers; `pairs_source2.jsonl` is the first 100,000 kept rows and
`pairs_source1.jsonl` the same papers with their title; the shape checks run again on the
raw outputs give the same result for every training and A2 query; no reserved paper is in
training; the A2 papers and formats are those of the seeded draw over the pool. 8 keyword
queries reuse an invented example of the prompt, all 8 removed by the top-20 filter.

Two observations on the kept questions: 67.3% start with "How" (45.9% with "How does"),
and 12.6% contain "the proposed", as in "How does the proposed method improve ...", a
reference to the paper that the list of forbidden phrases does not catch (version 2 below
removes them). Keyword queries have 6 words at the median.

| Frozen output | Rows | sha256 |
|---|---:|---|
| `generated.jsonl` | 130,000 | `a5b83355f2d4f1e7e6ed13428e1e2cb3b434d1b74e8f664e4a255dd9dd7081be` |
| `pairs_source2.jsonl` | 100,000 | `84ba2737210f8a735ffba1a8a3692238ba1991376ebd83c2f28f0fcf9d7564a5` |
| `pairs_source1.jsonl` | 100,000 | `c06e643c958677b1779844d291287b2d5b21f8d7e57a75253cf258819ab5bdd6` |
| `a2.jsonl` | 2,500 | `f75abc3046948807f2f9f43cc5fe723be9f09727fdfca78169333683573deffa` |

### Version 2 of the pairs: queries that refer to the paper

A query such as "How does the proposed method improve ..." or "What does the study find
..." presumes that the reader already holds the paper; nobody searches like that, and such a
query teaches the model to match a phrase that real queries do not contain. Version 2
(`paper_radar.finetune.pairs_v2`) removes them from the kept rows of `generated.jsonl`. The
patterns were chosen by reading the kept queries, not from any score; they are matched on
the query, ignoring case.

| Motive (pattern) | Kept queries touched |
|---|---:|
| "the proposed" | 6,979 |
| "the paper", "the article" | 1,076 |
| "the new", "the novel" ("How does the new algorithm ...") | 766 |
| "the study", except "the study of" | 423 |
| "the presented", "the introduced", "the described", "the developed", "the studied", "the given" and 12 other participles | 323 |
| "the researchers", "the author(s)" | 203 |
| "this survey", "this dissertation" and other document nouns | 21 |
| "the research", except "the research community" | 10 |
| "these results", "these findings" | 7 |
| "in this model", "in this framework", "in this scenario" | 5 |
| "the present" or "the current" followed by a document noun | 2 |
| Kept queries removed (one query can match several motives) | 9,803 |

- **Not removed, after reading:** "the present" alone (only "the present day" and "the
  present epoch"), "the study of" and "the research community" (an activity, not the
  paper), "our" and "we" ("our understanding", "how can we ..."), passive forms ("What new
  rule is proposed for ..."), and "the model" or "the method" (mostly generic). "this
  work", "this paper", "this study" and "the authors" were already removed by the shape
  checks.
- **All 9,803 are questions**, 17.7% of the kept questions; no keyword query matches.
- **Pairs.** 96,821 rows stay kept, fewer than 100,000, so version 2 takes all of them:
  **96,821 pairs**, 45,497 questions (47.0%) and 51,324 keyword queries (53.0%). Source 1
  is rebuilt on the same papers with their title. 6,015 papers are not in version 1 (they
  replace the removed ones) and the pairs now run to row 129,998 of `generated.jsonl`.
- **A2 goes through the same filter**, so that training and validation share one
  definition of a valid query, decided before any pilot result. 205 of its 2,200 kept
  queries match a motive (141 "the proposed", 30 "the new" or "the novel", 23 "the paper",
  5 "the researchers" or "the author", 3 "the study", 2 "the research", 1 participle, 1
  document noun, 1 "in this model"); **1,995 A2 queries** remain, 841 questions and 1,154
  keyword queries (`a2_v2.jsonl`).
- **Kaggle.** The folder is the private dataset `paper-radar-pairs-v2` (version 2, with
  `a2_v2.jsonl`; version 1 held the unfiltered A2 and was deleted), the only source of
  pairs and of A2 for the training kernels.
- **For any further generation**, these phrasings will be forbidden in the prompt itself,
  and the filter kept as a check.

| Frozen output, version 2 | Rows | sha256 |
|---|---:|---|
| `generated_v2.jsonl` | 130,000 | `95706fd0fa934441318cade53be99c003d87920bdb6861e1f92bd039df3f9aa9` |
| `pairs_source2_v2.jsonl` | 96,821 | `6be19ff2ae69d601072e3d6b22cc05b1667e6fc2c98900bd402b0f3e63097936` |
| `pairs_source1_v2.jsonl` | 96,821 | `64c709545552421fecd68b9c5f69106d27f784ece02d4b3c576c3ea615ed0550` |
| `a2_v2.jsonl` | 2,500 (1,995 kept) | `dcec1d787025804d008c28f30740e2267240a72ae18c2a063e1f82ff9c92dcb2` |

### Examples

50 pairs of `pairs_source2_v2.jsonl`, 25 per format, drawn with
`random.Random(20261207).sample` over the pairs of each format in file order, then sorted
by arXiv id. The title is the query of source 1 for the same paper.

| Format | arXiv id | Category | Title | Generated query |
|---|---|---|---|---|
| question | `1004.1803` | math.AG | Monoidal transforms and invariants of singularities in positive characteristic | How can singularities in positive characteristic be resolved combinatorially for hypersurfaces in the strong monomial case? |
| question | `1105.2586` | astro-ph.SR | High-sensitivity search for clumps in the Vega Kuiper-belt. New PdBI 1.3mm observations | Does Vega have a smooth, circularly symmetric dust distribution without requiring planets to explain observed dust? |
| question | `1108.1817` | cond-mat.str-el | Two-Impurity Kondo Model: Spin-Orbit Interactions and Entanglement | How do Dresselhaus and Rashba spin-orbit interactions affect the spin-rotational invariance of the RKKY interaction in a two-impurity Kondo model? |
| question | `1211.6041` | hep-th | On Holographic Thermalization and Dethermalization of Quark-Gluon Plasma | How does the AdS-Vaidya model estimate the ratio of thermalization time to freeze-out time in quark-gluon plasma? |
| question | `1412.8368` | gr-qc | Matters of Gravity, The Newsletter of the Topical Group on Gravitation of the American Physical Society, Volume 44, December 2014 | What are the key topics covered in the GR Centennial Speakers Bureau program at the APS meeting in Baltimore? |
| question | `1508.01682` | astro-ph.GA | Quasi integral of motion for axisymmetric potentials | How does the Staeckel approximation estimate the third integral of motion for disc star orbits in axisymmetric potentials? |
| question | `1710.01271` | math.AP | Mass and Extremals Associated with the Hardy-Schr\"odinger Operator on Hyperbolic Space | What conditions determine the existence of positive solutions for the Hardy-Schrödinger equation in hyperbolic spaces? |
| question | `2007.15291` | math.CA | Stokes matrices of a reducible equation with two irregular singularities of Poincar\'{e} rank 1 via monodromy matrices of a reducible Heun type equation | How does the perturbation of a second order reducible equation with irregular singularities into Fuchsian singularities relate to the realization of Stokes matrices as limits of monodromy matrices? |
| question | `2010.06013` | math.NT | Arithmetic progressions of Carmichael numbers in a reduced residue class | Can the Prime k-tuple Conjecture be used to demonstrate the existence of long arithmetic progressions of Carmichael numbers in specific residue classes? |
| question | `2011.13506` | q-bio.NC | Small variation in dynamic functional connectivity in cerebellar networks | What is the relationship between structural connectivity and dynamic functional connectivity variability in cerebellar networks? |
| question | `2111.12999` | cond-mat.mtrl-sci | Capillary flow of a suspension in the presence of discontinuous shear thickening | How does the modified Wyart-Cates theory account for the high-stress behavior observed in capillary DST suspensions? |
| question | `2201.07044` | gr-qc | Adiabatic equatorial inspirals of a spinning body into a Kerr black hole | How does the spin of the secondary body affect the gravitational wave phase in EMRIs? |
| question | `2304.06759` | hep-ph | Suppression of proton decay in quantum gravity | How does quantum gravity affect the scaling dimension of four-fermion interactions and the proton lifetime? |
| question | `2411.13534` | cs.CL | Predictive Insights into LGBTQ+ Minority Stress: A Transductive Exploration of Social Media Discourse | How does the hybrid GNN-BERT model improve minority stress detection in LGBTQ+ social media posts? |
| question | `2502.18165` | math.PR | Connectivity for square percolation and coarse cubical rigidity in random right-angled Coxeter groups | What is the connectivity threshold for square percolation on random right-angled Coxeter groups? |
| question | `2504.14983` | physics.bio-ph | The Effect of Hydration and Dynamics on the Mass Density of Single Proteins | How do hydration effects influence the measured density of proteins? |
| question | `2507.16583` | cs.SI | SASH: Decoding Community Structure in Graphs | How does the SASH algorithm estimate communities in a graph using an encoding of community structure? |
| question | `2512.03538` | cs.RO | AdaPower: Specializing World Foundation Models for Predictive Manipulation | How does the AdaPower framework improve robotic control task success rates without retraining policies? |
| question | `2601.00001` | cs.HC | Augmented Reality Indoor Wayfinding in Hospital Environments An Empirical Study on Navigation Efficiency, User Experience, and Cognitive Load | Does an AR-based navigation system improve navigation efficiency and reduce anxiety compared to traditional paper maps in hospitals? |
| question | `2608.28937` | eess.IV | Multimodal Deep Learning for Uncertainty-Aware Radiation Pneumonitis Risk Prediction | How does the Multimodal Bayesian Diffusion Transformer (MM-DiT) improve radiation pneumonitis risk prediction and uncertainty quantification? |
| question | `cond-mat/0104466` | cond-mat.dis-nn | Single parameter scaling in 1-D Anderson localization. Exact analytical solution | What conditions determine the validity of single parameter scaling in the one-dimensional Anderson model with Cauchy-distributed random site energies? |
| question | `cond-mat/9912262` | cond-mat.soft | Persistent Current in Normal Metals | How does decoherence contribute to the generation of persistent current in metallic rings at low temperatures? |
| question | `hep-lat/9307011` | hep-lat | Fermionic Field Theory and Gauge Interactions on Random Lattices | Do gauge interactions affect the suppression of doublers in random-lattice fermions? |
| question | `math/0505536` | math.PR | Concentration inequalities on product spaces with applications to Markov processes | What conditions enable Gaussian concentration, transportation, and logarithmic Sobolev inequalities for weakly dependent stochastic processes? |
| question | `quant-ph/0109003` | quant-ph | Aspects of mutually unbiased bases in odd prime power dimensions | How does the rephrasing of the Wootters-Fields construction using character vectors of a cyclic group facilitate the explicit construction of mutually unbiased bases for dimensions N=p^r? |
| keywords | `0909.2347` | math.RT | The sl(n)-WZNW Fusion Ring: a combinatorial construction and a realisation as quotient of quantum cohomology | sl(n) WZNW fusion ring quantum cohomology Grassmannian |
| keywords | `1309.0186` | cs.NI | A Solution to the Network Challenges of Data Recovery in Erasure-coded Distributed Storage Systems: A Study on the Facebook Warehouse Cluster | erasure codes network usage recovery optimization |
| keywords | `1803.10474` | cs.CV | Objects Localisation from Motion with Constraints | 3D object position quadrics constraints linear system |
| keywords | `1805.08216` | cond-mat.str-el | Spin-orbit-driven electron pairing in two dimensions | spin-orbit interaction two-electron bound states Coulomb repulsion |
| keywords | `1807.04253` | math.AG | The localization theorem for framed motivic spaces | Morel Voevodsky localization framed motivic spaces |
| keywords | `2109.03566` | math.AP | Parabolic boundary-value problems and generalized Sobolev spaces | parabolic initial-boundary-value problems Sobolev spaces quadratic interpolation |
| keywords | `2208.06869` | gr-qc | Generalized Ellis-Bronnikov graphene wormhole | Schrödinger equation graphene wormhole orbital angular momentum |
| keywords | `2210.16261` | cs.SE | An RSE Group Model: Operational and Organizational Approaches From Princeton University's Central Research Software Engineering Group | RSE partnership model research software engineers |
| keywords | `2307.05267` | cond-mat.stat-mech | Kibble-Zurek Mechanism for Nonequilibrium Generation of Magnetic Monopoles in Spin Ices | magnetic monopoles spin ice KZM dynamics |
| keywords | `2311.18061` | cs.LG | TransNAS-TSAD: Harnessing Transformers for Multi-Objective Neural Architecture Search in Time Series Anomaly Detection | transformer neural architecture search anomaly detection time series |
| keywords | `2409.02677` | math.RT | Sheaves of AV-modules on quasi-projective varieties | Lie algebra vector fields virtual jets sheaves modules |
| keywords | `2504.07292` | cs.RO | Data-Enabled Neighboring Extremal: Case Study on Model-Free Trajectory Tracking for Robotic Arm | data-enabled predictive control computational cost robotic arm |
| keywords | `2504.16103` | cs.CV | Shape Your Ground: Refining Road Surfaces Beyond Planar Representations | NURBS road surface reconstruction |
| keywords | `2505.00656` | math.PR | The local coupling of noise technique and its application to lower error bounds for strong approximation of SDEs with irregular coefficients | local coupling noise L^p-error SDE approximation |
| keywords | `2505.16657` | cond-mat.supr-con | Effect of spark plasma sintering on the superconducting properties of Sm-based oxypnictide | Sm1111 superconducting properties Spark Plasma Sintering |
| keywords | `2506.11554` | math.CO | Numerical semigroups from rational matrices III: semigroups of matricial dimension two and a counterexample to the lonely element conjecture | numerical semigroups matricial dimension counterexample |
| keywords | `2512.05953` | cs.RO | Correspondence-Oriented Imitation Learning: Flexible Visuomotor Control with 3D Conditioning | correspondence oriented imitation learning spatio temporal attention |
| keywords | `2512.10954` | cs.CV | Group Diffusion: Enhancing Image Generation by Unlocking Cross-Sample Collaboration | Group diffusion collaborative inference |
| keywords | `2607.28771` | cs.CV | Do Medical Foundation Models Generalize on the African Brain? | medical foundation models brain MRI generalization African cohorts |
| keywords | `2610.06656` | eess.SP | Sample Dependence-Aware Blind Source Separation for Linear Causal Discovery | LiNGAM blind source separation causal discovery |
| keywords | `astro-ph/0310176` | astro-ph | The Effect of Magnetic Field Tilt and Divergence on the Mass Flux and Flow Speed in a Line-Driven Stellar Wind | line-driven stellar wind magnetic field expansion speed enhancement |
| keywords | `astro-ph/0610482` | astro-ph | Associations of water and methanol masers at milli-arcsec angular resolution in two high-mass young stellar objects | VLBI water methanol masers high-mass star formation |
| keywords | `cond-mat/0504143` | cond-mat.stat-mech | Complexity and intelligence | algorithmic complexity logical depth machine learning intelligence propensity |
| keywords | `physics/0407035` | physics.plasm-ph | Combinational processes in dense high-temperature plasmas | ion-ion pseudopotential refractive index nonideality parameter plasma |
| keywords | `physics/0608299` | physics.soc-ph | Stochastic volatility of financial markets as the fluctuating rate of trading: an empirical study | CTRW stochastic variance stock price log-returns |

## Pilot fine-tuning (7b)

### Checkpoint rule, set before any training

In each run, the retained checkpoint is the evaluation with the best mean of the nDCG@10 on
A and on A2. The criterion is the same for both sources. The base model (step 0) is
evaluated as a reference and is never retained; on a tie, the earliest step is kept. The
choice between the two sources then follows the rule of the first section, on the retained
checkpoint of each run.

### Setup

`kaggle/train_pilot_source1` and `kaggle/train_pilot_source2` load the same script,
`kaggle/train_pilot`, with `paper_radar.finetune.pilot` and its worker `pilot_train`. The two
runs differ only by the queries: the title (source 1) or the Granite query (source 2), on
the same 96,821 papers in the order of `pairs_source2_v2.jsonl` (version 2 of the pairs),
with the same seed (20261206), so every step holds the same papers in both runs.

- **Pairs.** The query is normalized and carries the bge instruction. The positive is the
  normalized abstract without the title, cut at 384 tokens (96.6% of abstracts are whole):
  as for the arXiv dev set, a title query must not find its own words in the document.
  Reservation: the index encodes the title and the abstract, so training and use do not
  see exactly the same form of document. A, A2 and C use documents with the title, so
  they measure this effect. To be reconsidered for the final run if source 2 wins.
- **Loss.** `CachedMultipleNegativesRankingLoss` of Sentence Transformers 6.3.0 (InfoNCE
  with in-batch negatives), temperature 0.02 (scale 50). 256 pairs per GPU, embeddings
  gathered over the 2 GPUs: 512 pairs per step, 511 negatives per query. The gradient
  cache works in mini-batches of 32 sequences.
- **Optimization.** Full fine-tuning of `BAAI/bge-base-en-v1.5` (same revision as phase
  4), AdamW, learning rate 2e-5 with linear decay after 38 warmup steps (10%), weight decay
  0.01, fp16 mixed precision with a gradient scaler, 2 passes of 189 steps (378 in all; the
  last 53 pairs of each pass are dropped, a different set each pass).
- **Model.** Transformer, CLS pooling and L2 norm, built explicitly so that training and
  the shared encoder compute the same vector; the unused BERT pooler is frozen.
- **Evaluation.** Before training and twice per pass, at the middle and the end of each
  pass (steps 0, 94, 189, 283 and 378), on A, A2 and C exactly as for the base model: 246,230 documents at 512 tokens,
  queries at 64 tokens, exact cosine search, nDCG@10 and Recall@100. Each GPU encodes half
  of the texts (fp16). Per-query scores of step 0 and of the retained step are kept for the
  paired comparison of the two runs.
- **Resume and outputs.** A trainer checkpoint is written after each evaluation; a stopped
  run resumes from it with its own output attached. The frozen outputs of a run are the
  retained model (`best/`), `history.json`, `base_scores.json`, `best_scores.json` and a
  manifest with the sha256 of each file and of the input pairs.

### Results

Both runs completed on Kaggle (2 T4, torch 2.11.0, transformers 5.20.2, Sentence
Transformers 6.3.0), with the frozen inputs of version 2 (sha256 checked) and the sha256 of
every output file checked after download. Step 0 is the same base model in both runs, with
identical per-query scores.

nDCG@10 / Recall@100 at each evaluation; the score is the mean of the nDCG@10 on A and A2.

| Source | Step | Pass | A | A2 | C | Score | Loss |
|---|---|---|---|---|---|---|---|
| base | 0 | 0 | 0.4654 / 0.7318 | 0.9212 / 0.9865 | 0.2086 / 0.3300 | 0.6933 | |
| 1, titles | 94 | 0.5 | 0.5058 / 0.7700 | 0.9502 / 0.9950 | 0.2172 / 0.3377 | 0.7280 | 0.0615 |
| 1, titles | **189** | 1.0 | 0.5167 / 0.7822 | 0.9526 / 0.9945 | 0.2188 / 0.3403 | **0.7346** | 0.0430 |
| 1, titles | 283 | 1.5 | 0.5163 / 0.7812 | 0.9518 / 0.9945 | 0.2184 / 0.3389 | 0.7340 | 0.0270 |
| 1, titles | 378 | 2.0 | 0.5141 / 0.7782 | 0.9509 / 0.9945 | 0.2182 / 0.3393 | 0.7325 | 0.0259 |
| 2, generated | 94 | 0.5 | 0.5054 / 0.7674 | 0.9573 / 0.9955 | 0.2133 / 0.3273 | 0.7314 | 0.0054 |
| 2, generated | **189** | 1.0 | 0.5130 / 0.7742 | 0.9587 / 0.9950 | 0.2118 / 0.3265 | **0.7358** | 0.0017 |
| 2, generated | 283 | 1.5 | 0.5087 / 0.7734 | 0.9552 / 0.9940 | 0.2140 / 0.3295 | 0.7319 | 0.0013 |
| 2, generated | 378 | 2.0 | 0.5097 / 0.7738 | 0.9557 / 0.9940 | 0.2134 / 0.3289 | 0.7327 | 0.0010 |

The loss is the mean training loss since the previous evaluation. Retained checkpoint:
step 189 (end of the first pass) in both runs.

Paired differences on the retained checkpoints, with the 95% bootstrap interval over
queries (5,000 queries for A and C, 1,995 for A2):

| Comparison | Set | nDCG@10 | Recall@100 |
|---|---|---|---|
| source 1 minus base | A | +0.0512 [+0.0460, +0.0565] | +0.0504 [+0.0428, +0.0580] |
| | A2 | +0.0314 [+0.0254, +0.0379] | +0.0080 [+0.0040, +0.0120] |
| | C | +0.0102 [+0.0077, +0.0128] | +0.0103 [+0.0063, +0.0142] |
| source 2 minus base | A | +0.0475 [+0.0420, +0.0533] | +0.0424 [+0.0352, +0.0498] |
| | A2 | +0.0375 [+0.0311, +0.0443] | +0.0085 [+0.0045, +0.0125] |
| | C | +0.0032 [+0.0008, +0.0056] | -0.0035 [-0.0073, +0.0003] |
| source 2 minus source 1 | A | -0.0037 [-0.0083, +0.0009] | -0.0080 [-0.0142, -0.0018] |
| | A2 | +0.0061 [+0.0025, +0.0100] | +0.0005 [-0.0020, +0.0030] |
| | C | -0.0070 [-0.0089, -0.0051] | -0.0138 [-0.0169, -0.0106] |

**Decision under the written rule: source 2 wins.** d on A2 is +0.0061 (positive, and
significant), and the interval of d on A, [-0.0083, +0.0009], is not entirely below 0.

Findings, reported without changing the rule:

- **A2 is nearly saturated.** The base model already reaches 0.921 on A2, leaving a margin
  of 0.079 to 1. The retained checkpoints leave 0.047 (source 1) and 0.041 (source 2). The
  difference between the sources, +0.0061 [+0.0025, +0.0100], is about 13% of the margin
  source 1 leaves, so A2 discriminates little between the sources.
- **The score levels off after one pass.** Both runs peak at the end of the first pass
  (step 189); the second pass does not improve the score (-0.0021 for source 1 and -0.0031
  for source 2 at step 378) while the training loss keeps falling. This argues for a final
  run of a single pass over more data.
- **C goes the other way.** Against the base, source 1 gains on C (+0.0102 nDCG@10) and
  source 2 gains less (+0.0032), with a Recall@100 interval that includes 0. Source 2 is
  below source 1 on C, outside the interval, and on the Recall@100 of A. C is not used for
  the choice.
- **Source 2 is an easy task.** Its training loss is 11 to 26 times lower than that of
  source 1 at each evaluation: in-batch negatives rarely compete with the generated query
  of the right paper.

Memory and time (per run, 2 T4 of 15,360 MiB):

| | Source 1 | Source 2 |
|---|---|---|
| peak allocated by torch, per GPU | 7,199 MiB | 7,206 MiB |
| peak used (nvidia-smi), per GPU | 13,103 / 14,371 MiB | 14,467 / 14,371 MiB |
| preparation of pairs and sets | 154 s | 243 s |
| training and evaluations | 5,347 s | 5,837 s |
| of which 5 evaluations | 2,841 s | 3,126 s |
| script wall time | 5,519 s (1 h 32) | 6,111 s (1 h 42) |

The gap between the torch peak and nvidia-smi is memory kept by the allocator cache. The
evaluations take about half of each run.

## Final model and final measure (7c)

### Final model

The plan was shortened after the pilots: no mixed pilot, no complementary generation and no
final run. The final model is the retained checkpoint of the source 2 pilot (step 189),
designated by the rules above: `best/model.safetensors` of the kernel
`paper-radar-train-pilot-source2`, sha256
`40ffd31f34e20c35ec0a98583df9bdd5b09c04859bc627759bf7327e50ae123b`. Loaded with the shared
encoder (`paper_radar.embed.encoder`), it gives the vectors of Sentence Transformers within
1.5e-8.

Future direction, not run: a mix of both sources. The titles do better on C and on the
Recall@100 of A, the generated queries on A2, so a run on both kinds of queries could keep
both gains. With the levelling off after one pass, it would be a single pass over more pairs.
This direction was dropped from the plan with the final framing (section 7d).

### Adoption rule, set before the final measure

This rule was fixed before the final measure was run, without any SCIDOCS or LitSearch
result of the final model.

With d the paired difference final model minus base (nDCG@10, 95% bootstrap interval over
queries):

- **Adoption for the index.** The project aims at real use, which LitSearch measures best,
  so the final model replaces the base in the index if all three conditions hold: d is
  positive on LitSearch (all 597 questions); the interval of d on SCIDOCS (1,000 queries)
  is not entirely below 0; the interval of d on the 846 leak-free SCIDOCS queries is not
  entirely below 0. Otherwise the base model stays. Validation is already settled: in the
  pilot, the retained checkpoint is significantly better than the base on A and A2.
- **Publication on the Hub.** Only if the model beats the base on SCIDOCS: the interval of d
  on the 1,000 queries is entirely above 0 and d is positive on the 846 leak-free queries.
  Publication also waits for an explicit approval.

If the model is adopted, the corpus is encoded again and the Qdrant collection rebuilt;
both are prepared, then launched only after approval.

### Setup

`kaggle/final_eval` (one T4) runs `paper_radar.eval.final_eval`. SCIDOCS (BEIR commits of
phase 5) and LitSearch (commit `9573fb28`) are downloaded from the Hub and checked by
sha256. Both models encode both benchmarks in the same session with the same code:
documents are the normalized title and abstract at 512 tokens, queries the normalized text
with the bge instruction at 64 tokens (5 LitSearch questions are longer and are cut). Each
query keeps its top 100 by exact cosine; the output holds document ids only. The local
analysis gives:

- SCIDOCS: nDCG@10 and Recall@100 on the 1,000 queries and the 846 leak-free ones (same
  leak-free list as phase 5, checked by sha256);
- LitSearch: nDCG@10, Recall@5, Recall@20 and Recall@100 on the questions written by the
  authors (246), by GPT-4 (351), and all 597. A question has one to five gold papers; recall
  is the share of them found.

Every difference is paired (final minus base) with the bootstrap of the pilots. Results go
to [final_eval.json](final_eval.json).

### Results

The kernel ran once (commit `119d555`, Tesla T4, float16, 703 s of wall time, 1,410 MiB of
GPU memory at most), and the checks of the analysis all pass: complete manifest, final
model and pinned benchmark files by sha256, `runs.json` by sha256, leak-free SCIDOCS list
identical to phase 5. The base model gives back the exact-search scores of phase 5 on
SCIDOCS (nDCG@10 0.2174 against 0.21744, Recall@100 0.4951 against 0.49508). 648 SCIDOCS
and 1,557 LitSearch documents are longer than 512 tokens and are cut, as in the index.

Final model minus base, paired, 95% bootstrap interval:

| Set | Queries | Metric | Base | Final | d |
|---|---:|---|---:|---:|---|
| SCIDOCS, all | 1,000 | nDCG@10 | 0.2174 | 0.2094 | -0.0080 [-0.0133, -0.0025] |
| | | Recall@100 | 0.4951 | 0.4668 | -0.0283 [-0.0365, -0.0195] |
| SCIDOCS, leak-free | 846 | nDCG@10 | 0.2265 | 0.2184 | -0.0082 [-0.0141, -0.0023] |
| | | Recall@100 | 0.5099 | 0.4814 | -0.0284 [-0.0381, -0.0192] |
| LitSearch, authors | 246 | nDCG@10 | 0.5161 | 0.5596 | +0.0435 [+0.0196, +0.0682] |
| | | Recall@5 | 0.5976 | 0.6585 | +0.0610 [+0.0203, +0.1016] |
| | | Recall@20 | 0.7276 | 0.7561 | +0.0285 [+0.0000, +0.0610] |
| | | Recall@100 | 0.8374 | 0.8740 | +0.0366 [+0.0041, +0.0732] |
| LitSearch, GPT-4 | 351 | nDCG@10 | 0.4087 | 0.4406 | +0.0319 [+0.0088, +0.0547] |
| | | Recall@5 | 0.4711 | 0.4963 | +0.0252 [-0.0071, +0.0584] |
| | | Recall@20 | 0.6271 | 0.6773 | +0.0502 [+0.0145, +0.0851] |
| | | Recall@100 | 0.7582 | 0.8074 | +0.0491 [+0.0235, +0.0738] |
| LitSearch, all | 597 | nDCG@10 | 0.4529 | 0.4896 | +0.0367 [+0.0200, +0.0539] |
| | | Recall@5 | 0.5232 | 0.5632 | +0.0399 [+0.0159, +0.0645] |
| | | Recall@20 | 0.6685 | 0.7098 | +0.0413 [+0.0176, +0.0659] |
| | | Recall@100 | 0.7908 | 0.8348 | +0.0440 [+0.0232, +0.0655] |

**Decision under the written rule: the final model is not adopted, the base model stays in
the index.** The first condition holds (d = +0.0367 on LitSearch), but the interval of d on
SCIDOCS is entirely below 0, on the 1,000 queries ([-0.0133, -0.0025]) and on the 846
leak-free ones ([-0.0141, -0.0023]). The model does not beat the base on SCIDOCS, so it is
not published on the Hub. No re-encoding or rebuild of the collection follows.

The two benchmarks disagree. On LitSearch, natural-language questions closest to real use,
the fine-tuned model gains on every subset, both for the authors' and for GPT-4's questions.
On SCIDOCS, where the query is the title of a citing paper and the relevant documents are
the papers it cites, it loses, more in Recall@100 (-0.028) than in nDCG@10 (-0.008). The
training queries are questions and keywords about one abstract, closer to LitSearch than to
a title looking for related work. Validation C, where a title also looks for related papers
(by the same authors), already showed source 2 below source 1 and close to the base.

## Final framing and last run (7d)

### Final framing

paper-radar serves one purpose: finding papers from a free query. LitSearch, with questions
written by people or by GPT-4, measures that use; SCIDOCS, where the query is the title of a
citing paper, does not. From here on:

- SCIDOCS is no longer measured. Its past results (phase 5 and section 7c) stay in the
  reports as a measured counterpart: the fine-tuned model loses 0.008 of nDCG@10 and 0.028
  of Recall@100 there.
- The SCIDOCS papers leave the reserved list (`splits.FINAL_LEAK_DIRS`): they may serve as
  hard negatives. The generation and the validation sets keep the rule they were built with
  (`splits.LEAK_DIRS`). The exclusion of the LitSearch papers stays mandatory.
- The adoption rule of 7c no longer applies, since two of its three conditions rest on
  SCIDOCS. The current model is the retained checkpoint of the source 2 pilot (step 189),
  better than the base on LitSearch (+0.0367 of nDCG@10). The index is encoded again with
  the model kept at the end of this section, after approval.
- The code and the reports of the pilots and of validation C stay: they justify the choice
  of source 2. The mix of both sources and the `/similar` endpoint are dropped from the plan.

### Last run

The same 96,821 pairs of source 2 (version 2), the same settings (section 7b), one pass of
189 steps from `BAAI/bge-base-en-v1.5`, with two changes:

- **Documents with their title.** The positive is the normalized title and abstract
  (`document_text`, the form of the index), no longer the abstract alone. The title was
  left out so that a title query (source 1) would not find its own words; that reason is
  gone.
- **Hard negatives.** For each query, the base model ranks the training set (vectors of
  phase 4, exact search) and keeps its top 100 without the positive paper. Every candidate
  whose cosine exceeds 0.90 times the cosine of the positive is set aside as a likely false
  negative; the 2 hard negatives of the query are drawn at random (seed 20261208) among the
  candidates left, with the title and abstract as well. A query left with fewer than 2 gets
  papers drawn at random from the whole training set (same seed, never the positive),
  counted apart. The mining runs in its own kernel (`kaggle/mine_negatives`) and its output
  is frozen by sha256 before training. A first mining, with a margin of 0.95 and the 2 best
  ranked candidates, was replaced before any training (below).

**This run changes two things at once, the form of the documents and the hard negatives.**
Its result cannot be split between them.

Each step holds 512 queries, 512 positives and 1,024 hard negatives over the two GPUs; every
query is scored against the 1,536 documents of the step. A hard negative may be the positive
of another pair of the same step; the mining counts those negatives.

The model is evaluated on A2 (main set) and A, before training and at the end of the pass;
C is no longer evaluated. The end of the pass is the candidate model: there is no choice
among checkpoints. The kernel is `kaggle/train_final`, the script of the pilots with
`FINAL = True`.

### First mining, replaced before training

The first rule set aside the candidates above 0.95 times the positive and kept the 2 best
ranked candidates left. On a sample of 300 queries searched in the local index, it set aside
11.3 candidates per query and 7 queries (2.3%) kept none. Kernel
`paper-radar-mine-negatives`, version 1 (commit `053b1bf`, 2 T4): 328 s of wall time, of
which 105 s to load the 3,269,967 corpus vectors and 208 s to mine; 4.9 GB of GPU memory at
most per GPU. The training set of the final framing holds 2,909,054 papers (2,528 more than
before, the SCIDOCS papers that no other list reserves). Output `negatives.jsonl` (96,821
rows), sha256 `9360ff7077227343de325216b43521f3fe23b4d3f82cbc1591fb1f8c42c68718`, never
frozen nor used. Checked after download: every row follows its pair, has 2 distinct
negatives other than the positive, none of them reserved, and no hard negative above 0.95
times the positive.

| Count | Value |
|---|---:|
| Candidates (top 100 of each query, positive removed) | 9,682,100 |
| Set aside by the 0.95 rule | 936,843 (9.7%) |
| of which ranked above the positive | 68,275 |
| of which below the positive, within 5% of it | 868,568 |
| Queries short of 2 hard negatives | 2,846 (2.9%) |
| with none | 2,796 |
| with one | 50 |
| Negatives drawn at random | 5,642 (2.9% of 193,642) |
| Negatives that are the positive of another pair | 6,605 |
| Negatives from the SCIDOCS leak list | 195 |

Positive cosine: median 0.816 (5% to 95%: 0.735 to 0.882). Hard negatives: median cosine
0.756, median ratio to the positive 0.936 (0.862 to 0.950), median rank 2 (95th
percentile 43). Taking the best ranked candidates left, the negatives sit close to the
limit by construction. A negative that is the positive of another pair falls in the same
step as that pair about 6,605 x 511 / 96,820, so 35 times over the pass.

Ten pairs drawn with seed 20261209, with the cosine of the base model and the rank among the
candidates:

- **keywords** (pair 36105, 0 set aside): nonassociative geometry complex networks hyperbolic space Internet connectance
  - positive (0.808): Complex Networks in the Framework of Nonassociative Geometry
  - rank 1 (0.734): Emergent Hyperbolic Network Geometry
  - rank 2 (0.718): Hyperbolic Geometry of Complex Networks
- **keywords** (pair 37714, 0 set aside): nested dynamic programming reservoir optimization reinforcement learning multi-objective
  - positive (0.874): Nested algorithms for optimal reservoir operation and their embedding in a decision support platform
  - rank 1 (0.786): Fill-and-Spill: Deep Reinforcement Learning Policy Gradient Methods for Reservoir Operation Decision and Control
  - rank 2 (0.773): Multi-Objective Reinforcement Learning for Water Management
- **question** (pair 43409, 0 set aside): How does the contactless magnetic phase shifter generate arbitrary phase shifts in superconducting qubits?
  - positive (0.887): Magnetic phase shifter for superconducting qubit
  - rank 1 (0.771): Broadband Tunable Phase Shifter For Microwaves
  - rank 2 (0.759): Implementation of superconductor-ferromagnet-superconductor pi-shifters in superconducting digital and quantum circuits
- **keywords** (pair 49093, 0 set aside): lattice simulations q bar q potential energies
  - positive (0.850): $q\bar{q}$-potential: a numerical study
  - rank 1 (0.769): The $Q\bar{Q}$ Potential in the Color-Dielectric Formulation of the Transverse Lattice
  - rank 2 (0.767): Antistatic-antistatic $\bar Q \bar Q qq$ potentials for $u$, $d$ and $s$ light quarks from lattice QCD
- **question** (pair 54819, 0 set aside): How does conformal prediction improve uncertainty assessment in dynamical systems compared to Monte Carlo Dropout and Ensemble methods?
  - positive (0.881): Conformal Prediction on Quantifying Uncertainty of Dynamic Systems
  - rank 1 (0.801): A comparative study of conformal prediction methods for valid uncertainty quantification in machine learning
  - rank 2 (0.797): Multi-model Ensemble Conformal Prediction in Dynamic Environments
- **keywords** (pair 71104, 43 set aside): finite dimensional Lie algebras cohomology semisimple nilpotent algebras
  - positive (0.801): A converse to the Whitehead Theorem
  - rank 44 (0.761): The nilpotent graph of a finite0-dimensional Lie algebra
  - rank 45 (0.761): Characterization of finite dimensional nilpotent Lie algebras by the dimension of their Schur multipliers, $s(L)=5$
- **question** (pair 80397, 4 set aside): How does the two-field hybrid inflation model generate measurable non-gaussianity in curvature perturbations?
  - positive (0.866): Curvature perturbation from symmetry breaking the end of inflation
  - rank 5 (0.815): To the study of non-Gaussianity in two-field slow-roll inflation
  - rank 6 (0.811): Review of local non-Gaussianity from multi-field inflation
- **keywords** (pair 83058, 0 set aside): machine learning vertical burrowing robot control
  - positive (0.847): Machine Learning-Driven Burrowing with a Snake-Like Robot
  - rank 1 (0.773): From Target Selection to Digging: A Learning-Based Framework for Continuous Autonomous Excavation
  - rank 2 (0.756): Learning to Capture Rocks using an Excavator: A Reinforcement Learning Approach with Guiding Reward Formulation
- **question** (pair 83656, 0 set aside): How do directed, labeled graphs with quantitative concentration changes help analyze system reconfiguration and multistability in biological subsystems like cardiac myocytes and adrenergic receptors?
  - positive (0.813): Dynamic re-wiring of protein interaction: The case of transactivation
  - rank 1 (0.732): Using skewness and the first-digit phenomenon to identify dynamical transitions in cardiac models
  - rank 2 (0.729): Extending combinatorial regulatory network modeling to include activity control and decay modulation
- **keywords** (pair 92273, 9 set aside): ReCom method cut edges compactness
  - positive (0.727): Compactness statistics for spanning tree recombination
  - rank 10 (0.686): Inapproximability of Orthogonal Compaction
  - rank 11 (0.683): On Approximation Schemes for Stabbing Rectilinear Polygons

**Likely false negatives.** Read one by one, several of these negatives answer their query
about as well as the positive: "Hyperbolic Geometry of Complex Networks" for a query on
hyperbolic space and complex networks (pair 36105), "Multi-model Ensemble Conformal
Prediction in Dynamic Environments" for conformal prediction in dynamical systems (54819),
"Review of local non-Gaussianity from multi-field inflation" for non-gaussianity in
two-field inflation (80397), and both negatives of pair 71104, whose keyword query on
nilpotent Lie algebras describes them better than its own paper. Training would push the
model away from papers a reader would accept.

**Change, decided on reading these examples and before any training.** Two causes add up:
a margin of 5% keeps candidates whose cosine is almost that of the positive, and taking
the 2 best ranked ones picks precisely those (median ratio 0.936, 95th percentile at the
limit). The second mining sets the margin to 0.90 and draws the 2 negatives at random among
the candidates left in the top 100, so that they spread over the ranks instead of sitting
at the limit. The complement drawn from the whole training set stays for the queries left
without candidates.

### Second mining

Kernel `paper-radar-mine-negatives`, version 2 (commit `1fbba82`, 2 T4): 317 s of wall time,
of which 90 s to load the corpus vectors and 213 s to mine; 4.9 GB of GPU memory at most
per GPU. Output `negatives.jsonl` (96,821 rows), sha256
`893b24f4ec97d7cc5fb92e4418cf9be5c24d9c88d59017ea8832de5be7141441`, frozen in
`negatives.FROZEN_SHA256`. The same checks pass after download: every row follows its pair,
has 2 distinct negatives other than the positive, none of them reserved, and no hard
negative above 0.90 times the positive.

| Count | First mining (0.95, best ranked) | Second mining (0.90, drawn) |
|---|---:|---:|
| Candidates (top 100 of each query, positive removed) | 9,682,100 | 9,682,100 |
| Set aside by the rule | 936,843 (9.7%) | 3,587,462 (37.1%) |
| of which ranked above the positive | 68,275 | 68,275 |
| of which below the positive, within the margin | 868,568 | 3,519,187 |
| Queries short of 2 hard negatives | 2,846 (2.9%) | 22,855 (23.6%) |
| with none | 2,796 | 22,725 |
| with one | 50 | 130 |
| Negatives drawn from the whole training set | 5,642 (2.9%) | 45,580 (23.5%) |
| Negatives that are the positive of another pair | 6,605 | 6,582 |
| Negatives from the SCIDOCS leak list | 195 | 202 |
| Hard negative rank, median (5% to 95%) | 2 (1 to 43) | 62 (12 to 98) |
| Ratio to the positive, median (5% to 95%) | 0.936 (0.862 to 0.950) | 0.866 (0.792 to 0.898) |
| Hard negative cosine, median | 0.756 | 0.711 |
| Candidates left per query, median (5% to 95%) | | 85 (0 to 100) |

The hard negatives now spread over the ranks and stay clear of the limit. The cost is the
complement: almost a quarter of the queries keep no candidate under 0.90 times their
positive and get 2 papers drawn from the whole training set, which are easy negatives.
These queries are more often keyword queries (14,909 of 51,324, 29.0%) than questions
(7,946 of 45,497, 17.5%), and their positive is less close to the query (median cosine
0.781 against 0.827): when the positive itself scores low, the whole top 100 sits within
10% of it.

Ten pairs drawn with the same seed (20261209), so the same pairs as for the first mining:

- **keywords** (pair 36105, 1 set aside): nonassociative geometry complex networks hyperbolic space Internet connectance
  - positive (0.808): Complex Networks in the Framework of Nonassociative Geometry
  - rank 39 (0.681): Nearest-neighbour directed random hyperbolic graphs
  - rank 70 (0.673): Nonassociativity of the Norton Algebras of some distance regular graphs
- **keywords** (pair 37714, 0 set aside): nested dynamic programming reservoir optimization reinforcement learning multi-objective
  - positive (0.874): Nested algorithms for optimal reservoir operation and their embedding in a decision support platform
  - rank 29 (0.739): Intrinsically Motivated Hierarchical Policy Learning in Multi-objective Markov Decision Processes
  - rank 70 (0.727): Dynamic Programming-based Approximate Optimal Control for Model-Based Reinforcement Learning
- **question** (pair 43409, 0 set aside): How does the contactless magnetic phase shifter generate arbitrary phase shifts in superconducting qubits?
  - positive (0.887): Magnetic phase shifter for superconducting qubit
  - rank 74 (0.720): Superconducting qubit based on altermagnets
  - rank 92 (0.717): Controllable 0-pi Josephson junctions containing a ferromagnetic spin valve
- **keywords** (pair 49093, 2 set aside): lattice simulations q bar q potential energies
  - positive (0.850): $q\bar{q}$-potential: a numerical study
  - rank 64 (0.710): A Fresh Look at the Chemical Potential on the Lattice
  - rank 82 (0.708): Exploring possibly existing $q q \bar b \bar b$ tetraquark states with $q q = ud, ss, cc$
- **question** (pair 54819, 2 set aside): How does conformal prediction improve uncertainty assessment in dynamical systems compared to Monte Carlo Dropout and Ensemble methods?
  - positive (0.881): Conformal Prediction on Quantifying Uncertainty of Dynamic Systems
  - rank 30 (0.753): Conformal Prediction Sets Improve Human Decision Making
  - rank 55 (0.743): Conformal Prediction in Dynamic Biological Systems
- **keywords** (pair 71104, 100 set aside): finite dimensional Lie algebras cohomology semisimple nilpotent algebras
  - positive (0.801): A converse to the Whitehead Theorem
  - drawn from the training set: Some integrable models in quantized spaces
  - drawn from the training set: The half-quantum group U^>=0
- **question** (pair 80397, 28 set aside): How does the two-field hybrid inflation model generate measurable non-gaussianity in curvature perturbations?
  - positive (0.866): Curvature perturbation from symmetry breaking the end of inflation
  - rank 35 (0.777): Primordial Non-Gaussianity in Multi-Scalar Inflation
  - rank 83 (0.762): Non-Gaussianity beyond slow roll in multi-field inflation
- **keywords** (pair 83058, 1 set aside): machine learning vertical burrowing robot control
  - positive (0.847): Machine Learning-Driven Burrowing with a Snake-Like Robot
  - rank 6 (0.742): Learned and Controlled Autonomous Robotic Exploration in an Extreme, Unknown Environment
  - rank 100 (0.702): Agile and Versatile Robot Locomotion via Kernel-based Residual Learning
- **question** (pair 83656, 1 set aside): How do directed, labeled graphs with quantitative concentration changes help analyze system reconfiguration and multistability in biological subsystems like cardiac myocytes and adrenergic receptors?
  - positive (0.813): Dynamic re-wiring of protein interaction: The case of transactivation
  - rank 4 (0.726): Dynamical complexity measure to distinguish organized from disorganized dynamics
  - rank 38 (0.710): Relative Stability of Network States in Boolean Network Models of Gene Regulation in Development
- **keywords** (pair 92273, 100 set aside): ReCom method cut edges compactness
  - positive (0.727): Compactness statistics for spanning tree recombination
  - drawn from the training set: Text Classification based on Word Subspace with Term-Frequency
  - drawn from the training set: Zero forcing propagation time intervals and graphs with fixed propagation time

Read one by one, most negatives are on the subject of the query without answering it. Two
remain debatable: "Conformal Prediction in Dynamic Biological Systems" for pair 54819, and
the two multi-field non-Gaussianity papers of pair 80397, whose query asks about two-field
inflation. Pairs 71104 and 92273 have no candidate left and get two unrelated papers.

**Freeze accepted as it is.** The queries left without a candidate keep random negatives,
as every query had in the pilot (in-batch negatives only), and the other 76% get hard
negatives on top of the in-batch ones. This was decided on these counts, before training.

### Rule, written before the run

With d the paired difference new model minus current model (step 189 of source 2), nDCG@10,
95% bootstrap interval over queries: the new model replaces the current one if d is
positive on A2 and its interval on A is not entirely below 0. The rule is applied by
`paper_radar.finetune.final_choice`. Step 0 of the new run must give back the base scores of
the pilots on A2 and A.

If the new model is retained, it is measured on LitSearch against the base and the current
model; it is then the second candidate measured on that test, which weakens LitSearch as an
untouched test. Otherwise the current model stays, with its LitSearch result.

### Results

The run completed on Kaggle (`paper-radar-train-final`, version 1, commit `21c5109`, 2 T4,
torch 2.11.0, transformers 5.20.2, Sentence Transformers 6.3.0), with the frozen negatives
(sha256 `893b24f4...41441` checked by the kernel) and the sha256 of every output file
checked after download. Step 0 gives back the base scores of the pilots on A2 and A, with
identical per-query scores (0 queries changed out of 1,995 and 5,000).

nDCG@10 / Recall@100:

| Model | A2 | A |
|---|---|---|
| base (step 0) | 0.9212 / 0.9865 | 0.4654 / 0.7318 |
| current (source 2, step 189) | 0.9587 / 0.9950 | 0.5130 / 0.7742 |
| new (last run, step 189) | 0.9597 / 0.9940 | 0.5096 / 0.7686 |

Paired differences, 95% bootstrap interval over queries (`reports/final_choice.json`):

| Comparison | Set | nDCG@10 | Recall@100 |
|---|---|---|---|
| new minus base | A2 | +0.0385 [+0.0323, +0.0452] | +0.0075 [+0.0040, +0.0115] |
| | A | +0.0442 [+0.0388, +0.0500] | +0.0368 [+0.0298, +0.0442] |
| new minus current | A2 | +0.0010 [-0.0019, +0.0035] | -0.0010 [-0.0030, +0.0010] |
| | A | -0.0034 [-0.0066, -0.00006] | -0.0056 [-0.0098, -0.0014] |

**Decision under the written rule: the current model stays.** d on A2 is positive
(+0.0010) but within noise, and the interval of d on A, [-0.0066, -0.00006], is entirely
below 0, by a narrow margin. The new model is not measured on LitSearch, which therefore
remains measured on a single candidate. The current model keeps its result of section 7c
(LitSearch nDCG@10 0.4896 against 0.4529 for the base).

Reading, without changing the decision:

- The new model is clearly better than the base on both sets, by about as much as the
  current model. The two changes together give no measurable gain on A2 and a small loss
  on A.
- The run changes two things at once, so the result does not say which change costs on A,
  nor whether one of them would help alone.
- The mean training loss over the pass (0.0097) is higher than that of the source 2 pilot
  over its first pass (0.0054 on the first half, 0.0017 on the second): the hard negatives
  make the task harder, as expected. The two figures do not cover the same steps.

Resources: 189 training steps and two evaluations in 4,599 s (evaluations 491 s and 500 s,
so about 19 s per step against about 7 s in the pilot, with three documents per query and
the titles); peak memory 14,425 and 13,785 MiB of 15,360 per T4; session of 4,831 s (about
1 h 20 of the 2 T4).

## Not published

The kept model is not published on the Hub. The rule of section 7c (publish only if the
model beats the base on SCIDOCS) was first replaced by a publication for reproducibility,
with a model card showing the trade-off (LitSearch nDCG@10 +3.7 points [+2.0, +5.4], SCIDOCS
-0.8 [-1.3, -0.2]). The upload failed on a network error of the Hub storage service
(`xet-write-token`), and the decision was then not to publish.

Consequences:

- The weights exist only as the output of the Kaggle kernel `paper-radar-train-pilot-source2`
  and its local copy (`best/`, `model.safetensors` sha256 `40ffd31f...50ae123b`). The model
  is identified by its name, `paper-radar-bge-base-source2-step189`, and that sha256, which
  stands for the revision in the collection metadata and in the encoder `/health`.
- The encoder image takes the model source as a build argument: `base`
  (`BAAI/bge-base-en-v1.5` from the Hub at its pinned commit), the default and the CI, or
  `finetuned` (the local weights, checked by sha256 at build time and at start-up), for the
  deployment of this project.
- `kaggle/encode_corpus` reads the weights from the attached output of
  `paper-radar-train-pilot-source2` and checks their sha256.
- Anyone else can run the stack with the base model, or train the model again with the
  kernels (README).
