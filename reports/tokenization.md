# Tokenization analysis

Model: `BAAI/bge-base-en-v1.5`, tokenizer at Hub revision
`a5beb1e3e68b9ab74eb54cfd186867f64f240e1a` (BERT uncased WordPiece, 30,522 tokens, at most
512 positions). Measured on 2026-11-29 over the whole `papers_latest` view: 3,269,967 papers
(Kaggle snapshot of 2026-11-21 plus the OAI days up to 2026-11-27). Full numbers are in
[tokenization.json](tokenization.json).

## Method

Every paper is measured, not a sample, so the breakdowns by year and archive below are exact.
A document is `title + " " + abstract`, as MTEB joins BEIR titles and texts. Lengths count the
`[CLS]` and `[SEP]` tokens. Three versions of each text are tokenized:

| Version | Text |
|---|---|
| raw | whitespace collapsed, LaTeX as published |
| normalized | `paper_radar.text.normalize`: markup removed, content kept |
| without math | raw text with every math span removed, to weigh the math |

Titles and abstracts are tokenized apart. The BERT pre-tokenizer splits on spaces, so the
document length is exactly their sum plus 2. This was checked on the first 20,000 papers: no
difference.

The normalization keeps the content of the markup and drops the markup itself:

- math delimiters (`$`, `$$`, `\(`, `\[`) and grouping braces are removed;
- font, style and spacing commands are dropped: `\mathcal{O}` becomes `O`, and `\emph{new}`
  becomes `new`;
- citations and labels (`\cite{...}`, `\ref{...}`) are dropped;
- named symbols lose their backslash (`\alpha` becomes `alpha`), and common relations become
  ASCII (`\geq` becomes `>=`, `\to` becomes `->`);
- TeX accents become Unicode letters (`Schr\"odinger` becomes `Schrödinger`).

## Lengths

| Document (title + abstract) | mean | median | p95 | p99 | max |
|---|---|---|---|---|---|
| raw | 233.9 | 225 | 407 | 505 | 1609 |
| normalized | 225.3 | 219 | 387 | 450 | 1225 |
| without math | 218.1 | 213 | 375 | 430 | 1247 |

Truncation of normalized documents by sequence limit. The cost columns are relative to 512,
for batches sorted by length (each batch padded to its longest document):

| Limit | papers truncated | tokens lost | cost, linear layers | cost, attention |
|---|---|---|---|---|
| 128 | 84.1% | 45.6% | 0.54 | 0.26 |
| 256 | 35.6% | 11.2% | 0.89 | 0.74 |
| 384 | 5.35% | 0.95% | 0.99 | 0.97 |
| 512 | 0.17% (5,561 papers) | 0.03% | 1 | 1 |

On raw text, 0.88% of papers (28,922) exceed 512 tokens.

![Share of papers longer than a given length](figures/tokenization_length.png)

Abstracts keep getting longer. The median document grows from 128 tokens in 1991 to 255 in
2025 and 277 in 2026 (a partial year, to 2026-11-27). In 2026, 59.9% of papers exceed 256
tokens and 0.27% exceed 512. The 95th and 99th percentiles are flat near 385 and 450 since
2010, under arXiv's abstract length limit.

![Length by submission year](figures/tokenization_by_year.png)

## LaTeX

- **Prevalence:** 35.7% of papers contain LaTeX markup, and 29.5% contain math.
- **Weight:** math spans hold 6.8% of the raw tokens, from 0.5% in eess to 18.4% in math.
- **Why it costs tokens:** the tokenizer splits markup into pieces with no content. `\mathrm{ee}`
  becomes `\`, `math`, `##rm`, `{`, `ee`, `}`. `\geq` becomes `\`, `ge`, `##q`.
- **Unknown tokens:** no `[UNK]` token appears in any version.

| Archive | papers | median length | over 256 | over 512 | with math | math tokens | saved by normalization |
|---|---|---|---|---|---|---|---|
| cs | 863,060 | 255 | 49.0% | 0.06% | 11.1% | 1.9% | 1.2% |
| math | 622,857 | 156 | 16.4% | 0.21% | 50.6% | 18.4% | 9.7% |
| cond-mat | 360,706 | 210 | 30.0% | 0.07% | 32.5% | 5.6% | 3.2% |
| astro-ph | 347,458 | 300 | 64.1% | 0.66% | 36.9% | 6.5% | 3.5% |
| physics | 221,832 | 223 | 36.4% | 0.08% | 20.4% | 3.0% | 1.8% |
| hep-ph | 146,512 | 182 | 23.0% | 0.28% | 50.5% | 14.4% | 6.5% |
| quant-ph | 140,715 | 196 | 24.3% | 0.03% | 23.5% | 3.9% | 2.2% |
| hep-th | 116,128 | 171 | 17.3% | 0.04% | 38.6% | 7.0% | 3.8% |
| eess | 85,630 | 248 | 45.6% | 0.05% | 6.8% | 0.5% | 0.4% |
| gr-qc | 74,615 | 189 | 25.7% | 0.05% | 34.1% | 6.2% | 3.4% |
| stat | 67,716 | 234 | 38.2% | 0.03% | 15.3% | 2.0% | 1.3% |
| nucl-th | 36,603 | 184 | 22.3% | 0.08% | 49.4% | 11.1% | 5.9% |
| q-bio | 35,803 | 256 | 49.7% | 0.15% | 8.3% | 0.8% | 0.6% |
| math-ph | 35,366 | 153 | 14.7% | 0.09% | 36.3% | 9.9% | 5.6% |
| other (under 1% each) | 114,966 | 185 | 22.6% | 0.22% | 32.6% | 10.9% | 5.4% |

Lengths in this table are for normalized text; math token shares are for raw text.

![Math tokens by archive](figures/tokenization_math_by_archive.png)

- **Overall effect:** normalization removes 3.7% of all tokens, and 9.1% in papers with LaTeX.
- **Truncation:** at 512 tokens, it cuts truncated papers by a factor of 5, from 28,922 to
  5,561.

Examples:

| Paper | Raw | Tokens | Normalized | Tokens |
|---|---|---|---|---|
| 0704.0388 | `...by an $\mathcal{O}(\eVq)$ mass-squared difference, $\Dmq_\Sbl$.` | 61 | `...by an O( eVq ) mass-squared difference, Dmq _ Sbl .` | 49 |
| 0704.1807 | `...immersion $f\colon M^n\to \R^{n+1}$ of ... dimension $n\geq 3$...` | 146 | `...immersion f : M^n -> R ^n+1 of ... dimension n >= 3...` | 117 |

Token counts are for the whole first sentence of each abstract.

## Queries

Titles have a median of 16 tokens and a 99th percentile of 36. The bge query instruction
`Represent this sentence for searching relevant passages: ` adds 8 tokens. With it, 0.45% of
titles exceed 48 tokens and 0.036% exceed 64.

## Decisions

1. **Documents are encoded with `max_seq_length` 512, the model maximum.**
   - **256 is too short:** it truncates 35.6% of papers (59.9% of 2026 papers, which is what the
     daily feed adds) and drops 11.2% of the tokens.
   - **384 saves almost nothing:** it truncates 5.4% of papers for about 1% less compute.
   - **512 costs little:** with batches sorted by length, it costs about 12% more than 256.
     Attention adds about `n / (6 x 768)` to the per-token cost of BERT-base, under 6% at the
     mean length, so the linear column is the one that counts.
   - **Volume:** about 737 M tokens to encode after normalization, 225 per paper on average.
2. **Documents and queries go through `paper_radar.text.normalize`.**
   - **What it removes:** tokens without content (`$`, `\`, braces, font commands), while
     keeping words and symbols.
   - **Effect on truncation:** papers truncated at 512 are divided by 5.
   - **Effect on BM25:** a query for `alpha` matches a paper that wrote `$\alpha$`.
   - **Limits:** the model may have seen raw LaTeX in training, so normalized math is a small
     change of input. Custom macros stay as words (`\eVq` becomes `eVq`), and fractions keep
     no structure (`\frac{1}{2}` becomes `frac 1 2`).
   - **No tuning on SCIDOCS:** the choice is fixed here, not tuned on SCIDOCS, whose only split
     is the test set.
3. **Queries use a 64-token limit, instruction included.** It truncates 0.036% of titles.
4. **For fine-tuning, the positive length is chosen in phase 7.** Normalized abstracts have a
   99th percentile of 429 tokens: 512 keeps 99.9% of them whole, 384 keeps 96.6%.

## Reproduce

```bash
uv sync --group analysis
uv run --env-file .env python -m paper_radar.analysis.tokenization   # about 40 min on 12 cores
uv run python -m paper_radar.analysis.tokenization_report
```

Per-paper lengths go to `outputs/tokenization/lengths.parquet`, which is not versioned.
