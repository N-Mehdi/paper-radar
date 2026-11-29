"""Summary and figures from the token lengths written by paper_radar.analysis.tokenization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from paper_radar.analysis.tokenization import DEFAULT_OUTPUT, SPECIAL_TOKENS, VARIANTS

LIMITS = (128, 256, 384, 512)
REFERENCE_LIMIT = 512
QUANTILES = (0.5, 0.9, 0.95, 0.99)
# Archives under this share of papers are grouped as "other".
MIN_ARCHIVE_SHARE = 0.01
REPORT_DIR = Path("reports")

# Reference palette, light surface. Orange is under 3:1, so lines carry direct labels.
SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
SERIES = ("#257de0", "#f47230", "#00b894")


def document_lengths(table: pa.Table, variant: str) -> pa.Array:
    total = pc.add(table["title_" + variant], table["abstract_" + variant])
    return pc.cast(pc.add(total, SPECIAL_TOKENS), pa.int64()).combine_chunks()


def abstract_lengths(table: pa.Table, variant: str) -> pa.Array:
    return pc.cast(
        pc.add(table["abstract_" + variant], SPECIAL_TOKENS), pa.int64()
    ).combine_chunks()


def ratio(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def share(mask: pa.Array) -> float:
    return ratio(pc.sum(mask).as_py() or 0, len(mask))


def capped_sum(lengths: pa.Array, limit: int, power: int = 1) -> int:
    capped = pc.min_element_wise(lengths, limit)
    if power == 2:
        capped = pc.multiply(capped, capped)
    return pc.sum(capped).as_py() or 0


def length_stats(lengths: pa.Array) -> dict[str, Any]:
    """Quantiles, and for each limit: truncated share, lost tokens, relative encoding cost."""
    total = pc.sum(lengths).as_py() or 0
    quantiles = pc.quantile(lengths, q=list(QUANTILES), interpolation="nearest").to_pylist()
    stats: dict[str, Any] = {
        "documents": len(lengths),
        "mean": round(ratio(total, len(lengths)), 1),
        "max": pc.max(lengths).as_py(),
    }
    for q, value in zip(QUANTILES, quantiles, strict=True):
        stats[f"p{round(q * 100)}"] = value
    reference_linear = capped_sum(lengths, REFERENCE_LIMIT)
    reference_quadratic = capped_sum(lengths, REFERENCE_LIMIT, power=2)
    limits = {}
    for limit in LIMITS:
        over = pc.subtract(lengths, limit)
        lost = pc.sum(pc.max_element_wise(over, 0)).as_py() or 0
        limits[str(limit)] = {
            "truncated_share": round(share(pc.greater(lengths, limit)), 4),
            "tokens_lost_share": round(ratio(lost, total), 4),
            "cost_vs_512_linear": round(ratio(capped_sum(lengths, limit), reference_linear), 3),
            "cost_vs_512_attention": round(
                ratio(capped_sum(lengths, limit, power=2), reference_quadratic), 3
            ),
        }
    stats["limits"] = limits
    return stats


def token_total(table: pa.Table, variant: str) -> int:
    return pc.sum(document_lengths(table, variant)).as_py() or 0


def latex_summary(table: pa.Table) -> dict[str, Any]:
    raw = token_total(table, "raw")
    norm = token_total(table, "norm")
    nomath = token_total(table, "nomath")
    with_latex = table.filter(table["has_latex"])
    unknown = {}
    for variant in VARIANTS:
        unknown[variant] = round(ratio(pc.sum(table["unk_" + variant]).as_py() or 0, raw), 6)
    return {
        "papers_with_math": round(share(table["has_math"]), 4),
        "papers_with_latex": round(share(table["has_latex"]), 4),
        "math_token_share": round(ratio(raw - nomath, raw), 4),
        "normalization_saving": round(ratio(raw - norm, raw), 4),
        "normalization_saving_in_latex_papers": round(
            ratio(
                token_total(with_latex, "raw") - token_total(with_latex, "norm"),
                token_total(with_latex, "raw"),
            ),
            4,
        ),
        "unk_per_token": unknown,
    }


def group_row(table: pa.Table) -> dict[str, Any]:
    norm = document_lengths(table, "norm")
    raw_total = token_total(table, "raw")
    quantiles = pc.quantile(norm, q=[0.5, 0.95, 0.99], interpolation="nearest").to_pylist()
    return {
        "papers": table.num_rows,
        "median_norm": quantiles[0],
        "p95_norm": quantiles[1],
        "p99_norm": quantiles[2],
        "over_256_norm": round(share(pc.greater(norm, 256)), 4),
        "over_512_norm": round(share(pc.greater(norm, 512)), 4),
        "with_math": round(share(table["has_math"]), 4),
        "math_token_share": round(ratio(raw_total - token_total(table, "nomath"), raw_total), 4),
        "normalization_saving": round(ratio(raw_total - token_total(table, "norm"), raw_total), 4),
    }


def by_year(table: pa.Table) -> list[dict[str, Any]]:
    rows = []
    years = pc.unique(table["year"].drop_null()).to_pylist()
    years.sort()
    for year in years:
        row = {"year": year}
        row.update(group_row(table.filter(pc.equal(table["year"], year))))
        rows.append(row)
    return rows


def by_archive(table: pa.Table) -> list[dict[str, Any]]:
    counts = pc.value_counts(table["archive"]).to_pylist()
    counts.sort(key=lambda item: -item["counts"])
    rows = []
    small = []
    for item in counts:
        if item["counts"] / table.num_rows < MIN_ARCHIVE_SHARE:
            small.append(item["values"])
            continue
        row = {"archive": item["values"]}
        row.update(group_row(table.filter(pc.equal(table["archive"], item["values"]))))
        rows.append(row)
    if small:
        row = {"archive": "other"}
        row.update(group_row(table.filter(pc.is_in(table["archive"], pa.array(small)))))
        rows.append(row)
    return rows


def summarize(table: pa.Table, run: dict[str, Any]) -> dict[str, Any]:
    documents = {}
    abstracts = {}
    for variant in VARIANTS:
        documents[variant] = length_stats(document_lengths(table, variant))
        abstracts[variant] = length_stats(abstract_lengths(table, variant))
    titles = pc.cast(pc.add(table["title_norm"], SPECIAL_TOKENS), pa.int64()).combine_chunks()
    instruction = run.get("query_instruction_tokens", 0)
    return {
        "model": run.get("model"),
        "revision": run.get("revision"),
        "measured_at": run.get("measured_at"),
        "papers": table.num_rows,
        "text": "title + ' ' + abstract, special tokens [CLS] and [SEP] included",
        "documents": documents,
        "abstracts": abstracts,
        "title_queries": {
            "instruction_tokens": instruction,
            "without_instruction": length_stats(titles),
            "with_instruction": length_stats(pc.add(titles, instruction)),
        },
        "latex": latex_summary(table),
        "by_year": by_year(table),
        "by_archive": by_archive(table),
    }


def _style(axis, title: str, xlabel: str, ylabel: str) -> None:
    axis.set_facecolor(SURFACE)
    axis.set_title(title, loc="left", color=TEXT, fontsize=12, pad=12)
    axis.set_xlabel(xlabel, color=TEXT_SECONDARY)
    axis.set_ylabel(ylabel, color=TEXT_SECONDARY)
    axis.tick_params(colors=TEXT_SECONDARY, length=0)
    axis.grid(True, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(GRID)


def _limit_lines(axis, vertical: bool) -> None:
    for limit in (256, 512):
        if vertical:
            axis.axvline(limit, color=TEXT_SECONDARY, linewidth=0.8)
            axis.annotate(
                str(limit),
                (limit, 1.0),
                xycoords=("data", "axes fraction"),
                xytext=(4, -12),
                textcoords="offset points",
                color=TEXT_SECONDARY,
                fontsize=9,
            )
        else:
            axis.axhline(limit, color=TEXT_SECONDARY, linewidth=0.8)
            axis.annotate(
                f"{limit} tokens",
                (0.5, limit),
                xycoords=("axes fraction", "data"),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                color=TEXT_SECONDARY,
                fontsize=9,
            )


def plot_length_survival(table: pa.Table, path: Path, max_length: int = 800) -> None:
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 4.5), dpi=150, facecolor=SURFACE)
    labels = {"raw": "raw text", "norm": "normalized text"}
    notes = ["Papers over the limit"]
    for index, variant in enumerate(("raw", "norm")):
        lengths = document_lengths(table, variant)
        counts = {}
        for item in pc.value_counts(lengths).to_pylist():
            counts[item["values"]] = item["counts"]
        remaining = len(lengths)
        xs = []
        ys = []
        for length in range(max_length + 1):
            remaining -= counts.get(length, 0)
            xs.append(length)
            ys.append(100.0 * remaining / len(lengths))
        axis.plot(xs, ys, color=SERIES[index], linewidth=2, label=labels[variant])
        over_256 = 100.0 * share(pc.greater(lengths, 256))
        over_512 = 100.0 * share(pc.greater(lengths, 512))
        notes.append(f"{labels[variant]}: {over_256:.1f}% over 256, {over_512:.2f}% over 512")
    axis.text(
        0.98,
        0.62,
        "\n".join(notes),
        transform=axis.transAxes,
        ha="right",
        va="top",
        color=TEXT,
        fontsize=9,
        linespacing=1.6,
    )
    _limit_lines(axis, vertical=True)
    _style(
        axis,
        "Share of papers longer than a given length (title + abstract)",
        "tokens",
        "% of papers",
    )
    axis.set_xlim(0, max_length)
    axis.set_ylim(0, 100)
    axis.legend(frameon=False, labelcolor=TEXT)
    figure.tight_layout()
    figure.savefig(path, facecolor=SURFACE)
    plt.close(figure)


def plot_by_year(rows: list[dict[str, Any]], path: Path) -> None:
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 4.5), dpi=150, facecolor=SURFACE)
    series = (
        ("median_norm", "median"),
        ("p95_norm", "95th percentile"),
        ("p99_norm", "99th percentile"),
    )
    for index, (key, label) in enumerate(series):
        years = []
        values = []
        for row in rows:
            years.append(row["year"])
            values.append(row[key])
        axis.plot(years, values, color=SERIES[index], linewidth=2, label=label)
        axis.annotate(
            label,
            (years[-1], values[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=TEXT,
            fontsize=9,
        )
    _limit_lines(axis, vertical=False)
    _style(axis, "Normalized title + abstract length by submission year", "year", "tokens")
    axis.set_ylim(0, 640)
    axis.legend(frameon=False, labelcolor=TEXT, loc="lower right", ncols=3)
    figure.tight_layout()
    figure.savefig(path, facecolor=SURFACE)
    plt.close(figure)


def plot_math_by_archive(rows: list[dict[str, Any]], path: Path) -> None:
    import matplotlib.pyplot as plt

    ordered = list(rows)
    ordered.sort(key=lambda row: row["math_token_share"])
    names = []
    values = []
    for row in ordered:
        names.append(row["archive"])
        values.append(100.0 * row["math_token_share"])
    figure, axis = plt.subplots(figsize=(8, 0.32 * len(names) + 1.4), dpi=150, facecolor=SURFACE)
    bars = axis.barh(names, values, color=SERIES[0], height=0.6)
    for bar, value in zip(bars, values, strict=True):
        axis.annotate(
            f"{value:.1f}%",
            (bar.get_width(), bar.get_y() + bar.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            color=TEXT,
            fontsize=8,
        )
    _style(axis, "Share of raw tokens inside math spans, by primary archive", "% of tokens", "")
    axis.grid(True, axis="x", color=GRID, linewidth=0.8)
    axis.grid(False, axis="y")
    axis.set_xlim(0, max(values) * 1.15)
    figure.tight_layout()
    figure.savefig(path, facecolor=SURFACE)
    plt.close(figure)


def main(argv: list[str] | None = None) -> None:
    from paper_radar.analysis.tokenization import load_tokenizer, query_instruction_tokens

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lengths", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args(argv)
    run = json.loads(args.lengths.with_suffix(".json").read_text("utf-8"))
    run["query_instruction_tokens"] = query_instruction_tokens(load_tokenizer())
    table = pq.read_table(args.lengths)
    summary = summarize(table, run)
    summary["additivity_mismatches_first_batch"] = run.get("additivity_mismatches_first_batch")
    figures = args.report_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "tokenization.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    plot_length_survival(table, figures / "tokenization_length.png")
    plot_by_year(summary["by_year"], figures / "tokenization_by_year.png")
    plot_math_by_archive(summary["by_archive"], figures / "tokenization_math_by_archive.png")


if __name__ == "__main__":
    main()
