import pyarrow as pa
import pyarrow.parquet as pq

from paper_radar.analysis import tokenization, tokenization_report


class Encoding:
    def __init__(self, ids):
        self.ids = ids


def has_digit(word):
    for char in word:
        if char.isdigit():
            return True
    return False


class SpaceTokenizer:
    """One token per space-separated word, [UNK] for words with a digit."""

    def token_to_id(self, token):
        return 100 if token == "[UNK]" else None

    def encode_batch(self, texts, add_special_tokens=True):
        out = []
        for text in texts:
            ids = []
            if add_special_tokens:
                ids.append(101)
            for word in text.split():
                ids.append(100 if has_digit(word) else 1)
            if add_special_tokens:
                ids.append(102)
            out.append(Encoding(ids))
        return out


ROWS = [
    ("2611.00001", "cs.CL", "A title", "Plain words only here"),
    ("math/9201001", "math.AG", "On $\\mathcal{O}$", "Let $x \\in X$ be 2x"),
]


def test_measure_rows_counts_each_variant():
    measured = tokenization.measure_rows(SpaceTokenizer(), ROWS)
    first, second = measured
    assert first["year"] == 2026
    assert first["archive"] == "cs"
    assert not first["has_math"]
    assert first["title_raw"] == 2
    assert first["abstract_norm"] == 4
    assert second["year"] == 1992
    assert second["archive"] == "math"
    assert second["has_math"]
    # Raw: "On", "$\mathcal{O}$". Normalized: "On", "O". Without math: "On".
    assert second["title_raw"] == 2
    assert second["title_norm"] == 2
    assert second["title_nomath"] == 1
    assert second["abstract_nomath"] == 3
    assert second["unk_raw"] == 1


def test_additivity_holds_for_space_tokenizer():
    measured = tokenization.measure_rows(SpaceTokenizer(), ROWS)
    assert tokenization.check_additivity(SpaceTokenizer(), ROWS, measured) == 0


def test_measure_writes_parquet(tmp_path):
    output = tmp_path / "lengths.parquet"
    result = tokenization.measure([ROWS], SpaceTokenizer(), output)
    assert result == {"papers": 2, "additivity_mismatches_first_batch": 0}
    table = pq.read_table(output)
    assert table.schema == tokenization.length_schema()
    assert table.num_rows == 2


def test_length_stats_limits():
    lengths = pa.array([100, 300, 600], pa.int64())
    stats = tokenization_report.length_stats(lengths)
    assert stats["max"] == 600
    assert stats["p50"] == 300
    at_256 = stats["limits"]["256"]
    assert at_256["truncated_share"] == round(2 / 3, 4)
    assert at_256["tokens_lost_share"] == round((44 + 344) / 1000, 4)
    assert at_256["cost_vs_512_linear"] == round((100 + 256 + 256) / (100 + 300 + 512), 3)
    assert stats["limits"]["512"]["truncated_share"] == round(1 / 3, 4)


def test_summarize_groups_by_year_and_archive(tmp_path):
    output = tmp_path / "lengths.parquet"
    tokenization.measure([ROWS], SpaceTokenizer(), output)
    table = pq.read_table(output)
    summary = tokenization_report.summarize(table, {"query_instruction_tokens": 8})
    assert summary["papers"] == 2
    years = []
    for row in summary["by_year"]:
        years.append(row["year"])
    assert years == [1992, 2026]
    archives = []
    for row in summary["by_archive"]:
        archives.append(row["archive"])
    assert sorted(archives) == ["cs", "math"]
    assert summary["latex"]["papers_with_math"] == 0.5
    assert summary["title_queries"]["with_instruction"]["max"] == 2 + 2 + 8
