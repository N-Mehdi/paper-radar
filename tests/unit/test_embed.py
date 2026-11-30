from datetime import UTC, date, datetime
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from paper_radar.embed import export, shards

SRC = Path(__file__).resolve().parents[2] / "src"


def corpus_row(arxiv_id):
    return (
        arxiv_id,
        1,
        "A title",
        "An abstract.",
        "cs.CL",
        ["cs.CL"],
        datetime(2026, 1, 2, tzinfo=UTC),
        date(2026, 1, 3),
    )


def test_corpus_row_groups_follow_shards(tmp_path):
    rows = []
    for number in range(25):
        rows.append(corpus_row(f"2601.{number:05d}"))
    path = tmp_path / "corpus.parquet"
    info = export.write_corpus(iter([rows[:7], rows[7:]]), path, shard_size=10)
    assert info == {"rows": 25, "first_id": "2601.00000", "last_id": "2601.00024"}
    metadata = pq.ParquetFile(path).metadata
    sizes = []
    for index in range(metadata.num_row_groups):
        sizes.append(metadata.row_group(index).num_rows)
    assert sizes == [10, 10, 5]
    assert export.shard_count(25, 10) == 3
    assert pq.read_table(path).schema == export.CORPUS_SCHEMA


def test_corpus_rejects_unsorted_or_duplicate_ids(tmp_path):
    with pytest.raises(ValueError):
        export.write_corpus(iter([[corpus_row("2601.2"), corpus_row("2601.1")]]), tmp_path / "a")
    with pytest.raises(ValueError):
        export.write_corpus(iter([[corpus_row("2601.1"), corpus_row("2601.1")]]), tmp_path / "b")


def test_byte_order_matches_python_order():
    ids = ["math/9201001", "0704.0001", "hep-th/9901001", "2611.00001", "math.AG/9901001"]
    assert sorted(ids) == [
        "0704.0001",
        "2611.00001",
        "hep-th/9901001",
        "math.AG/9901001",
        "math/9201001",
    ]
    assert 'COLLATE "C"' in export.SELECT_SQL


RUN = {
    "corpus_sha256": "c",
    "model": "m",
    "revision": "r",
    "max_length": 512,
    "text_code_sha256": "t",
    "dim": 768,
}


def write_shard(directory, index, ids):
    shards.npy_path(directory, index).write_bytes(b"vectors" + str(index).encode())
    shards.write_ids(shards.ids_path(directory, index), ids)
    manifest = dict(RUN)
    manifest.update(
        {
            "shard": index,
            "rows": len(ids),
            "npy_sha256": shards.file_sha256(shards.npy_path(directory, index)),
            "ids_sha256": shards.file_sha256(shards.ids_path(directory, index)),
        }
    )
    shards.write_manifest(shards.manifest_path(directory, index), manifest)


def test_complete_shard_is_reusable(tmp_path):
    write_shard(tmp_path, 3, ["a", "b"])
    assert shards.check_shard(tmp_path, 3, RUN, 2) == []
    assert shards.read_ids(shards.ids_path(tmp_path, 3)) == ["a", "b"]
    assert shards.shard_name(3) == "shard_00003"


def test_shard_without_manifest_or_with_other_settings_is_recomputed(tmp_path):
    assert shards.check_shard(tmp_path, 0, RUN, 2) == ["no manifest"]
    write_shard(tmp_path, 0, ["a", "b"])
    other = dict(RUN)
    other["revision"] = "other"
    assert shards.check_shard(tmp_path, 0, other, 2) == ["revision differs"]
    assert shards.check_shard(tmp_path, 0, RUN, 3) == ["row count differs"]


def test_corrupted_shard_is_recomputed(tmp_path):
    write_shard(tmp_path, 1, ["a", "b"])
    shards.npy_path(tmp_path, 1).write_bytes(b"changed")
    assert shards.check_shard(tmp_path, 1, RUN, 2) == ["npy checksum differs"]


def test_text_code_hash_covers_normalization_files():
    digest = shards.text_code_sha256(SRC)
    assert len(digest) == 64
    assert digest == shards.text_code_sha256(SRC)


def test_shard_plan_helpers():
    assert shards.shard_rows(250, 100) == [100, 100, 50]
    assert shards.shard_rows(200, 100) == [100, 100]
    assert shards.round_robin([4, 7, 9], 2) == [[4, 9], [7]]
    assert shards.expected_npy_bytes(100000) == 307200000


def test_batches_by_tokens_respect_budget_and_cover_all():
    lengths = [10, 500, 20, 30, 40, 512, 5]
    order = sorted(range(len(lengths)), key=lambda position: lengths[position])
    batches = shards.batches_by_tokens(lengths, order, token_budget=1024, max_batch=3)
    seen = []
    for batch in batches:
        assert len(batch) <= 3
        longest = 0
        for position in batch:
            longest = max(longest, lengths[position])
            seen.append(position)
        assert longest * len(batch) <= 1024
    assert seen == order
