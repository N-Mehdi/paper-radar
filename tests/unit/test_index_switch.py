"""Model sources, search alias and the conditions to move it."""

from types import SimpleNamespace

import pytest

from paper_radar import embedding_model
from paper_radar.embed import encoder, shards
from paper_radar.embedding_model import INDEX_MODEL, INDEX_MODEL_FILE, INDEX_MODEL_SHA256
from paper_radar.index import state, store

pytest.importorskip("fastembed")
models = pytest.importorskip("qdrant_client.models")

from paper_radar.index import switch  # noqa: E402

EXPORT = {"sha256": "abc", "last_updated_at": "2026-11-28T18:54:02.632605+00:00", "rows": 3}
BUILD = {"bm25": "sparse", "avg_len": 107.062}


def test_sources_and_identities():
    base = embedding_model.identity("base")
    finetuned = embedding_model.identity("finetuned")
    assert base == (embedding_model.MODEL_ID, embedding_model.MODEL_REVISION)
    assert finetuned == (INDEX_MODEL, INDEX_MODEL_SHA256)
    assert embedding_model.source_of(*base) == "base"
    assert embedding_model.source_of(*finetuned) == "finetuned"
    assert embedding_model.source_of(INDEX_MODEL, "0" * 64) is None
    with pytest.raises(ValueError, match="unknown"):
        embedding_model.identity("other")
    with pytest.raises(ValueError, match="unknown"):
        encoder.load_source("other", "cpu")


def test_check_index_model(tmp_path, monkeypatch):
    (tmp_path / INDEX_MODEL_FILE).write_bytes(b"weights")
    with pytest.raises(RuntimeError, match="sha256"):
        encoder.check_index_model(tmp_path)
    with pytest.raises(RuntimeError, match="sha256"):
        encoder.load_source("finetuned", "cpu", tmp_path)
    found = shards.file_sha256(tmp_path / INDEX_MODEL_FILE)
    monkeypatch.setattr(encoder, "INDEX_MODEL_SHA256", found)
    encoder.check_index_model(tmp_path)


def test_service_reads_its_source_from_the_environment(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    from paper_radar import encoder_service

    monkeypatch.delenv("ENCODER_MODEL_SOURCE", raising=False)
    monkeypatch.delenv("INDEX_MODEL_DIR", raising=False)
    assert encoder_service.model_source() == "base"
    assert encoder_service.model_dir() == embedding_model.INDEX_MODEL_DIR
    monkeypatch.setenv("ENCODER_MODEL_SOURCE", "finetuned")
    monkeypatch.setenv("INDEX_MODEL_DIR", str(tmp_path))
    assert encoder_service.model_source() == "finetuned"
    assert encoder_service.model_dir() == tmp_path


class FakeClient:
    def __init__(self, aliases=None, collections=None):
        self.aliases = dict(aliases or {})
        self.collections = dict(collections or {})
        self.requests = []

    def get_aliases(self):
        found = []
        for alias, collection in self.aliases.items():
            found.append(SimpleNamespace(alias_name=alias, collection_name=collection))
        return SimpleNamespace(aliases=found)

    def update_collection_aliases(self, change_aliases_operations):
        self.requests.append(change_aliases_operations)
        for operation in change_aliases_operations:
            if isinstance(operation, models.DeleteAliasOperation):
                del self.aliases[operation.delete_alias.alias_name]
            else:
                created = operation.create_alias
                self.aliases[created.alias_name] = created.collection_name
        return True

    def collection_exists(self, name):
        return name in self.collections

    def get_collection(self, name):
        status, metadata = self.collections[name]
        return SimpleNamespace(status=status, config=SimpleNamespace(metadata=metadata))


def test_point_alias_creates_then_replaces_in_one_request():
    client = FakeClient()
    store.point_alias(client, store.COLLECTION, "arxiv")
    assert client.aliases == {store.COLLECTION: "arxiv"}
    store.point_alias(client, store.COLLECTION, "arxiv_new")
    assert client.aliases == {store.COLLECTION: "arxiv_new"}
    assert len(client.requests) == 2
    assert len(client.requests[1]) == 2


def health():
    return {
        "model": INDEX_MODEL,
        "revision": INDEX_MODEL_SHA256,
        "text_code_sha256": shards.text_code_sha256(state.SRC_DIR),
        "dim": shards.EMBEDDING_DIM,
    }


def consistency(passed=True):
    return {"model": INDEX_MODEL, "revision": INDEX_MODEL_SHA256, "passed": passed}


def setup(status=None, metadata=None):
    if metadata is None:
        metadata = state.initial_state(BUILD, EXPORT, "finetuned")
    client = FakeClient(
        aliases={store.COLLECTION: "arxiv"},
        collections={"new": (status or models.CollectionStatus.GREEN, metadata)},
    )
    return client, {"collection": "new", "ids": {"passed": True}}


def test_switch_accepts_a_checked_collection():
    client, checks_report = setup()
    assert switch.problems(client, "new", health(), checks_report, consistency()) == []


def test_switch_rejects_each_failed_condition():
    client, checks_report = setup()
    assert switch.problems(client, store.COLLECTION, health(), {}, {}) == [
        f"{store.COLLECTION} is an alias"
    ]
    assert switch.problems(client, "missing", health(), {}, {}) == ["missing does not exist"]
    base_health = health()
    base_health["model"], base_health["revision"] = embedding_model.identity("base")
    found = switch.problems(client, "new", base_health, checks_report, consistency())
    assert found == [
        "encoder model differs from the collection",
        "encoder revision differs from the collection",
    ]
    found = switch.problems(client, "new", health(), {"collection": "arxiv"}, consistency())
    assert found == ["the checks report is about another collection"]
    failed = {"collection": "new", "ids": {"passed": False}}
    found = switch.problems(client, "new", health(), failed, consistency())
    assert found == ["the id check of the collection failed"]
    other = consistency()
    other["model"], other["revision"] = embedding_model.identity("base")
    found = switch.problems(client, "new", health(), checks_report, other)
    assert found == ["the CPU against GPU report is about another model"]
    found = switch.problems(client, "new", health(), checks_report, consistency(passed=False))
    assert found == ["the CPU against GPU check failed"]


def test_switch_rejects_an_unknown_model_or_a_collection_not_green():
    metadata = state.initial_state(BUILD, EXPORT, "finetuned")
    metadata["revision"] = "0" * 64
    client, checks_report = setup(metadata=metadata)
    found = switch.problems(client, "new", health(), checks_report, consistency())
    assert found[0] == "new was not built with a known model"
    client, checks_report = setup(status=models.CollectionStatus.YELLOW)
    found = switch.problems(client, "new", health(), checks_report, consistency())
    assert found == ["new is not green"]
