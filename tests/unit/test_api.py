"""Search API with a fake Qdrant client and a fake encoder (needs fastapi and qdrant-client)."""

from datetime import UTC, date, datetime
from types import SimpleNamespace

import numpy as np
import pytest

from paper_radar.embedding_model import INDEX_MODEL, INDEX_MODEL_SHA256, MODEL_ID, MODEL_REVISION

pytest.importorskip("fastapi")
models = pytest.importorskip("qdrant_client.models")

from fastapi.testclient import TestClient  # noqa: E402

from paper_radar import api, search  # noqa: E402
from paper_radar.config import MissingSettingError  # noqa: E402
from paper_radar.index import store  # noqa: E402

PAYLOAD = {
    "arxiv_id": "2401.00001",
    "version": 2,
    "title": "Sparse attention for long documents",
    "primary_category": "cs.CL",
    "categories": ["cs.CL", "cs.LG"],
    "first_submitted_at": "2024-01-01T10:00:00+00:00",
    "update_date": "2024-02-01",
}


class FakeQdrant:
    def __init__(self, metadata):
        self.metadata = metadata
        self.calls = []

    def get_aliases(self):
        alias = SimpleNamespace(alias_name=store.COLLECTION, collection_name="arxiv_new")
        return SimpleNamespace(aliases=[alias])

    def get_collection(self, name):
        return SimpleNamespace(config=SimpleNamespace(metadata=self.metadata))

    def query_points(self, collection, **kwargs):
        self.calls.append((collection, kwargs))
        point = SimpleNamespace(id="x", score=0.5, payload=dict(PAYLOAD))
        return SimpleNamespace(points=[point])


class FakeEncoder:
    def __init__(self, model=INDEX_MODEL, revision=INDEX_MODEL_SHA256):
        self.model = model
        self.revision = revision
        self.embedded = []

    def health(self):
        return {"model": self.model, "revision": self.revision}

    def embed(self, texts, kind):
        self.embedded.append((list(texts), kind))
        return np.ones((len(texts), 4), dtype=np.float32) / 2


def metadata():
    return {"model": INDEX_MODEL, "revision": INDEX_MODEL_SHA256, "avg_len": 107.0}


def no_graph(backend):
    raise MissingSettingError("missing environment variables: LLM_API_KEY")


def make_client(encoder=None, graph_factory=None):
    qdrant = FakeQdrant(metadata())
    encoder = encoder or FakeEncoder()
    loaded = []

    def sparse_loader(avg_len):
        loaded.append(avg_len)
        return SimpleNamespace(avg_len=avg_len)

    backend = api.Backend(qdrant, encoder, sparse_loader)
    app = api.create_app(lambda: backend, graph_factory or no_graph)
    return TestClient(app), qdrant, encoder, loaded


@pytest.fixture(autouse=True)
def fake_sparse(monkeypatch):
    def sparse_query(model, text):
        return models.SparseVector(indices=[1], values=[1.0])

    monkeypatch.setattr(search, "sparse_query", sparse_query)


def test_dense_search_returns_papers_with_links():
    client, qdrant, encoder, _ = make_client()
    with client:
        body = client.get("/search", params={"q": "long inputs", "mode": "dense"}).json()
    assert body["count"] == 1
    assert body["results"][0]["url"] == "https://arxiv.org/abs/2401.00001"
    assert body["results"][0]["categories"] == ["cs.CL", "cs.LG"]
    assert encoder.embedded == [(["long inputs"], "query")]
    collection, kwargs = qdrant.calls[0]
    assert collection == store.COLLECTION
    assert kwargs["using"] == store.DENSE
    assert kwargs["query_filter"] is None


def test_bm25_does_not_need_the_encoder():
    client, _, encoder, loaded = make_client(FakeEncoder(MODEL_ID, MODEL_REVISION))
    with client:
        response = client.get("/search", params={"q": "long inputs", "mode": "bm25"})
        dense = client.get("/search", params={"q": "long inputs", "mode": "dense"})
    assert response.status_code == 200
    assert loaded == [107.0]
    assert encoder.embedded == []
    assert dense.status_code == 503
    assert "does not serve the model" in dense.json()["detail"]


def test_hybrid_sends_two_prefetches_and_the_weights():
    client, qdrant, _, _ = make_client()
    with client:
        response = client.get("/search", params={"q": "long inputs", "mode": "hybrid"})
    assert response.status_code == 200
    _, kwargs = qdrant.calls[0]
    assert len(kwargs["prefetch"]) == 2
    weights = [api.production.SEARCH.dense_weight, api.production.SEARCH.bm25_weight]
    assert kwargs["query"].rrf.weights == weights


def test_default_mode_is_the_chosen_fusion():
    client, qdrant, _, _ = make_client()
    with client:
        body = client.get("/search", params={"q": "long inputs"}).json()
    assert body["mode"] == api.production.DEFAULT_MODE == "hybrid"
    _, kwargs = qdrant.calls[0]
    assert kwargs["query"].rrf.weights == [1.0, 0.5]


def test_filters_reach_the_query():
    client, qdrant, _, _ = make_client()
    params = {
        "q": "long inputs",
        "mode": "dense",
        "category": ["cs.CL", "cs.IR"],
        "date_from": "2024-01-01",
        "date_to": "2024-01-31",
    }
    with client:
        assert client.get("/search", params=params).status_code == 200
    _, kwargs = qdrant.calls[0]
    assert kwargs["query_filter"] == search.build_filter(
        ["cs.CL", "cs.IR"], date(2024, 1, 1), date(2024, 1, 31)
    )


def test_invalid_requests_are_rejected():
    client, _, _, _ = make_client()
    with client:
        assert client.get("/search", params={"q": ""}).status_code == 422
        assert client.get("/search", params={"q": "   "}).status_code == 422
        assert client.get("/search", params={"q": "x", "mode": "other"}).status_code == 422
        assert client.get("/search", params={"q": "x", "limit": 0}).status_code == 422
        assert client.get("/search", params={"q": "x", "limit": 101}).status_code == 422
        reversed_dates = {"q": "x", "date_from": "2024-02-01", "date_to": "2024-01-01"}
        assert client.get("/search", params=reversed_dates).status_code == 422


def test_health_reports_the_identities():
    client, _, _, _ = make_client()
    with client:
        body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["collection"] == "arxiv_new"
    assert body["index_model"] == body["encoder_model"] == INDEX_MODEL
    other, _, _, _ = make_client(FakeEncoder(MODEL_ID, MODEL_REVISION))
    with other:
        body = other.get("/health").json()
    assert body["status"] == "degraded"
    assert body["problems"] == ["the encoder does not serve the model of the index"]


def test_first_refresh_reads_the_state_just_after_boot(monkeypatch):
    # time.monotonic() starts near 0 at boot: the empty snapshot must not pass for a cached one.
    now = [5.0]
    monkeypatch.setattr(api.time, "monotonic", lambda: now[0])
    encoder = FakeEncoder()
    backend = api.Backend(FakeQdrant(metadata()), encoder, lambda avg_len: None)
    first = backend.refresh()
    assert first["dense_ready"] is True
    now[0] += api.STATE_TTL_SECONDS - 1
    assert backend.refresh() is first
    now[0] += 1
    assert backend.refresh() is not first


def test_build_filter():
    assert search.build_filter() is None
    found = search.build_filter(["cs.CL"], date(2024, 1, 1), date(2024, 1, 31))
    category, dates = found.must
    assert category.key == "categories"
    assert category.match.any == ["cs.CL"]
    assert dates.key == search.DATE_FIELD
    assert dates.range.gte == datetime(2024, 1, 1, tzinfo=UTC)
    assert dates.range.lt == datetime(2024, 2, 1, tzinfo=UTC)
    only_end = search.build_filter(date_to=date(2024, 1, 31)).must[0]
    assert only_end.range.gte is None


def test_dense_params_follow_the_quantization():
    plain = search.dense_params(search.SearchSettings(hnsw_ef=64))
    assert plain.hnsw_ef == 64
    assert plain.quantization is None
    quantized = search.dense_params(search.SearchSettings(hnsw_ef=64, oversampling=3.0))
    assert quantized.quantization.rescore is True
    assert quantized.quantization.oversampling == 3.0
    with pytest.raises(ValueError, match="unknown mode"):
        search.search(None, "c", "other", 10, search.SearchSettings())


class FakeGraph:
    """Compiled graph giving a fixed state, or raising."""

    def __init__(self, result):
        self.result = result
        self.inputs = []

    def invoke(self, inputs):
        self.inputs.append(inputs)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def ask_with(result, body):
    pytest.importorskip("langgraph")
    fake = FakeGraph(result)
    client, _, _, _ = make_client(graph_factory=lambda backend: fake)
    with client:
        return client.post("/ask", json=body), fake


def test_ask_returns_the_answer_and_its_papers():
    from paper_radar.rag.sources import Filters, Source

    state = {
        "found": True,
        "answer": "Yes [2401.00001].",
        "cited": [Source("2401.00001", "Sparse attention", "text")],
        "queries": ["sparse attention"],
        "model": "fake",
        "llm_calls": 3,
        "waited_seconds": 0.25,
    }
    body = {"question": " Is it? ", "category": ["cs.CL"], "date_from": "2024-01-01"}
    response, fake = ask_with(state, body)
    assert response.status_code == 200
    found = response.json()
    assert found["answer"] == "Yes [2401.00001]."
    assert found["citations"] == [
        {
            "arxiv_id": "2401.00001",
            "title": "Sparse attention",
            "url": "https://arxiv.org/abs/2401.00001",
        }
    ]
    assert found["waited_ms"] == 250
    assert fake.inputs[0]["question"] == "Is it?"
    assert fake.inputs[0]["filters"] == Filters(("cs.CL",), date(2024, 1, 1), None)


def test_ask_errors():
    from psycopg import OperationalError

    from paper_radar.rag import llm

    cases = [
        (llm.LLMRateLimitError("limited"), 503),
        (llm.LLMDailyQuotaError("spent", 860.5), 503),
        (llm.LLMError("refused"), 502),
        (OperationalError("password=x"), 503),
    ]
    for error, status in cases:
        response, _ = ask_with(error, {"question": "q"})
        assert response.status_code == status
        assert "password" not in response.text
    assert ask_with({}, {"question": "  "})[0].status_code == 422
    dates = {"question": "q", "date_from": "2024-02-01", "date_to": "2024-01-01"}
    assert ask_with({}, dates)[0].status_code == 422


def test_ask_gives_the_wait_of_the_daily_quota():
    pytest.importorskip("langgraph")
    from paper_radar.rag import llm

    response, _ = ask_with(llm.LLMDailyQuotaError("spent", 860.5), {"question": "q"})
    assert response.headers["Retry-After"] == "861"


def test_ask_without_key_leaves_the_search_available():
    pytest.importorskip("langgraph")
    client, _, _, _ = make_client()
    with client:
        response = client.post("/ask", json={"question": "q"})
        assert client.get("/search", params={"q": "x"}).status_code == 200
    assert response.status_code == 503
    assert "LLM_API_KEY" in response.json()["detail"]


def test_retriever_searches_then_reads_the_abstracts(monkeypatch):
    from paper_radar.rag import sources

    monkeypatch.setattr(sources, "read_papers", lambda dsn, ids: (dsn, ids))
    qdrant = FakeQdrant(metadata())
    backend = api.Backend(qdrant, FakeEncoder(), lambda avg_len: None)
    retrieve = api.make_retriever(backend, "dsn")
    found = retrieve("q", sources.Filters(("cs.CL",)), 10)
    assert found == ("dsn", ["2401.00001"])
    assert qdrant.calls[0][1]["limit"] == 10
    assert qdrant.calls[0][1]["prefetch"][0].filter == search.build_filter(["cs.CL"])
