"""Search API: GET /search, POST /ask and GET /health.

/search encodes the query with the encoder service (kind query: normalized text with the bge
instruction) and searches the collection behind the alias store.COLLECTION with
paper_radar.search. Modes: dense, bm25 or hybrid (RRF); the default and the search settings
are those of paper_radar.serving.production. Filters: categories (any of them, primary or
cross-list) and an interval of first submission dates (UTC days, both ends included).

Dense and hybrid searches need the encoder to serve the model of the collection: the API
compares the (model, revision) of the encoder /health with the collection metadata and
answers 503 when they differ. BM25 works without the encoder.

/ask answers a question from the papers found (paper_radar.rag). It also needs LLM_API_KEY
and the POSTGRES_ variables; without them it answers 503 and the rest of the API works.

Settings: QDRANT_URL and ENCODER_URL from the environment.
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import date
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from paper_radar import search
from paper_radar.config import MissingSettingError
from paper_radar.index import bm25, state, store
from paper_radar.serving import production
from paper_radar.text.normalize import normalize_text

MAX_QUERY_CHARS = 1000
MAX_LIMIT = 100
MAX_CATEGORIES = 20
# Longest wait for the rate limit of the model in one call of /ask.
ASK_MAX_WAIT_SECONDS = 30.0
PAYLOAD_FIELDS = [
    "arxiv_id",
    "version",
    "title",
    "primary_category",
    "categories",
    "first_submitted_at",
    "update_date",
]
ABS_URL = "https://arxiv.org/abs/"
# The collection metadata and the encoder identity are read again after this many seconds.
STATE_TTL_SECONDS = 60.0


class Paper(BaseModel):
    arxiv_id: str
    version: int | None
    title: str | None
    primary_category: str | None
    categories: list[str]
    first_submitted_at: str | None
    update_date: str | None
    url: str
    score: float


class SearchResponse(BaseModel):
    query: str
    mode: str
    limit: int
    count: int
    took_ms: float
    results: list[Paper]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    category: list[str] = Field(default=[], max_length=MAX_CATEGORIES)
    date_from: date | None = None
    date_to: date | None = None


class Citation(BaseModel):
    arxiv_id: str
    title: str
    url: str


class AskResponse(BaseModel):
    question: str
    # False: no relevant paper, and answer says so.
    found: bool
    answer: str
    citations: list[Citation]
    queries: list[str]
    model: str
    llm_calls: int
    # Part of took_ms spent waiting for the rate limit of the model.
    waited_ms: float
    took_ms: float


class Backend:
    """Qdrant, the encoder and the BM25 query model, with the identity checks."""

    def __init__(self, client: Any, encoder: Any, sparse_loader: Callable[[float], Any]) -> None:
        self.client = client
        self.encoder = encoder
        self.sparse_loader = sparse_loader
        self.sparse_model: Any = None
        self.avg_len: float | None = None
        self.lock = threading.Lock()
        # None until the first read: time.monotonic() can be close to 0 after a boot.
        self.checked_at: float | None = None
        self.snapshot: dict[str, Any] = {}

    def collection_state(self) -> dict[str, Any]:
        return state.read(self.client, store.COLLECTION)

    def refresh(self, force: bool = False) -> dict[str, Any]:
        """Alias target, collection metadata and encoder identity, cached STATE_TTL_SECONDS."""
        with self.lock:
            if (
                not force
                and self.checked_at is not None
                and time.monotonic() - self.checked_at < STATE_TTL_SECONDS
            ):
                return self.snapshot
            found: dict[str, Any] = {"problems": []}
            try:
                found["collection"] = store.alias_names(self.client).get(store.COLLECTION)
                current = self.collection_state()
                found["index_model"] = current.get("model")
                found["index_revision"] = current.get("revision")
                found["avg_len"] = current.get("avg_len")
            except Exception as exc:  # reported in /health
                found["problems"].append(f"qdrant: {type(exc).__name__}")
            try:
                health = self.encoder.health()
                found["encoder_model"] = health.get("model")
                found["encoder_revision"] = health.get("revision")
                found["encoder_runtime"] = health.get("runtime", "torch")
            except Exception as exc:  # reported in /health
                found["problems"].append(f"encoder: {type(exc).__name__}")
            if "index_model" in found and "encoder_model" in found:
                index_pair = (found["index_model"], found["index_revision"])
                encoder_pair = (found["encoder_model"], found["encoder_revision"])
                if index_pair != encoder_pair:
                    found["problems"].append("the encoder does not serve the model of the index")
            found["dense_ready"] = not found["problems"]
            self.snapshot = found
            self.checked_at = time.monotonic()
            return found

    def sparse(self, text: str) -> Any:
        snapshot = self.refresh()
        avg_len = snapshot.get("avg_len")
        if avg_len is None:
            raise HTTPException(503, "BM25 is not available: no avg_len in the collection")
        with self.lock:
            if self.sparse_model is None or self.avg_len != avg_len:
                self.sparse_model = self.sparse_loader(avg_len)
                self.avg_len = avg_len
            model = self.sparse_model
        return search.sparse_query(model, normalize_text(text))

    def vector(self, text: str) -> list[float]:
        snapshot = self.refresh()
        if not snapshot.get("dense_ready"):
            raise HTTPException(503, "dense search unavailable: " + "; ".join(snapshot["problems"]))
        return self.encoder.embed([text], "query")[0].tolist()

    def find(
        self,
        text: str,
        mode: str = production.DEFAULT_MODE,
        limit: int = 10,
        query_filter: Any = None,
        with_payload: Any = False,
    ) -> list[Any]:
        """Scored points of a query with the production settings."""
        vector = None
        sparse = None
        if mode in ("dense", "hybrid"):
            vector = self.vector(text)
        if mode in ("bm25", "hybrid"):
            sparse = self.sparse(text)
        return search.search(
            self.client,
            store.COLLECTION,
            mode,
            limit,
            production.SEARCH,
            vector=vector,
            sparse=sparse,
            query_filter=query_filter,
            with_payload=with_payload,
        )


def default_backend() -> Backend:
    from paper_radar.encoder_client import EncoderClient

    client = store.connect(os.environ["QDRANT_URL"])
    encoder = EncoderClient(os.environ["ENCODER_URL"])
    return Backend(client, encoder, bm25.load_sparse_model)


def make_retriever(backend: Backend, dsn: str) -> Any:
    """Search of the question answering graph: production mode, with the abstracts."""
    from paper_radar.rag import sources

    def retrieve(query: str, filters: sources.Filters, limit: int) -> list[sources.Source]:
        points = backend.find(
            query,
            limit=limit,
            query_filter=search.build_filter(
                list(filters.categories), filters.date_from, filters.date_to
            ),
            with_payload=["arxiv_id"],
        )
        arxiv_ids = []
        for point in points:
            arxiv_ids.append(point.payload["arxiv_id"])
        return sources.read_papers(dsn, arxiv_ids)

    return retrieve


def default_graph(backend: Backend, model: Any = None) -> Any:
    """Graph with the model of the environment, or with a given ChatModel."""
    from paper_radar.rag import graph, llm, sources

    if model is None:
        model = llm.from_environment(max_wait_seconds=ASK_MAX_WAIT_SECONDS)
    return graph.build_graph(model, make_retriever(backend, sources.database_dsn()))


def paper(point: Any) -> Paper:
    values = point.payload or {}
    arxiv_id = values.get("arxiv_id", "")
    return Paper(
        arxiv_id=arxiv_id,
        version=values.get("version"),
        title=values.get("title"),
        primary_category=values.get("primary_category"),
        categories=list(values.get("categories") or []),
        first_submitted_at=values.get("first_submitted_at"),
        update_date=values.get("update_date"),
        url=ABS_URL + arxiv_id,
        score=float(point.score),
    )


def create_app(
    factory: Callable[[], Backend] = default_backend,
    graph_factory: Callable[[Backend], Any] = default_graph,
) -> FastAPI:
    holder: dict[str, Any] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        holder["backend"] = factory()
        try:
            holder["graph"] = graph_factory(holder["backend"])
        except MissingSettingError as exc:
            holder["graph_problem"] = str(exc)
        yield
        holder.clear()

    app = FastAPI(title="paper-radar", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, Any]:
        snapshot = holder["backend"].refresh(force=True)
        return {
            "status": "ok" if not snapshot["problems"] else "degraded",
            "alias": store.COLLECTION,
            "collection": snapshot.get("collection"),
            "index_model": snapshot.get("index_model"),
            "index_revision": snapshot.get("index_revision"),
            "encoder_model": snapshot.get("encoder_model"),
            "encoder_revision": snapshot.get("encoder_revision"),
            "encoder_runtime": snapshot.get("encoder_runtime"),
            "default_mode": production.DEFAULT_MODE,
            "problems": snapshot["problems"],
        }

    @app.get("/search")
    def run_search(
        q: Annotated[str, Query(min_length=1, max_length=MAX_QUERY_CHARS)],
        mode: Literal["dense", "bm25", "hybrid"] = production.DEFAULT_MODE,
        limit: Annotated[int, Query(ge=1, le=MAX_LIMIT)] = 10,
        category: Annotated[list[str] | None, Query(max_length=MAX_CATEGORIES)] = None,
        date_from: date | None = None,
        date_to: date | None = None,
    ) -> SearchResponse:
        if not q.strip():
            raise HTTPException(422, "the query is empty")
        if date_from is not None and date_to is not None and date_from > date_to:
            raise HTTPException(422, "date_from is after date_to")
        backend = holder["backend"]
        started = time.perf_counter()
        points = backend.find(
            q,
            mode,
            limit,
            query_filter=search.build_filter(category, date_from, date_to),
            with_payload=PAYLOAD_FIELDS,
        )
        results = []
        for point in points:
            results.append(paper(point))
        return SearchResponse(
            query=q,
            mode=mode,
            limit=limit,
            count=len(results),
            took_ms=round(1000 * (time.perf_counter() - started), 1),
            results=results,
        )

    @app.post("/ask")
    def run_ask(body: AskRequest) -> AskResponse:
        from psycopg import OperationalError

        from paper_radar.rag import graph, llm, sources

        question = body.question.strip()
        if not question:
            raise HTTPException(422, "the question is empty")
        if body.date_from and body.date_to and body.date_from > body.date_to:
            raise HTTPException(422, "date_from is after date_to")
        if "graph" not in holder:
            raise HTTPException(503, "/ask is not available: " + holder["graph_problem"])
        filters = sources.Filters(tuple(body.category), body.date_from, body.date_to)
        started = time.perf_counter()
        try:
            state = graph.ask(holder["graph"], question, filters)
        except llm.LLMDailyQuotaError as exc:
            headers = {"Retry-After": str(math.ceil(exc.retry_after or 3600))}
            raise HTTPException(503, str(exc), headers=headers) from exc
        except llm.LLMRateLimitError as exc:
            raise HTTPException(503, str(exc), headers={"Retry-After": "60"}) from exc
        except llm.LLMError as exc:
            raise HTTPException(502, str(exc)) from exc
        except OperationalError as exc:
            # The message of the driver can hold connection details.
            raise HTTPException(503, "the abstracts are not available") from exc
        cited = []
        for source in state["cited"]:
            cited.append(
                Citation(
                    arxiv_id=source.arxiv_id, title=source.title, url=ABS_URL + source.arxiv_id
                )
            )
        return AskResponse(
            question=question,
            found=state["found"],
            answer=state["answer"],
            citations=cited,
            queries=state["queries"],
            model=state["model"],
            llm_calls=state["llm_calls"],
            waited_ms=round(1000 * state["waited_seconds"], 1),
            took_ms=round(1000 * (time.perf_counter() - started), 1),
        )

    return app


app = create_app()
