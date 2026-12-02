"""Encoder service: vectors over HTTP, for the daily indexing and the API.

POST /embed takes up to MAX_TEXTS texts and a kind:

- document: the text is encoded as given, up to 512 tokens. Callers build it with
  paper_radar.text.normalize.document_text, the function used for the whole corpus, and
  check that their text code hash equals the one reported by /health.
- query: the service normalizes the text and adds the bge instruction, up to 64 tokens.

Vectors are float32, L2-normalized, in input order. GET /health reports the model, its
revision and the sha256 of the text code, which the indexing task compares with the
collection metadata. ENCODER_MODEL_SOURCE (environment, set by the image) picks the model:
base (bge-base from the Hub cache, the default) or finetuned (local weights in
INDEX_MODEL_DIR, checked by sha256 at start-up). It runs on CPU in float32, one request at a
time.
"""

from __future__ import annotations

import os
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

import paper_radar
from paper_radar.embed import encoder, shards
from paper_radar.embedding_model import INDEX_MODEL_DIR, QUERY_INSTRUCTION, identity
from paper_radar.text.normalize import normalize_text

MAX_TEXTS = 256
DEVICE = "cpu"
MAX_LENGTH = {"document": 512, "query": 64}
# Smaller padded batches than on GPU: measured about 2.5 times faster on CPU.
TOKEN_BUDGET = 8192
MAX_BATCH = 64
SRC_DIR = Path(paper_radar.__file__).resolve().parent.parent


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=MAX_TEXTS)
    kind: Literal["document", "query"]


class EmbedResponse(BaseModel):
    model: str
    revision: str | None
    dim: int
    vectors: list[list[float]]


def prepare(texts: list[str], kind: str) -> list[str]:
    if kind == "document":
        return list(texts)
    prepared = []
    for text in texts:
        prepared.append(QUERY_INSTRUCTION + normalize_text(text))
    return prepared


def model_source() -> str:
    return os.environ.get("ENCODER_MODEL_SOURCE", "base")


def model_dir() -> Path:
    return Path(os.environ.get("INDEX_MODEL_DIR", str(INDEX_MODEL_DIR)))


def default_loader() -> tuple[Any, Any]:
    return encoder.load_source(model_source(), DEVICE, model_dir())


def torch_threads() -> int:
    import torch

    return torch.get_num_threads()


def health_values() -> dict[str, Any]:
    model, revision = identity(model_source())
    return {
        "status": "ok",
        "source": model_source(),
        "model": model,
        "revision": revision,
        "text_code_sha256": shards.text_code_sha256(SRC_DIR),
        "dim": shards.EMBEDDING_DIM,
        "device": DEVICE,
        "compute_dtype": encoder.compute_dtype(DEVICE),
        "max_length": MAX_LENGTH,
        "max_texts": MAX_TEXTS,
        "threads": torch_threads(),
        "torch": version("torch"),
        "transformers": version("transformers"),
    }


def create_app(loader: Callable[[], tuple[Any, Any]] = default_loader) -> FastAPI:
    state: dict[str, Any] = {}
    lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        state["tokenizer"], state["model"] = loader()
        state["health"] = health_values()
        yield
        state.clear()

    app = FastAPI(title="paper-radar encoder", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return state["health"]

    @app.post("/embed")
    def embed(request: EmbedRequest) -> EmbedResponse:
        texts = prepare(request.texts, request.kind)
        # One request at a time: torch already uses every core.
        with lock:
            vectors = encoder.encode(
                state["model"],
                state["tokenizer"],
                texts,
                MAX_LENGTH[request.kind],
                DEVICE,
                token_budget=TOKEN_BUDGET,
                max_batch=MAX_BATCH,
            )
        return EmbedResponse(
            model=state["health"]["model"],
            revision=state["health"]["revision"],
            dim=int(vectors.shape[1]),
            vectors=vectors.tolist(),
        )

    return app


app = create_app()
