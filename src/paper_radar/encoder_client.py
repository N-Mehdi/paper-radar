"""HTTP client of the encoder service (paper_radar.encoder_service)."""

from __future__ import annotations

import time
from typing import Any

import httpx
import numpy as np

from paper_radar.embed.shards import EMBEDDING_DIM, NORM_TOLERANCE

BATCH = 64
ATTEMPTS = 3
RETRY_SECONDS = 5.0
TIMEOUT_SECONDS = 600.0


class EncoderError(RuntimeError):
    """The service answered with an error or with vectors that fail the checks."""


class EncoderClient:
    def __init__(
        self,
        url: str,
        transport: httpx.BaseTransport | None = None,
        retry_seconds: float = RETRY_SECONDS,
    ) -> None:
        self.http = httpx.Client(
            base_url=url.rstrip("/"), timeout=TIMEOUT_SECONDS, transport=transport
        )
        self.retry_seconds = retry_seconds

    def close(self) -> None:
        self.http.close()

    def request(self, method: str, path: str, **kwargs: Any) -> Any:
        """JSON body of the answer. Network errors and 5xx are retried, 4xx are not."""
        for attempt in range(1, ATTEMPTS + 1):
            try:
                response = self.http.request(method, path, **kwargs)
            except httpx.TransportError as exc:
                if attempt == ATTEMPTS:
                    raise EncoderError(f"{path}: {type(exc).__name__}") from exc
            else:
                if response.status_code < 500:
                    if response.status_code >= 400:
                        raise EncoderError(f"{path}: HTTP {response.status_code}")
                    return response.json()
                if attempt == ATTEMPTS:
                    raise EncoderError(f"{path}: HTTP {response.status_code}")
            time.sleep(self.retry_seconds * attempt)
        raise EncoderError(f"{path}: no answer")

    def health(self) -> dict[str, Any]:
        return self.request("GET", "/health")

    def embed(self, texts: list[str], kind: str, batch: int = BATCH) -> np.ndarray:
        """float32 unit vectors in input order, sent in batches of at most batch texts."""
        rows = []
        for start in range(0, len(texts), batch):
            part = texts[start : start + batch]
            body = self.request("POST", "/embed", json={"texts": part, "kind": kind})
            vectors = np.asarray(body["vectors"], dtype=np.float32)
            if vectors.shape != (len(part), EMBEDDING_DIM):
                raise EncoderError(f"/embed returned shape {vectors.shape} for {len(part)}")
            norms = np.linalg.norm(vectors, axis=1)
            if np.abs(norms - 1.0).max() > NORM_TOLERANCE:
                raise EncoderError("/embed returned vectors that are not unit length")
            rows.append(vectors)
        if not rows:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        return np.concatenate(rows)
