"""Search over the collection: dense, BM25 or hybrid (RRF), with category and date filters.

Shared by the API and the fusion measure of phase 8, so that the measure runs the requests
the API sends. The settings of production are in paper_radar.serving.production.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from typing import Any

from paper_radar.index import bm25, store

MODES = ("dense", "bm25", "hybrid")
DATE_FIELD = "first_submitted_at"


@dataclass(frozen=True)
class SearchSettings:
    """Dense search depth and quantization, and the weights of the hybrid RRF."""

    hnsw_ef: int = 128
    # None: no quantization; otherwise the quantized vectors are searched, then rescored.
    oversampling: float | None = None
    dense_weight: float = 1.0
    bm25_weight: float = 1.0
    rrf_k: int = store.RRF_K
    prefetch_limit: int = store.PREFETCH_LIMIT


def dense_params(settings: SearchSettings) -> Any:
    from qdrant_client import models

    if settings.oversampling is None:
        return models.SearchParams(hnsw_ef=settings.hnsw_ef)
    return models.SearchParams(
        hnsw_ef=settings.hnsw_ef,
        quantization=models.QuantizationSearchParams(
            rescore=True, oversampling=settings.oversampling
        ),
    )


def day_start(day: date) -> datetime:
    return datetime.combine(day, time.min, tzinfo=UTC)


def build_filter(
    categories: list[str] | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
) -> Any:
    """Papers with any of the categories (primary or cross-list), first submitted on a day
    within [date_from, date_to] (UTC). None when there is no condition."""
    from qdrant_client import models

    conditions: list[Any] = []
    if categories:
        conditions.append(
            models.FieldCondition(key="categories", match=models.MatchAny(any=list(categories)))
        )
    if date_from is not None or date_to is not None:
        conditions.append(
            models.FieldCondition(
                key=DATE_FIELD,
                range=models.DatetimeRange(
                    gte=day_start(date_from) if date_from is not None else None,
                    lt=day_start(date_to + timedelta(days=1)) if date_to is not None else None,
                ),
            )
        )
    if not conditions:
        return None
    return models.Filter(must=conditions)


def search(
    client: Any,
    collection: str,
    mode: str,
    limit: int,
    settings: SearchSettings,
    vector: list[float] | None = None,
    sparse: Any = None,
    query_filter: Any = None,
    with_payload: Any = False,
) -> list[Any]:
    """Scored points, best first. dense needs vector, bm25 needs sparse, hybrid both."""
    from qdrant_client import models

    if mode == "dense":
        response = client.query_points(
            collection,
            query=vector,
            using=store.DENSE,
            limit=limit,
            query_filter=query_filter,
            search_params=dense_params(settings),
            with_payload=with_payload,
        )
    elif mode == "bm25":
        response = client.query_points(
            collection,
            query=sparse,
            using=store.SPARSE,
            limit=limit,
            query_filter=query_filter,
            with_payload=with_payload,
        )
    elif mode == "hybrid":
        response = client.query_points(
            collection,
            prefetch=[
                models.Prefetch(
                    query=vector,
                    using=store.DENSE,
                    limit=max(limit, settings.prefetch_limit),
                    filter=query_filter,
                    params=dense_params(settings),
                ),
                models.Prefetch(
                    query=sparse,
                    using=store.SPARSE,
                    limit=max(limit, settings.prefetch_limit),
                    filter=query_filter,
                ),
            ],
            query=models.RrfQuery(
                rrf=models.Rrf(
                    k=settings.rrf_k, weights=[settings.dense_weight, settings.bm25_weight]
                )
            ),
            limit=limit,
            with_payload=with_payload,
        )
    else:
        raise ValueError(f"unknown mode {mode}")
    return list(response.points)


def sparse_query(model: Any, text: str) -> Any:
    """BM25 query vector of a normalized text."""
    return bm25.sparse_query(model, text)
