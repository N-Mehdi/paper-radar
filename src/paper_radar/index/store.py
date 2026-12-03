"""Qdrant collection layout for paper-radar.

Point id: UUID5 of the arxiv_id, so a reload overwrites the same points. Dense vectors are
float32, cosine, kept on disk (memory tier cold); a storage of int8 or binary adds quantized
copies pinned in RAM, searched first and rescored with the float32 vectors. Payload indexes
are created before the upload, as the Qdrant documentation advises. HNSW (m=16,
ef_construct=100) is built once the upload is done: indexing_threshold is 0 during the
upload, then set back to the default.

Searches and the daily sync use the alias COLLECTION. A rebuild goes into a new collection,
and the alias is moved to it in one request once its checks pass; the previous collection
is kept.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from paper_radar.config import PROJECT_URL
from paper_radar.embed.shards import EMBEDDING_DIM
from paper_radar.index import bm25

# Alias read and written by the daily sync and the searches.
COLLECTION = "arxiv_search"
DENSE = "dense"
SPARSE = "bm25"
TEXT_FIELD = "text"
POINT_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, PROJECT_URL)
HNSW_M = 16
HNSW_EF_CONSTRUCT = 100
# Qdrant default, in kilobytes of vectors per segment.
INDEXING_THRESHOLD = 10000
RRF_K = 60
PREFETCH_LIMIT = 100
KEYWORD_FIELDS = ("arxiv_id", "primary_category", "categories")
# first_submitted_at: the date filter of the API (phase 9).
DATETIME_FIELDS = ("update_date", "first_submitted_at")
STORAGES = ("float32", "int8", "binary")
INT8_QUANTILE = 0.99


def point_id(arxiv_id: str) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, arxiv_id))


def connect(url: str, timeout: int = 120) -> Any:
    from qdrant_client import QdrantClient

    return QdrantClient(url=url, prefer_grpc=True, timeout=timeout)


def payload(row: dict[str, Any], text: str | None = None) -> dict[str, Any]:
    values = {
        "arxiv_id": row["arxiv_id"],
        "version": row["version"],
        "title": row["title"],
        "primary_category": row["primary_category"],
        "categories": list(row["categories"] or []),
        "first_submitted_at": row["first_submitted_at"].isoformat()
        if row["first_submitted_at"] is not None
        else None,
        "update_date": row["update_date"].isoformat() if row["update_date"] is not None else None,
    }
    if text is not None:
        values[TEXT_FIELD] = text
    return values


def quantization_config(storage: str) -> Any:
    """Quantization of the dense vectors for a storage; None for float32 only."""
    from qdrant_client import models

    if storage == "float32":
        return None
    if storage == "int8":
        return models.ScalarQuantization(
            scalar=models.ScalarQuantizationConfig(
                type=models.ScalarType.INT8,
                quantile=INT8_QUANTILE,
                memory=models.Memory.PINNED,
            )
        )
    if storage == "binary":
        return models.BinaryQuantization(
            binary=models.BinaryQuantizationConfig(
                encoding=models.BinaryQuantizationEncoding.ONE_BIT,
                memory=models.Memory.PINNED,
            )
        )
    raise ValueError(f"unknown storage {storage}")


def create_collection(
    client: Any, name: str, dense: bool, bm25_option: str | None, storage: str = "float32"
) -> None:
    from qdrant_client import models

    if bm25_option is not None and bm25_option not in bm25.OPTIONS:
        raise ValueError("unknown BM25 option: " + bm25_option)
    vectors: dict[str, Any] = {}
    if dense:
        vectors[DENSE] = models.VectorParams(
            size=EMBEDDING_DIM,
            distance=models.Distance.COSINE,
            datatype=models.Datatype.FLOAT32,
            memory=models.Memory.COLD,
        )
    sparse = None
    if bm25_option == "sparse":
        sparse = {SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)}
    client.create_collection(
        name,
        vectors_config=vectors,
        sparse_vectors_config=sparse,
        hnsw_config=models.HnswConfigDiff(m=HNSW_M, ef_construct=HNSW_EF_CONSTRUCT),
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0),
        quantization_config=quantization_config(storage) if dense else None,
    )
    for field in KEYWORD_FIELDS:
        client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)
    for field in DATETIME_FIELDS:
        client.create_payload_index(name, field, models.PayloadSchemaType.DATETIME)
    if bm25_option == "fulltext":
        client.create_payload_index(name, TEXT_FIELD, bm25.text_index_params())


def alias_names(client: Any) -> dict[str, str]:
    """alias -> collection."""
    found = {}
    for alias in client.get_aliases().aliases:
        found[alias.alias_name] = alias.collection_name
    return found


def point_alias(client: Any, alias: str, collection: str) -> None:
    """Point alias to collection, replacing its previous target in the same request."""
    from qdrant_client import models

    operations: list[Any] = []
    if alias in alias_names(client):
        operations.append(
            models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias))
        )
    operations.append(
        models.CreateAliasOperation(
            create_alias=models.CreateAlias(collection_name=collection, alias_name=alias)
        )
    )
    client.update_collection_aliases(change_aliases_operations=operations)


def start_indexing(client: Any, name: str) -> None:
    from qdrant_client import models

    client.update_collection(
        name, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=INDEXING_THRESHOLD)
    )


def wait_until_green(client: Any, name: str, poll_seconds: float = 10.0) -> float:
    """Seconds spent until the optimizers are done."""
    from qdrant_client import models

    started = time.time()
    # A short pause lets the optimizers pick up the new configuration.
    time.sleep(poll_seconds)
    while True:
        info = client.get_collection(name)
        if info.status == models.CollectionStatus.GREEN:
            return time.time() - started
        time.sleep(poll_seconds)


def dense_query(
    client: Any, name: str, vector: list[float], limit: int, exact: bool = False
) -> Any:
    """HNSW search, or a full scan when exact is True."""
    from qdrant_client import models

    return client.query_points(
        name,
        query=vector,
        using=DENSE,
        limit=limit,
        with_payload=False,
        search_params=models.SearchParams(exact=exact),
    )


def bm25_request(option: str, text: str, sparse_model: Any = None) -> tuple[Any, str]:
    """(query, using) for the chosen BM25 option."""
    if option == "sparse":
        return bm25.sparse_query(sparse_model, text), SPARSE
    if option == "fulltext":
        return bm25.text_query(text), TEXT_FIELD
    raise ValueError("unknown BM25 option: " + option)


def bm25_search(
    client: Any, name: str, query: Any, using: str, limit: int, with_payload: Any = False
) -> Any:
    return client.query_points(
        name, query=query, using=using, limit=limit, with_payload=with_payload
    )


def hybrid_search(
    client: Any, name: str, vector: list[float], query: Any, using: str, limit: int
) -> Any:
    from qdrant_client import models

    return client.query_points(
        name,
        prefetch=[
            models.Prefetch(query=vector, using=DENSE, limit=PREFETCH_LIMIT),
            models.Prefetch(query=query, using=using, limit=PREFETCH_LIMIT),
        ],
        query=models.RrfQuery(rrf=models.Rrf(k=RRF_K)),
        limit=limit,
        with_payload=False,
    )
