"""Daily sync of a collection with papers_latest, then checks.

sync: every paper with a row updated after synced_until (collection metadata) and up to the
largest updated_at at the start is applied:

- in papers_latest with a new text (text_sha256 differs or is missing): dense vector from the
  encoder service, BM25 sparse vector from fastembed, full payload;
- in papers_latest with the same text: payload only;
- not in papers_latest (deleted): the point is removed.

Papers are taken by load: every row of one load_postgres run has the same updated_at (the
transaction time), and a paper belongs to the load of its latest row. Writes wait for Qdrant,
and synced_until moves to a load's time once all its papers are written, so a failed or
repeated run starts again from the first load not fully applied, with the same result.

check: exact point count equal to papers_latest, every paper of the last sync present with
its version (or absent if deleted), unit vectors, and a probe: a few papers still holding the
Kaggle vectors are encoded again by the service and by the local fastembed, and must match
(cosine at least 0.999, identical sparse vectors).
"""

from __future__ import annotations

import hashlib
import time
from datetime import datetime
from typing import Any

import numpy as np

from paper_radar.embed.shards import NORM_TOLERANCE
from paper_radar.index import bm25, state, store
from paper_radar.text.normalize import document_text

BATCH = 256
PROBE_SIZE = 8
COSINE_FLOOR = 0.999
RETRIEVAL_SAMPLE = 20
TOP_K = 10
LATEST_COLUMNS = (
    "arxiv_id",
    "version",
    "title",
    "abstract",
    "primary_category",
    "categories",
    "first_submitted_at",
    "update_date",
)
_COLUMNS_SQL = ", ".join(LATEST_COLUMNS)
UPPER_SQL = "SELECT max(updated_at) FROM papers"
CHANGED_SQL = (
    "SELECT DISTINCT arxiv_id FROM papers"
    " WHERE updated_at > %s AND updated_at <= %s ORDER BY arxiv_id"
)
# Each paper with the time of its latest row, grouped by that time (one group per load).
LOADS_SQL = (
    "SELECT arxiv_id, max(updated_at) AS loaded_at FROM papers"
    " WHERE updated_at > %s AND updated_at <= %s"
    " GROUP BY arxiv_id ORDER BY loaded_at, arxiv_id"
)
LATEST_SQL = f"SELECT {_COLUMNS_SQL} FROM papers_latest WHERE arxiv_id = ANY(%s)"  # noqa: S608
COUNT_SQL = "SELECT count(*) FROM papers_latest"
# Papers untouched since the build still hold the Kaggle vectors. md5 gives a seeded order.
PROBE_SQL = (
    f"SELECT {_COLUMNS_SQL} FROM papers_latest"  # noqa: S608, constant column names
    " WHERE updated_at <= %s ORDER BY md5(arxiv_id || %s) LIMIT %s"
)


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def row_text(row: dict[str, Any]) -> str:
    return document_text(row["title"], row["abstract"])


def point_payload(row: dict[str, Any], text: str) -> dict[str, Any]:
    values = store.payload(row)
    values["text_sha256"] = text_sha256(text)
    return values


def fetch_latest(conn: Any, ids: list[str]) -> dict[str, dict[str, Any]]:
    rows = {}
    for record in conn.execute(LATEST_SQL, (ids,)):
        row = dict(zip(LATEST_COLUMNS, record, strict=True))
        rows[row["arxiv_id"]] = row
    return rows


def changed_ids(conn: Any, after: datetime, until: datetime) -> list[str]:
    ids = []
    for (arxiv_id,) in conn.execute(CHANGED_SQL, (after, until)):
        ids.append(arxiv_id)
    return ids


def changes_by_load(
    conn: Any, after: datetime, until: datetime
) -> list[tuple[datetime, list[str]]]:
    """(load time, arxiv ids) in time order, each paper under the time of its latest row."""
    loads: list[tuple[datetime, list[str]]] = []
    for arxiv_id, loaded_at in conn.execute(LOADS_SQL, (after, until)):
        if not loads or loads[-1][0] != loaded_at:
            loads.append((loaded_at, []))
        loads[-1][1].append(arxiv_id)
    return loads


def stored_points(
    client: Any, collection: str, ids: list[str], with_vectors: Any = False
) -> dict[str, Any]:
    """arxiv_id -> stored point, for the ids that have one."""
    point_ids = []
    for arxiv_id in ids:
        point_ids.append(store.point_id(arxiv_id))
    found = {}
    for point in client.retrieve(
        collection,
        point_ids,
        with_payload=["arxiv_id", "version", "text_sha256"],
        with_vectors=with_vectors,
    ):
        found[point.payload["arxiv_id"]] = point
    return found


def plan(
    ids: list[str], latest: dict[str, dict[str, Any]], stored_hash: dict[str, str | None]
) -> dict[str, list[Any]]:
    """encode: (row, text) to encode; payload: (row, text) with an unchanged text;
    delete: arxiv ids no longer in papers_latest."""
    actions: dict[str, list[Any]] = {"encode": [], "payload": [], "delete": []}
    for arxiv_id in ids:
        row = latest.get(arxiv_id)
        if row is None:
            actions["delete"].append(arxiv_id)
            continue
        text = row_text(row)
        if stored_hash.get(arxiv_id) == text_sha256(text):
            actions["payload"].append((row, text))
        else:
            actions["encode"].append((row, text))
    return actions


def apply(
    client: Any, collection: str, actions: dict[str, list[Any]], encoder: Any, sparse_model: Any
) -> None:
    from qdrant_client import models

    if actions["encode"]:
        texts = []
        for _, text in actions["encode"]:
            texts.append(text)
        dense = encoder.embed(texts, "document")
        sparse = bm25.sparse_documents(sparse_model, texts)
        points = []
        for position, (row, text) in enumerate(actions["encode"]):
            points.append(
                models.PointStruct(
                    id=store.point_id(row["arxiv_id"]),
                    vector={store.DENSE: dense[position].tolist(), store.SPARSE: sparse[position]},
                    payload=point_payload(row, text),
                )
            )
        client.upsert(collection, points, wait=True)
    if actions["payload"]:
        operations = []
        for row, text in actions["payload"]:
            operations.append(
                models.OverwritePayloadOperation(
                    overwrite_payload=models.SetPayload(
                        payload=point_payload(row, text), points=[store.point_id(row["arxiv_id"])]
                    )
                )
            )
        client.batch_update_points(collection, operations, wait=True)
    if actions["delete"]:
        point_ids = []
        for arxiv_id in actions["delete"]:
            point_ids.append(store.point_id(arxiv_id))
        client.delete(collection, models.PointIdsList(points=point_ids), wait=True)


def sync(
    conn: Any, client: Any, collection: str, encoder: Any, sparse_model: Any
) -> dict[str, Any]:
    started = time.time()
    current = state.read(client, collection)
    after = state.synced_until(current)
    until = conn.execute(UPPER_SQL).fetchone()[0]
    counts = {"papers": 0, "encode": 0, "payload": 0, "delete": 0, "loads": 0}
    # The check covers everything since the end of the last complete sync, so a run that
    # resumes after a failure keeps the start of the failed one.
    if not current.get("sync_in_progress"):
        state.write(
            client,
            collection,
            {"previous_synced_until": current["synced_until"], "sync_in_progress": True},
        )
    if until is None or until <= after:
        state.write(client, collection, {"sync_in_progress": False})
        return {"synced_until": current["synced_until"], "counts": counts, "seconds": 0.0}
    for loaded_at, ids in changes_by_load(conn, after, until):
        for start in range(0, len(ids), BATCH):
            part = ids[start : start + BATCH]
            stored_hash = {}
            for arxiv_id, point in stored_points(client, collection, part).items():
                stored_hash[arxiv_id] = point.payload.get("text_sha256")
            actions = plan(part, fetch_latest(conn, part), stored_hash)
            apply(client, collection, actions, encoder, sparse_model)
            counts["papers"] += len(part)
            for name in ("encode", "payload", "delete"):
                counts[name] += len(actions[name])
        counts["loads"] += 1
        state.write(client, collection, {"synced_until": loaded_at.isoformat()})
    seconds = round(time.time() - started, 1)
    finished_at = datetime.now().astimezone().isoformat()
    state.write(
        client,
        collection,
        {
            "sync_in_progress": False,
            "last_sync": {"counts": counts, "seconds": seconds, "finished_at": finished_at},
        },
    )
    return {"synced_until": until.isoformat(), "counts": counts, "seconds": seconds}


def sparse_equal(first: Any, second: Any) -> bool:
    if sorted(first.indices) != sorted(second.indices):
        return False
    left = dict(zip(first.indices, first.values, strict=True))
    right = dict(zip(second.indices, second.values, strict=True))
    for index, value in left.items():
        if abs(value - right[index]) > 1e-6 * max(1.0, abs(value)):
            return False
    return True


def probe(
    conn: Any, client: Any, collection: str, encoder: Any, sparse_model: Any, seed: str
) -> dict[str, Any]:
    """Encode again a few papers that still hold their build vectors and compare."""
    current = state.read(client, collection)
    built_until = datetime.fromisoformat(current["built_until"])
    rows = []
    for record in conn.execute(PROBE_SQL, (built_until, seed, PROBE_SIZE * 4)):
        rows.append(dict(zip(LATEST_COLUMNS, record, strict=True)))
    ids = []
    for row in rows:
        ids.append(row["arxiv_id"])
    points = stored_points(client, collection, ids, with_vectors=[store.DENSE, store.SPARSE])
    picked = []
    for row in rows:
        point = points.get(row["arxiv_id"])
        if point is not None and point.payload.get("text_sha256") is None:
            picked.append((row, point))
        if len(picked) == PROBE_SIZE:
            break
    if not picked:
        return {"papers": 0, "cosine_min": None, "sparse_equal": None}
    texts = []
    for row, _ in picked:
        texts.append(row_text(row))
    dense = encoder.embed(texts, "document")
    sparse = bm25.sparse_documents(sparse_model, texts)
    cosines = []
    equal = 0
    for position, (_, point) in enumerate(picked):
        stored = np.asarray(point.vector[store.DENSE], dtype=np.float32)
        cosines.append(float(np.dot(stored, dense[position])))
        if sparse_equal(point.vector[store.SPARSE], sparse[position]):
            equal += 1
    return {"papers": len(picked), "cosine_min": min(cosines), "sparse_equal": equal}


def self_retrieval(client: Any, collection: str, encoder: Any, rows: list[dict[str, Any]]) -> Any:
    """Share of the given papers found in the dense top 10 for their own title."""
    if not rows:
        return None
    titles = []
    for row in rows:
        titles.append(row["title"])
    vectors = encoder.embed(titles, "query")
    found = 0
    for position, row in enumerate(rows):
        hits = store.dense_query(client, collection, vectors[position].tolist(), TOP_K)
        for hit in hits.points:
            if str(hit.id) == store.point_id(row["arxiv_id"]):
                found += 1
                break
    return round(found / len(rows), 4)


def check(
    conn: Any, client: Any, collection: str, encoder: Any, sparse_model: Any, seed: str
) -> dict[str, Any]:
    """Checks after a sync. problems is empty when everything holds."""
    problems = []
    current = state.read(client, collection)
    points = client.count(collection, exact=True).count
    expected = conn.execute(COUNT_SQL).fetchone()[0]
    if points != expected:
        problems.append(f"{points} points but papers_latest has {expected} rows")
    after = datetime.fromisoformat(current["previous_synced_until"])
    until = state.synced_until(current)
    ids = changed_ids(conn, after, until)
    present = 0
    removed = 0
    encoded_rows = []
    for start in range(0, len(ids), BATCH):
        part = ids[start : start + BATCH]
        latest = fetch_latest(conn, part)
        stored = stored_points(client, collection, part, with_vectors=[store.DENSE])
        for arxiv_id in part:
            row = latest.get(arxiv_id)
            point = stored.get(arxiv_id)
            if row is None:
                if point is not None:
                    problems.append(f"{arxiv_id} is deleted but still indexed")
                else:
                    removed += 1
                continue
            if point is None:
                problems.append(f"{arxiv_id} is missing")
                continue
            if point.payload.get("version") != row["version"]:
                problems.append(f"{arxiv_id} has version {point.payload.get('version')}")
            norm = float(np.linalg.norm(point.vector[store.DENSE]))
            if abs(norm - 1.0) > NORM_TOLERANCE:
                problems.append(f"{arxiv_id} has a dense norm of {norm:.4f}")
            if point.payload.get("text_sha256") == text_sha256(row_text(row)):
                present += 1
                if len(encoded_rows) < RETRIEVAL_SAMPLE:
                    encoded_rows.append(row)
            else:
                problems.append(f"{arxiv_id} has a stale text_sha256")
    probed = probe(conn, client, collection, encoder, sparse_model, seed)
    if probed["papers"] and probed["cosine_min"] < COSINE_FLOOR:
        problems.append(f"probe cosine {probed['cosine_min']:.6f} below {COSINE_FLOOR}")
    if probed["papers"] and probed["sparse_equal"] != probed["papers"]:
        problems.append("probe sparse vectors differ from the stored ones")
    return {
        "points": points,
        "papers_latest": expected,
        "checked": len(ids),
        "present": present,
        "removed": removed,
        "probe": probed,
        "self_retrieval_hit_at_10": self_retrieval(client, collection, encoder, encoded_rows),
        "problems": problems,
    }
