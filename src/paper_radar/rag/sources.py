"""Papers given to the model: search results completed with their abstract.

The Qdrant payload has no abstract, so it is read from papers_latest in PostgreSQL.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any

from paper_radar.config import MissingSettingError

CONNECT_TIMEOUT_SECONDS = 5
DSN_VARIABLES = (
    ("host", "POSTGRES_HOST"),
    ("port", "POSTGRES_PORT"),
    ("dbname", "POSTGRES_DB"),
    ("user", "POSTGRES_USER"),
    ("password", "POSTGRES_PASSWORD"),
)


@dataclass(frozen=True)
class Source:
    arxiv_id: str
    title: str
    abstract: str


@dataclass(frozen=True)
class Filters:
    categories: tuple[str, ...] = ()
    date_from: date | None = None
    date_to: date | None = None


def database_dsn(environ: Mapping[str, str] | None = None) -> str:
    from psycopg.conninfo import make_conninfo

    if environ is None:
        environ = os.environ
    values: dict[str, Any] = {}
    missing = []
    for key, name in DSN_VARIABLES:
        value = environ.get(name, "").strip()
        if value:
            values[key] = value
        else:
            missing.append(name)
    if missing:
        raise MissingSettingError("missing environment variables: " + ", ".join(missing))
    return make_conninfo(connect_timeout=CONNECT_TIMEOUT_SECONDS, **values)


def one_line(text: str) -> str:
    return " ".join(text.split())


def read_papers(dsn: str, arxiv_ids: list[str]) -> list[Source]:
    """Title and abstract of the papers, in the given order. Deleted papers are left out."""
    import psycopg

    if not arxiv_ids:
        return []
    found = {}
    with psycopg.connect(dsn) as conn:
        rows = conn.execute(
            "SELECT arxiv_id, title, abstract FROM papers_latest WHERE arxiv_id = ANY(%s)",
            (arxiv_ids,),
        )
        for arxiv_id, title, abstract in rows:
            found[arxiv_id] = Source(arxiv_id, one_line(title), one_line(abstract))
    papers = []
    for arxiv_id in arxiv_ids:
        if arxiv_id in found:
            papers.append(found[arxiv_id])
    return papers
