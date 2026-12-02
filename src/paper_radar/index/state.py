"""State of a collection, kept in its Qdrant metadata.

The metadata records how the vectors were made (model, revision, text code, BM25 settings)
and synced_until, the largest papers.updated_at already applied. The daily task encodes
only with an encoder whose /health matches, and moves synced_until forward when a sync has
fully succeeded. A rebuild writes a new state from its export.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from paper_radar.embed import shards
from paper_radar.embed.export import DEFAULT_DIR, EXPORT_FILE
from paper_radar.embedding_model import identity

# Compared with the /health answer of the encoder service.
ENCODER_KEYS = ("model", "revision", "text_code_sha256", "dim")
REQUIRED_KEYS = (
    *ENCODER_KEYS,
    "bm25",
    "avg_len",
    "fastembed",
    "built_until",
    "synced_until",
    "previous_synced_until",
)
SRC_DIR = Path(__file__).resolve().parents[2]


def read(client: Any, collection: str) -> dict[str, Any]:
    return dict(client.get_collection(collection).config.metadata or {})


def write(client: Any, collection: str, values: dict[str, Any]) -> None:
    """Merge values into the metadata (Qdrant merges keys on update)."""
    client.update_collection(collection, metadata=values)


def initial_state(
    build: dict[str, Any], export: dict[str, Any], source: str = "base"
) -> dict[str, Any]:
    """State of a collection built from an export with vectors of the given model source,
    with the local code and packages."""
    if not export.get("last_updated_at"):
        raise ValueError("export.json has no last_updated_at")
    model, revision = identity(source)
    return {
        "model": model,
        "revision": revision,
        "text_code_sha256": shards.text_code_sha256(SRC_DIR),
        "dim": shards.EMBEDDING_DIM,
        "bm25": build["bm25"],
        "avg_len": build["avg_len"],
        "fastembed": version("fastembed"),
        "export_sha256": export["sha256"],
        # Papers not updated since this point still hold the vectors of the build.
        "built_until": export["last_updated_at"],
        "synced_until": export["last_updated_at"],
        "previous_synced_until": export["last_updated_at"],
    }


def problems(state: dict[str, Any], health: dict[str, Any]) -> list[str]:
    """Reasons not to write into the collection. Empty when encoder and code match it."""
    found = []
    for key in REQUIRED_KEYS:
        if key not in state:
            found.append(f"collection metadata has no {key}")
    if found:
        return found
    for key in ENCODER_KEYS:
        if health.get(key) != state[key]:
            found.append(f"encoder {key} differs from the collection")
    if shards.text_code_sha256(SRC_DIR) != state["text_code_sha256"]:
        found.append("local text code differs from the collection")
    if state["bm25"] != "sparse":
        found.append("the daily sync supports the sparse BM25 option only")
    if version("fastembed") != state["fastembed"]:
        found.append("installed fastembed differs from the collection")
    return found


def synced_until(state: dict[str, Any]) -> datetime:
    return datetime.fromisoformat(state["synced_until"])


def main(argv: list[str] | None = None) -> None:
    from paper_radar.config import load_settings
    from paper_radar.embed.export import CORPUS_FILE
    from paper_radar.index import store
    from paper_radar.index.build import corpus_avg_len

    parser = argparse.ArgumentParser(
        description="Write the initial state of a collection built before states existed."
    )
    parser.add_argument("--collection", default=store.COLLECTION)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--build-report", type=Path, default=Path("reports/indexing_build.json"))
    args = parser.parse_args(argv)

    client = store.connect(load_settings().qdrant_url)
    current = read(client, args.collection)
    if current:
        raise SystemExit(f"{args.collection} already has a state: {sorted(current)}")
    build = json.loads(args.build_report.read_text(encoding="utf-8"))
    export = json.loads((args.corpus_dir / EXPORT_FILE).read_text(encoding="utf-8"))
    points = client.count(args.collection, exact=True).count
    if points != export["rows"]:
        raise SystemExit(f"{points} points but the export has {export['rows']} rows")
    # Reports before phase 6 rounded avg_len to 3 decimals, while the vectors used the exact
    # value: measure it again on the export.
    exact = corpus_avg_len(args.corpus_dir / CORPUS_FILE, export["shards"])
    if abs(exact - build["avg_len"]) > 5e-4:
        raise SystemExit(f"avg_len {exact} does not match the build report {build['avg_len']}")
    values = initial_state({"bm25": build["bm25"], "avg_len": exact}, export)
    write(client, args.collection, values)
    print(json.dumps(read(client, args.collection), indent=2))


if __name__ == "__main__":
    main()
