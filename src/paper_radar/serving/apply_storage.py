"""Apply the vector storage of production to an existing collection, in place.

Sets the quantization of the dense vectors (paper_radar.index.store.quantization_config of
paper_radar.serving.production.STORAGE) on the collection behind the search alias, or on a
named one, waits for the optimizers, and records the configuration and the disk use before
and after. The alias is not touched.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from paper_radar.index import latency, store
from paper_radar.serving import production, qdrant_grid

REPORT = Path("reports/serving_storage.json")


def quantization(info: Any) -> Any:
    config = info.config.quantization_config
    if config is None:
        return None
    return config.model_dump(mode="json", exclude_none=True)


def snapshot(client: Any, name: str) -> dict[str, Any]:
    info = client.get_collection(name)
    return {
        "points": info.points_count,
        "segments": info.segments_count,
        "status": str(info.status),
        "quantization": quantization(info),
        "disk_bytes": latency.storage_bytes(name),
    }


def main(argv: list[str] | None = None) -> None:
    from qdrant_client import models

    from paper_radar.config import load_settings

    parser = argparse.ArgumentParser(description="Apply the production storage in place.")
    parser.add_argument("--collection", default=None, help="default: behind the search alias")
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args(argv)

    client = store.connect(load_settings().qdrant_url, timeout=600)
    aliases = store.alias_names(client)
    name = args.collection or aliases[store.COLLECTION]
    if name in aliases:
        raise SystemExit(f"{name} is an alias; name the collection")
    before = snapshot(client, name)
    print("before", json.dumps(before), flush=True)
    config = store.quantization_config(production.STORAGE)
    if config is None:
        config = models.Disabled.DISABLED
    started = time.time()
    client.update_collection(name, quantization_config=config)
    seconds = store.wait_until_green(client, name)
    after = snapshot(client, name)
    print("after", json.dumps(after), flush=True)
    report = {
        "collection": name,
        "alias": store.COLLECTION,
        "collection_behind_alias": store.alias_names(client).get(store.COLLECTION),
        "storage": production.STORAGE,
        "search": {
            "hnsw_ef": production.SEARCH.hnsw_ef,
            "oversampling": production.SEARCH.oversampling,
        },
        "quantized_in_ram_bytes": qdrant_grid.RAM_BYTES[production.STORAGE] * after["points"]
        if production.STORAGE != "float32"
        else 0,
        "seconds": round(time.time() - started, 1),
        "optimizer_seconds": round(seconds, 1),
        "before": before,
        "after": after,
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"seconds": report["seconds"]}))


if __name__ == "__main__":
    main()
