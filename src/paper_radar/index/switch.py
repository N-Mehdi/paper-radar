"""Move the alias of the searches to a rebuilt collection, once its checks pass.

Conditions, all required:

- the collection exists, is green, and is not itself an alias;
- its metadata holds a full state, made with a known model source;
- the encoder service matches that state (model, revision, text code, dimension), as the
  daily sync requires (paper_radar.index.state.problems);
- the checks report of this collection found every corpus paper and no other;
- the CPU against GPU report passed, with the model of the collection.

The alias is moved in one request; the collection it pointed to is kept.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from paper_radar.embed import consistency
from paper_radar.embedding_model import source_of
from paper_radar.index import checks, state, store

REPORT = Path("reports/index_switch.json")


def problems(
    client: Any,
    collection: str,
    health: dict[str, Any],
    check_report: dict[str, Any],
    consistency_report: dict[str, Any],
) -> list[str]:
    """Reasons not to move the alias. Empty when every condition holds."""
    from qdrant_client import models

    found = []
    if collection in store.alias_names(client):
        return [f"{collection} is an alias"]
    if not client.collection_exists(collection):
        return [f"{collection} does not exist"]
    if client.get_collection(collection).status != models.CollectionStatus.GREEN:
        found.append(f"{collection} is not green")
    current = state.read(client, collection)
    model = (current.get("model"), current.get("revision"))
    if source_of(*model) is None:
        found.append(f"{collection} was not built with a known model")
    found.extend(state.problems(current, health))
    if check_report.get("collection") != collection:
        found.append("the checks report is about another collection")
    elif not check_report.get("ids", {}).get("passed"):
        found.append("the id check of the collection failed")
    if (consistency_report.get("model"), consistency_report.get("revision")) != model:
        found.append("the CPU against GPU report is about another model")
    elif not consistency_report.get("passed"):
        found.append("the CPU against GPU check failed")
    return found


def main(argv: list[str] | None = None) -> None:
    from paper_radar.config import load_settings
    from paper_radar.encoder_client import EncoderClient

    parser = argparse.ArgumentParser(description="Move the search alias to a collection.")
    parser.add_argument("--collection", required=True)
    parser.add_argument("--alias", default=store.COLLECTION)
    parser.add_argument("--checks-report", type=Path, default=checks.REPORT)
    parser.add_argument("--consistency-report", type=Path, default=consistency.REPORT)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args(argv)

    settings = load_settings()
    client = store.connect(settings.qdrant_url)
    encoder = EncoderClient(settings.encoder_url)
    try:
        health = encoder.health()
    finally:
        encoder.close()
    check_report = json.loads(args.checks_report.read_text(encoding="utf-8"))
    consistency_report = json.loads(args.consistency_report.read_text(encoding="utf-8"))
    found = problems(client, args.collection, health, check_report, consistency_report)
    before = store.alias_names(client).get(args.alias)
    if found:
        raise SystemExit("alias not moved: " + "; ".join(found))
    store.point_alias(client, args.alias, args.collection)
    report = {
        "alias": args.alias,
        "before": before,
        "after": store.alias_names(client).get(args.alias),
        "health": {"model": health["model"], "revision": health["revision"]},
        "points": client.count(args.alias, exact=True).count,
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
