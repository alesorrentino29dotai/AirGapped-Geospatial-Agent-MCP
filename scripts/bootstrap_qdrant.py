"""Seed Qdrant with historical baseline observations.

Run once after the stack is up (``make seed``). Reads every JSON file under
``data/baselines`` — each a list of GeoTelemetry-shaped records — validates them,
and upserts them as cosine-distance baseline points. Idempotent: re-running
overwrites by stable id.

In a real deployment these baselines are derived from months of vetted
historical collection; here we ship a representative seed so the anomaly
detectors have something to compare against out of the box.
"""

from __future__ import annotations

import json
from pathlib import Path

from airgapped_agent.config import get_settings
from airgapped_agent.logging_setup import get_logger
from airgapped_agent.schemas import BaselineRecord, GeoTelemetry
from airgapped_agent.vectorstore import BaselineStore

log = get_logger("bootstrap_qdrant")


def load_baseline_files(baselines_dir: Path) -> list[BaselineRecord]:
    records: list[BaselineRecord] = []
    for path in sorted(baselines_dir.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        items = raw if isinstance(raw, list) else [raw]
        for i, item in enumerate(items):
            telemetry = GeoTelemetry.model_validate(item)
            records.append(
                BaselineRecord(
                    id=f"{path.stem}-{i:04d}",
                    telemetry=telemetry,
                    note=f"seed:{path.name}",
                )
            )
    return records


def main() -> None:
    settings = get_settings()
    baselines_dir = Path(settings.mcp_data_root) / "baselines"
    store = BaselineStore()
    store.ensure_collection()

    records = load_baseline_files(baselines_dir)
    for rec in records:
        store.upsert_baseline(rec)

    log.info("bootstrap.done", seeded=len(records), total_in_store=store.count())
    print(f"Seeded {len(records)} baselines. Collection now holds {store.count()} points.")


if __name__ == "__main__":
    main()
