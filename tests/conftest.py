"""Shared fixtures and in-memory fakes.

The whole suite runs OFFLINE: no GPU, no vLLM, no Qdrant container. The LLM and
vector store are replaced with deterministic fakes so CI (and an air-gapped
build host) can validate logic without the heavy runtime.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Type, TypeVar

import pytest
from pydantic import BaseModel

from airgapped_agent.schemas import (
    AnomalyType,
    BaselineRecord,
    GeoTelemetry,
    TargetType,
)
from airgapped_agent.vectorstore import BaselineStore, Neighbor

T = TypeVar("T", bound=BaseModel)


# --------------------------------------------------------------------------- #
# Fake LLM — returns a scripted GeoTelemetry, or raises to exercise retries.
# --------------------------------------------------------------------------- #
class FakeLLM:
    """Stand-in for LocalLLM.

    Pass ``script`` as a list of either GeoTelemetry instances or Exceptions;
    each call to ``complete_json`` pops the next entry. This lets a test drive
    the cyclic retry edge deterministically.
    """

    def __init__(self, script: list) -> None:
        self._script = list(script)
        self.calls = 0

    def complete_json(self, *, system: str, user: str, schema: Type[T]) -> T:  # noqa: ARG002
        self.calls += 1
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def health(self) -> bool:
        return True


# --------------------------------------------------------------------------- #
# Fake vector store — in-memory cosine search over BaselineRecords.
# --------------------------------------------------------------------------- #
class FakeStore(BaselineStore):
    """In-memory BaselineStore that never touches Qdrant."""

    def __init__(self, baselines: list[BaselineRecord] | None = None) -> None:
        # Intentionally do NOT call super().__init__ (no Qdrant connection).
        self._records = list(baselines or [])

    def ensure_collection(self) -> None:  # noqa: D401
        return None

    def upsert_baseline(self, record: BaselineRecord) -> None:
        self._records.append(record)

    def count(self) -> int:
        return len(self._records)

    def nearest(self, telemetry: GeoTelemetry, limit: int = 5) -> list[Neighbor]:
        q = telemetry.to_feature_vector()
        scored: list[tuple[float, BaselineRecord]] = []
        for rec in self._records:
            scored.append((_cosine_distance(q, rec.telemetry.to_feature_vector()), rec))
        scored.sort(key=lambda x: x[0])
        return [
            Neighbor(id=rec.id, distance=dist, telemetry=rec.telemetry, note=rec.note)
            for dist, rec in scored[:limit]
        ]


def _cosine_distance(a: list[float], b: list[float]) -> float:
    import math

    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1e-9
    nb = math.sqrt(sum(y * y for y in b)) or 1e-9
    return 1.0 - (dot / (na * nb))


# --------------------------------------------------------------------------- #
# Telemetry factories
# --------------------------------------------------------------------------- #
def make_telemetry(**overrides) -> GeoTelemetry:
    base = dict(
        latitude=36.14,
        longitude=18.99,
        target_type=TargetType.SHIPPING_VESSEL,
        timestamp=datetime(2026, 6, 17, 3, 12, tzinfo=timezone.utc),
        asset_count=1,
        region="NORTHERN_APPROACHES",
        ais_active=True,
    )
    base.update(overrides)
    return GeoTelemetry(**base)


@pytest.fixture
def dark_vessel_telemetry() -> GeoTelemetry:
    return make_telemetry(ais_active=False, latitude=55.0, longitude=120.0, region=None)


@pytest.fixture
def baseline_records() -> list[BaselineRecord]:
    recs = []
    # A cluster of nominal military_ground baselines for the concentration test.
    for i, count in enumerate((5, 4, 6, 5)):
        recs.append(
            BaselineRecord(
                id=f"mil-{i}",
                telemetry=make_telemetry(
                    target_type=TargetType.MILITARY_GROUND,
                    latitude=41.01 + i * 0.01,
                    longitude=28.97,
                    asset_count=count,
                    region="EASTERN_STAGING",
                    ais_active=None,
                ),
            )
        )
    return recs


@pytest.fixture
def anomaly_types() -> set[str]:
    return {a.value for a in AnomalyType}
