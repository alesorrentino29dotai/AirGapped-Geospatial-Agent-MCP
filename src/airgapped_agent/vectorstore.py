"""Local Qdrant vector store for historical baseline retrieval.

The Anomaly agent compares each fresh observation against the nearest historical
baselines stored here. Qdrant runs as a sibling container on the air-gapped
bridge network; no data ever leaves the host.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from .config import get_settings
from .logging_setup import get_logger
from .schemas import BaselineRecord, GeoTelemetry

log = get_logger(__name__)


@dataclass(frozen=True)
class Neighbor:
    """A retrieved baseline plus its cosine distance to the query."""

    id: str
    distance: float          # 0.0 == identical, larger == more novel
    telemetry: GeoTelemetry
    note: Optional[str] = None


class BaselineStore:
    """CRUD + similarity search over the ``geo_baselines`` collection."""

    def __init__(self, client: Optional[QdrantClient] = None) -> None:
        s = get_settings()
        self._collection = s.qdrant_collection
        self._vector_size = s.qdrant_vector_size
        self._client = client or QdrantClient(url=s.qdrant_url, timeout=30)

    # -- lifecycle -----------------------------------------------------------
    def ensure_collection(self) -> None:
        """Create the collection (cosine distance) if it does not yet exist."""
        if self._client.collection_exists(self._collection):
            return
        self._client.create_collection(
            collection_name=self._collection,
            vectors_config=qmodels.VectorParams(
                size=self._vector_size,
                distance=qmodels.Distance.COSINE,
            ),
        )
        log.info("qdrant.collection_created", name=self._collection, dim=self._vector_size)

    def upsert_baseline(self, record: BaselineRecord) -> None:
        """Persist a single historical observation as a baseline point."""
        self._client.upsert(
            collection_name=self._collection,
            points=[
                qmodels.PointStruct(
                    id=_stable_point_id(record.id),
                    vector=record.telemetry.to_feature_vector(),
                    payload={
                        "record_id": record.id,
                        "note": record.note,
                        **record.telemetry.model_dump(mode="json"),
                    },
                )
            ],
        )

    # -- query ---------------------------------------------------------------
    def nearest(self, telemetry: GeoTelemetry, limit: int = 5) -> list[Neighbor]:
        """Return up to ``limit`` nearest historical baselines, by cosine distance.

        Qdrant returns a similarity *score* for cosine in ``[-1, 1]`` (1 == same).
        We convert to a distance ``1 - score`` so callers reason in "how novel".
        """
        hits = self._client.search(
            collection_name=self._collection,
            query_vector=telemetry.to_feature_vector(),
            limit=limit,
            with_payload=True,
        )
        neighbors: list[Neighbor] = []
        for h in hits:
            payload = dict(h.payload or {})
            note = payload.pop("note", None)
            payload.pop("record_id", None)
            neighbors.append(
                Neighbor(
                    id=str(h.id),
                    distance=float(1.0 - h.score),
                    telemetry=GeoTelemetry.model_validate(payload),
                    note=note,
                )
            )
        return neighbors

    def count(self) -> int:
        return self._client.count(self._collection, exact=True).count


def _stable_point_id(record_id: str) -> int:
    """Deterministic 63-bit point id from a record string (idempotent upserts)."""
    import hashlib

    digest = hashlib.sha1(record_id.encode("utf-8")).hexdigest()
    return int(digest[:15], 16)
