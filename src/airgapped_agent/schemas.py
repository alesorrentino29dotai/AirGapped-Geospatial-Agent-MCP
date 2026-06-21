"""Strict Pydantic v2 contracts for the geospatial intelligence pipeline.

These models are the *single source of truth* for what flows between agents.
The Extractor coerces messy report text/JSON into :class:`GeoTelemetry`; the
Anomaly agent emits :class:`AnomalyFinding`; the graph aggregates both into an
:class:`IntelReport`. Validation here is intentionally aggressive: an
intelligence pipeline must fail loud on malformed coordinates, not silently
geolocate an asset into the ocean.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    field_validator,
    model_validator,
)


class TargetType(str, Enum):
    """Controlled vocabulary of observable asset classes."""

    NAVAL_VESSEL = "naval_vessel"
    SHIPPING_VESSEL = "shipping_vessel"
    MILITARY_GROUND = "military_ground"
    LOGISTICS = "logistics"
    AIRCRAFT = "aircraft"
    INFRASTRUCTURE = "infrastructure"
    UNKNOWN = "unknown"


class AnomalyType(str, Enum):
    """The three target intelligence anomalies this system is tuned to surface."""

    DARK_VESSEL_MOVEMENT = "dark_vessel_movement"
    TACTICAL_ASSET_CONCENTRATION = "tactical_asset_concentration"
    RAPID_INFRASTRUCTURE_SHIFT = "rapid_infrastructure_shift"


class Severity(str, Enum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class GeoTelemetry(BaseModel):
    """Normalized geospatial observation extracted from a raw report.

    This is the strict structure the Extractor agent must produce. Field names
    match the contract in the task spec: ``latitude``, ``longitude``,
    ``target_type``, ``timestamp``, ``asset_count``.
    """

    model_config = ConfigDict(extra="forbid", use_enum_values=True)

    latitude: float = Field(..., ge=-90.0, le=90.0, description="Decimal degrees WGS84.")
    longitude: float = Field(..., ge=-180.0, le=180.0, description="Decimal degrees WGS84.")
    target_type: TargetType = Field(..., description="Classified asset type.")
    timestamp: datetime = Field(..., description="UTC observation time (tz-aware).")
    asset_count: NonNegativeInt = Field(..., description="Number of assets observed at the fix.")

    # --- Optional enrichment used by the anomaly stage ---
    region: Optional[str] = Field(None, description="Named AO / restricted zone, if known.")
    ais_active: Optional[bool] = Field(
        None,
        description="Whether AIS transponder telemetry is present for the vessel. "
        "None when not applicable (non-vessel assets).",
    )
    source_report_id: Optional[str] = Field(None, description="Provenance handle.")

    @field_validator("timestamp")
    @classmethod
    def _ensure_utc(cls, v: datetime) -> datetime:
        """Force every timestamp to a tz-aware UTC value for stable vector keys."""
        if v.tzinfo is None:
            return v.replace(tzinfo=timezone.utc)
        return v.astimezone(timezone.utc)

    @field_validator("latitude", "longitude")
    @classmethod
    def _reject_nan(cls, v: float) -> float:
        if math.isnan(v) or math.isinf(v):
            raise ValueError("coordinate must be a finite number")
        return v

    def to_feature_vector(self) -> list[float]:
        """Project the observation into the fixed-width feature space used as a
        Qdrant embedding.

        The encoding is deliberately deterministic and explainable (no opaque
        neural embedding): every dimension is human-auditable, which matters for
        defensible intelligence findings.

        Dimensions (size == ``QDRANT_VECTOR_SIZE`` == 8):
            0: sin(lat)      3: cos(lon)        6: log1p(asset_count)
            1: cos(lat)      4: target ordinal  7: ais_active flag (-1/0/1)
            2: sin(lon)      5: hour-of-day/24
        """
        lat_r = math.radians(self.latitude)
        lon_r = math.radians(self.longitude)
        target_ord = list(TargetType).index(TargetType(self.target_type)) / len(TargetType)
        hour_frac = self.timestamp.hour / 24.0
        ais = 0.0 if self.ais_active is None else (1.0 if self.ais_active else -1.0)
        return [
            math.sin(lat_r),
            math.cos(lat_r),
            math.sin(lon_r),
            math.cos(lon_r),
            target_ord,
            hour_frac,
            math.log1p(float(self.asset_count)),
            ais,
        ]


class BaselineRecord(BaseModel):
    """A historical observation persisted in Qdrant as a comparison baseline."""

    model_config = ConfigDict(extra="forbid", use_enum_values=True)

    id: str
    telemetry: GeoTelemetry
    note: Optional[str] = None


class AnomalyFinding(BaseModel):
    """A single anomaly verdict emitted by the Anomaly agent."""

    model_config = ConfigDict(use_enum_values=True)

    anomaly_type: AnomalyType
    severity: Severity
    confidence: float = Field(..., ge=0.0, le=1.0)
    rationale: str = Field(..., min_length=1)
    nearest_distance: Optional[float] = Field(
        None, ge=0.0, description="Cosine distance to nearest historical baseline."
    )
    zscore: Optional[float] = Field(None, description="Asset-count z-score vs. local baselines.")


class IntelReport(BaseModel):
    """Final, serializable product of one pipeline run over one raw report."""

    model_config = ConfigDict(use_enum_values=True)

    report_id: str
    telemetry: GeoTelemetry
    findings: list[AnomalyFinding] = Field(default_factory=list)
    anomalous: bool = False
    errors: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _sync_anomalous_flag(self) -> "IntelReport":
        self.anomalous = len(self.findings) > 0
        return self
