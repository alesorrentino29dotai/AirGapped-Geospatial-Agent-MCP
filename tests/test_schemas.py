"""Pydantic serialization & validation tests."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from airgapped_agent.schemas import (
    AnomalyFinding,
    AnomalyType,
    GeoTelemetry,
    IntelReport,
    Severity,
    TargetType,
)
from tests.conftest import make_telemetry


def test_geotelemetry_roundtrip_json():
    t = make_telemetry()
    dumped = t.model_dump_json()
    restored = GeoTelemetry.model_validate_json(dumped)
    assert restored.latitude == pytest.approx(t.latitude)
    assert restored.target_type == TargetType.SHIPPING_VESSEL.value
    assert restored.timestamp == t.timestamp


def test_timestamp_is_coerced_to_utc():
    # Naive timestamp must become tz-aware UTC.
    t = make_telemetry(timestamp=datetime(2026, 6, 17, 3, 12))
    assert t.timestamp.tzinfo == timezone.utc


def test_out_of_range_latitude_rejected():
    with pytest.raises(ValidationError):
        make_telemetry(latitude=91.0)


def test_negative_asset_count_rejected():
    with pytest.raises(ValidationError):
        make_telemetry(asset_count=-1)


def test_nan_coordinate_rejected():
    with pytest.raises(ValidationError):
        make_telemetry(longitude=float("nan"))


def test_extra_fields_forbidden():
    with pytest.raises(ValidationError):
        GeoTelemetry(
            latitude=0.0,
            longitude=0.0,
            target_type=TargetType.UNKNOWN,
            timestamp=datetime.now(timezone.utc),
            asset_count=1,
            bogus_field="x",
        )


def test_feature_vector_is_fixed_width_and_finite():
    vec = make_telemetry().to_feature_vector()
    assert len(vec) == 8
    assert all(isinstance(x, float) for x in vec)
    assert all(abs(x) < 1e6 for x in vec)


def test_intel_report_sets_anomalous_flag():
    finding = AnomalyFinding(
        anomaly_type=AnomalyType.DARK_VESSEL_MOVEMENT,
        severity=Severity.HIGH,
        confidence=0.9,
        rationale="dark vessel",
    )
    report = IntelReport(report_id="r1", telemetry=make_telemetry(), findings=[finding])
    assert report.anomalous is True

    clean = IntelReport(report_id="r2", telemetry=make_telemetry(), findings=[])
    assert clean.anomalous is False


def test_confidence_bounds_enforced():
    with pytest.raises(ValidationError):
        AnomalyFinding(
            anomaly_type=AnomalyType.DARK_VESSEL_MOVEMENT,
            severity=Severity.HIGH,
            confidence=1.5,
            rationale="x",
        )
