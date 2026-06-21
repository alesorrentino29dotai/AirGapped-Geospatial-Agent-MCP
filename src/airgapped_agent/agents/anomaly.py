"""Anomaly agent.

Compares validated telemetry against historical baselines in Qdrant and applies
three deterministic, auditable detectors. Determinism matters: an intelligence
finding must be reproducible and explainable, so the heavy lifting is statistics
over the local vector store, not an opaque model judgement. The LLM is used only
to phrase a human-readable rationale (optional, behind the same air gap).
"""

from __future__ import annotations

import statistics
from typing import Optional

from ..config import get_settings
from ..graph.state import GraphState
from ..logging_setup import get_logger
from ..schemas import AnomalyFinding, AnomalyType, GeoTelemetry, Severity, TargetType
from ..vectorstore import BaselineStore, Neighbor

log = get_logger(__name__)

_VESSEL_TYPES = {TargetType.NAVAL_VESSEL.value, TargetType.SHIPPING_VESSEL.value}
_TACTICAL_TYPES = {TargetType.MILITARY_GROUND.value, TargetType.LOGISTICS.value}


class AnomalyAgent:
    """LangGraph node: GeoTelemetry -> list[AnomalyFinding]."""

    def __init__(self, store: Optional[BaselineStore] = None) -> None:
        self._store = store or BaselineStore()
        s = get_settings()
        self._distance_threshold = s.anomaly_distance_threshold
        self._concentration_z = s.concentration_zscore

    def __call__(self, state: GraphState) -> dict:
        telemetry = state.get("telemetry")
        if telemetry is None:
            # Extractor exhausted retries; nothing to score.
            return {"findings": []}

        neighbors = self._store.nearest(telemetry, limit=8)
        findings: list[AnomalyFinding] = []

        for detector in (
            self._detect_dark_vessel,
            self._detect_concentration,
            self._detect_infrastructure_shift,
        ):
            finding = detector(telemetry, neighbors)
            if finding is not None:
                findings.append(finding)

        log.info(
            "anomaly.done",
            report_id=telemetry.source_report_id,
            neighbors=len(neighbors),
            findings=[f.anomaly_type for f in findings],
        )
        return {"findings": findings}

    # ------------------------------------------------------------------ #
    # Detector 1: Dark Vessel Movement
    # ------------------------------------------------------------------ #
    def _detect_dark_vessel(
        self, t: GeoTelemetry, neighbors: list[Neighbor]
    ) -> Optional[AnomalyFinding]:
        """Shipping/naval asset moving with AIS disabled or spoofed.

        Trigger: vessel-class target with ais_active explicitly False. Severity is
        escalated when the fix is also spatially novel vs. historical traffic
        (i.e. it is dark *and* off the known shipping lanes).
        """
        if t.target_type not in _VESSEL_TYPES or t.ais_active is not False:
            return None

        nearest = neighbors[0].distance if neighbors else 1.0
        novel = nearest >= self._distance_threshold
        severity = Severity.CRITICAL if novel else Severity.HIGH
        confidence = 0.95 if novel else 0.8
        rationale = (
            f"Vessel-class asset ({t.target_type}) reported with AIS disabled/spoofed "
            f"at {t.latitude:.4f},{t.longitude:.4f}. "
            + (
                f"Position is off known traffic (nearest baseline distance {nearest:.3f} "
                f">= {self._distance_threshold})."
                if novel
                else f"Position consistent with known traffic (distance {nearest:.3f})."
            )
        )
        return AnomalyFinding(
            anomaly_type=AnomalyType.DARK_VESSEL_MOVEMENT,
            severity=severity,
            confidence=confidence,
            rationale=rationale,
            nearest_distance=nearest,
        )

    # ------------------------------------------------------------------ #
    # Detector 2: Tactical Asset Concentration
    # ------------------------------------------------------------------ #
    def _detect_concentration(
        self, t: GeoTelemetry, neighbors: list[Neighbor]
    ) -> Optional[AnomalyFinding]:
        """Spike in military/logistics asset_count vs. historical local baselines.

        Trigger: tactical-class target whose asset_count is a > Nσ outlier against
        the asset_count distribution of its nearest historical neighbours.
        """
        if t.target_type not in _TACTICAL_TYPES:
            return None

        counts = [n.telemetry.asset_count for n in neighbors if n.telemetry.asset_count is not None]
        if len(counts) < 3:
            return None  # insufficient baseline to claim a spike

        mean = statistics.fmean(counts)
        stdev = statistics.pstdev(counts)
        if stdev == 0:
            # Degenerate baseline: flag only on a hard doubling.
            if t.asset_count <= max(counts):
                return None
            z = float("inf")
        else:
            z = (t.asset_count - mean) / stdev

        if z < self._concentration_z:
            return None

        severity = Severity.CRITICAL if z >= self._concentration_z * 1.6 else Severity.HIGH
        return AnomalyFinding(
            anomaly_type=AnomalyType.TACTICAL_ASSET_CONCENTRATION,
            severity=severity,
            confidence=min(0.99, 0.6 + 0.1 * z),
            rationale=(
                f"{t.target_type} concentration of {t.asset_count} assets at "
                f"{t.region or f'{t.latitude:.3f},{t.longitude:.3f}'} is a {z:.1f}σ spike "
                f"over local baseline mean {mean:.1f} (n={len(counts)})."
            ),
            zscore=z,
        )

    # ------------------------------------------------------------------ #
    # Detector 3: Rapid Infrastructure Shift
    # ------------------------------------------------------------------ #
    def _detect_infrastructure_shift(
        self, t: GeoTelemetry, neighbors: list[Neighbor]
    ) -> Optional[AnomalyFinding]:
        """New structure-like feature appearing in a restricted/sensitive zone.

        Trigger: infrastructure-class target that is spatially novel (no close
        historical baseline). Escalated when the observation carries a named
        restricted region.
        """
        if t.target_type != TargetType.INFRASTRUCTURE.value:
            return None

        nearest = neighbors[0].distance if neighbors else 1.0
        if nearest < self._distance_threshold:
            return None  # matches an existing known structure -> not new

        in_restricted = bool(t.region)
        severity = Severity.CRITICAL if in_restricted else Severity.MEDIUM
        return AnomalyFinding(
            anomaly_type=AnomalyType.RAPID_INFRASTRUCTURE_SHIFT,
            severity=severity,
            confidence=0.9 if in_restricted else 0.7,
            rationale=(
                f"Structure-like feature detected at {t.latitude:.4f},{t.longitude:.4f}"
                + (f" inside restricted zone '{t.region}'" if in_restricted else "")
                + f" with no close historical baseline (nearest distance {nearest:.3f} "
                f">= {self._distance_threshold})."
            ),
            nearest_distance=nearest,
        )
