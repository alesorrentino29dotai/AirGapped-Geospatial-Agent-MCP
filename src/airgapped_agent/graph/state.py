"""Typed state object threaded through the LangGraph workflow.

LangGraph merges partial dict updates returned by each node into this object.
Keeping it a ``TypedDict`` (rather than a Pydantic model) is intentional: it is
the *mutable channel* between nodes, while the validated, immutable products
live inside it as Pydantic instances (``telemetry``, ``findings``).
"""

from __future__ import annotations

from typing import Optional, TypedDict

from ..schemas import AnomalyFinding, GeoTelemetry


class GraphState(TypedDict, total=False):
    """Cyclic-workflow state.

    Keys:
        report_id:    provenance handle for the raw input.
        raw_report:   the unparsed report text / JSON string.
        telemetry:    validated extraction (Extractor → Anomaly).
        findings:     anomalies surfaced by the Anomaly agent.
        errors:       accumulated, non-fatal error strings.
        attempts:     extractor retry counter (drives the cyclic edge).
        max_attempts: hard cap on extraction retries before bailing.
    """

    report_id: str
    raw_report: str
    telemetry: Optional[GeoTelemetry]
    findings: list[AnomalyFinding]
    errors: list[str]
    attempts: int
    max_attempts: int
