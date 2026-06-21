"""Extractor agent.

Ingests a raw intelligence report (free text or loosely-structured JSON) and
coerces it into a strict :class:`GeoTelemetry` via schema-guided decoding on the
local vLLM model. On validation failure it increments the attempt counter so the
graph can route back for a bounded retry (the cyclic edge).
"""

from __future__ import annotations

from ..graph.state import GraphState
from ..llm import LLMError, LocalLLM
from ..logging_setup import get_logger
from ..schemas import GeoTelemetry

log = get_logger(__name__)

_SYSTEM_PROMPT = """You are a geospatial intelligence extraction engine operating \
in an air-gapped tactical environment. You convert raw reconnaissance reports \
into a strict JSON telemetry record. Rules:
- Output ONLY a JSON object matching the provided schema. No prose.
- latitude/longitude are decimal degrees (WGS84). Convert DMS if needed.
- timestamp must be ISO-8601 UTC. If only a local time is given, assume UTC.
- target_type must be one of the enumerated classes; use "unknown" if unclear.
- asset_count is the integer number of distinct assets at the fix (default 1).
- For vessels, set ais_active=false ONLY if the report explicitly states the \
AIS transponder is off, spoofed, dark, or disabled; otherwise true; otherwise null.
- Populate region with the named area of operations or restricted zone if present.
Be conservative: never invent coordinates not supported by the report."""


class ExtractorAgent:
    """LangGraph node: raw report -> validated GeoTelemetry."""

    def __init__(self, llm: LocalLLM | None = None) -> None:
        self._llm = llm or LocalLLM()

    def __call__(self, state: GraphState) -> dict:
        attempts = state.get("attempts", 0) + 1
        report_id = state.get("report_id", "unknown")
        log.info("extractor.start", report_id=report_id, attempt=attempts)

        user_prompt = (
            f"Report ID: {report_id}\n"
            f"Raw report follows between fences.\n"
            f"```\n{state['raw_report']}\n```\n"
            "Extract the geospatial telemetry record."
        )

        try:
            telemetry = self._llm.complete_json(
                system=_SYSTEM_PROMPT,
                user=user_prompt,
                schema=GeoTelemetry,
            )
            # Stamp provenance so downstream baselines/findings are traceable.
            telemetry.source_report_id = report_id
            log.info(
                "extractor.ok",
                report_id=report_id,
                target_type=telemetry.target_type,
                lat=telemetry.latitude,
                lon=telemetry.longitude,
            )
            return {"telemetry": telemetry, "attempts": attempts}
        except LLMError as exc:
            log.warning("extractor.failed", report_id=report_id, attempt=attempts, error=str(exc))
            errors = list(state.get("errors", []))
            errors.append(f"extraction attempt {attempts} failed: {exc}")
            return {"telemetry": None, "attempts": attempts, "errors": errors}
