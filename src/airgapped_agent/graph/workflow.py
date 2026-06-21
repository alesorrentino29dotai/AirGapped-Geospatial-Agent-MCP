"""LangGraph wiring of the cyclic Extractor -> Anomaly workflow.

Topology::

        ┌─────────────┐
        │  extractor  │◀──────────────┐  (retry edge)
        └──────┬──────┘               │
               │ route_after_extract  │
       ┌───────┴────────┐             │
       │                │             │
   telemetry OK     telemetry None & attempts < max
       │                └─────────────┘
       ▼
   ┌─────────┐
   │ anomaly │
   └────┬────┘
        ▼
      (END)

The retry edge makes the graph *cyclic*: a failed, schema-invalid extraction
loops back to the extractor (with the attempt counter incremented) until it
succeeds or hits ``max_attempts``, after which it falls through to the anomaly
node (which no-ops on missing telemetry) and ends with recorded errors.
"""

from __future__ import annotations

from typing import Literal, Optional

from langgraph.graph import END, StateGraph

from ..agents.anomaly import AnomalyAgent
from ..agents.extractor import ExtractorAgent
from ..logging_setup import get_logger
from ..schemas import IntelReport
from .state import GraphState

log = get_logger(__name__)


def route_after_extract(state: GraphState) -> Literal["anomaly", "extractor"]:
    """Conditional edge: proceed on success, else retry until the cap."""
    if state.get("telemetry") is not None:
        return "anomaly"
    if state.get("attempts", 0) < state.get("max_attempts", 2):
        return "extractor"
    log.warning("graph.extraction_exhausted", attempts=state.get("attempts"))
    return "anomaly"  # give up gracefully; anomaly node no-ops on None


def build_graph(
    extractor: Optional[ExtractorAgent] = None,
    anomaly: Optional[AnomalyAgent] = None,
):
    """Compile and return the LangGraph application.

    Agents are injectable so tests can pass fakes (no GPU / Qdrant required).
    """
    extractor = extractor or ExtractorAgent()
    anomaly = anomaly or AnomalyAgent()

    g = StateGraph(GraphState)
    g.add_node("extractor", extractor)
    g.add_node("anomaly", anomaly)

    g.set_entry_point("extractor")
    g.add_conditional_edges(
        "extractor",
        route_after_extract,
        {"anomaly": "anomaly", "extractor": "extractor"},
    )
    g.add_edge("anomaly", END)
    return g.compile()


def run_pipeline(
    raw_report: str,
    report_id: str,
    *,
    max_attempts: int = 2,
    app=None,
) -> IntelReport:
    """Execute the full workflow over one raw report and return an IntelReport."""
    app = app or build_graph()
    initial: GraphState = {
        "report_id": report_id,
        "raw_report": raw_report,
        "telemetry": None,
        "findings": [],
        "errors": [],
        "attempts": 0,
        "max_attempts": max_attempts,
    }
    final: GraphState = app.invoke(initial)

    telemetry = final.get("telemetry")
    if telemetry is None:
        # Build a minimal failed report carrying the accumulated errors.
        raise ExtractionFailed(report_id, final.get("errors", []))

    return IntelReport(
        report_id=report_id,
        telemetry=telemetry,
        findings=final.get("findings", []),
        errors=final.get("errors", []),
    )


class ExtractionFailed(RuntimeError):
    """Raised when extraction could not yield valid telemetry after retries."""

    def __init__(self, report_id: str, errors: list[str]) -> None:
        self.report_id = report_id
        self.errors = errors
        super().__init__(f"extraction failed for {report_id}: {errors}")
