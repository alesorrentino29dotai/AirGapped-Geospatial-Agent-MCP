"""LangGraph state-transition tests.

These exercise the cyclic workflow end-to-end with fakes:
  - happy path: extractor succeeds first try, anomaly scores it.
  - retry path: extractor fails once, the cyclic edge loops back, then succeeds.
  - exhaustion path: extractor never succeeds, graph degrades gracefully.
"""

from __future__ import annotations

import pytest

from airgapped_agent.agents.anomaly import AnomalyAgent
from airgapped_agent.agents.extractor import ExtractorAgent
from airgapped_agent.graph.workflow import (
    ExtractionFailed,
    build_graph,
    route_after_extract,
    run_pipeline,
)
from airgapped_agent.llm import LLMError
from airgapped_agent.schemas import AnomalyType, TargetType
from tests.conftest import FakeLLM, FakeStore, make_telemetry


def _build(llm, store) -> object:
    extractor = ExtractorAgent(llm=llm)
    anomaly = AnomalyAgent(store=store)
    return build_graph(extractor=extractor, anomaly=anomaly)


# --------------------------------------------------------------------------- #
# Conditional-edge routing logic
# --------------------------------------------------------------------------- #
def test_route_proceeds_on_success():
    state = {"telemetry": make_telemetry(), "attempts": 1, "max_attempts": 2}
    assert route_after_extract(state) == "anomaly"


def test_route_retries_when_under_cap():
    state = {"telemetry": None, "attempts": 1, "max_attempts": 2}
    assert route_after_extract(state) == "extractor"


def test_route_gives_up_at_cap():
    state = {"telemetry": None, "attempts": 2, "max_attempts": 2}
    assert route_after_extract(state) == "anomaly"


# --------------------------------------------------------------------------- #
# Full pipeline transitions
# --------------------------------------------------------------------------- #
def test_happy_path_dark_vessel(dark_vessel_telemetry):
    llm = FakeLLM(script=[dark_vessel_telemetry])
    store = FakeStore(baselines=[])  # no nearby traffic -> novel + dark
    app = _build(llm, store)

    report = run_pipeline("raw report", report_id="r-dark", app=app)

    assert llm.calls == 1
    assert report.anomalous is True
    types = {f.anomaly_type for f in report.findings}
    assert AnomalyType.DARK_VESSEL_MOVEMENT.value in types


def test_retry_then_success_loops_back(dark_vessel_telemetry):
    # First call raises -> cyclic edge -> second call succeeds.
    llm = FakeLLM(script=[LLMError("bad json"), dark_vessel_telemetry])
    store = FakeStore(baselines=[])
    app = _build(llm, store)

    report = run_pipeline("raw report", report_id="r-retry", app=app, max_attempts=3)

    assert llm.calls == 2  # proves the loop executed exactly once more
    assert report.telemetry.ais_active is False


def test_exhaustion_raises_extraction_failed():
    llm = FakeLLM(script=[LLMError("e1"), LLMError("e2")])
    store = FakeStore(baselines=[])
    app = _build(llm, store)

    with pytest.raises(ExtractionFailed) as ei:
        run_pipeline("raw report", report_id="r-exhaust", app=app, max_attempts=2)
    assert ei.value.report_id == "r-exhaust"
    assert len(ei.value.errors) == 2


def test_concentration_detected_against_baselines(baseline_records):
    spike = make_telemetry(
        target_type=TargetType.MILITARY_GROUND,
        latitude=41.015,
        longitude=28.978,
        asset_count=34,
        region="EASTERN_STAGING",
        ais_active=None,
    )
    llm = FakeLLM(script=[spike])
    store = FakeStore(baselines=baseline_records)
    app = _build(llm, store)

    report = run_pipeline("raw", report_id="r-conc", app=app)

    types = {f.anomaly_type for f in report.findings}
    assert AnomalyType.TACTICAL_ASSET_CONCENTRATION.value in types
    conc = next(f for f in report.findings if f.anomaly_type == AnomalyType.TACTICAL_ASSET_CONCENTRATION.value)
    assert conc.zscore is not None and conc.zscore >= 2.5


def test_nominal_observation_yields_no_findings(baseline_records):
    nominal = make_telemetry(
        target_type=TargetType.MILITARY_GROUND,
        latitude=41.015,
        longitude=28.978,
        asset_count=5,  # in-family with baselines
        region="EASTERN_STAGING",
        ais_active=None,
    )
    llm = FakeLLM(script=[nominal])
    store = FakeStore(baselines=baseline_records)
    app = _build(llm, store)

    report = run_pipeline("raw", report_id="r-nominal", app=app)
    assert report.anomalous is False
    assert report.findings == []
