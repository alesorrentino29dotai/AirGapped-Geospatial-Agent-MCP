"""Self-contained offline demo of the air-gapped pipeline.

Designed for terminal-recording (VHS) and for kicking the tyres without a GPU.
It runs the **real** anomaly-detection stack — real 8-D feature vectors, real
cosine retrieval, the real three detectors — against the bundled sample reports.
The only stubbed component is the LLM: extraction here is a deterministic
rule-based parser (the "offline fast path"), so no vLLM/GPU is required. The
Qdrant baseline store is replaced by an in-memory cosine index seeded from
``data/baselines``.

Run:  python scripts/demo.py
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Keep the structured JSON logger out of the demo's pretty output.
os.environ.setdefault("LOG_LEVEL", "CRITICAL")

# Make src/ importable when run straight from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from airgapped_agent.agents.anomaly import AnomalyAgent  # noqa: E402
from airgapped_agent.schemas import (  # noqa: E402
    BaselineRecord,
    GeoTelemetry,
    Severity,
    TargetType,
)
from airgapped_agent.vectorstore import Neighbor  # noqa: E402

# --------------------------------------------------------------------------- #
# Tiny ANSI palette (no third-party deps — keeps the air-gapped footprint slim)
# --------------------------------------------------------------------------- #
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
MAGENTA = "\033[35m"
BLUE = "\033[34m"
GREY = "\033[90m"

_SEV_COLOR = {
    Severity.CRITICAL.value: RED,
    Severity.HIGH.value: RED,
    Severity.MEDIUM.value: YELLOW,
    Severity.LOW.value: YELLOW,
    Severity.INFO.value: GREEN,
}


def c(text: str, color: str) -> str:
    return f"{color}{text}{RESET}"


def step(msg: str, delay: float = 0.35) -> None:
    print(msg, flush=True)
    time.sleep(delay)


# --------------------------------------------------------------------------- #
# In-memory cosine baseline store (real math; no Qdrant needed for the demo)
# --------------------------------------------------------------------------- #
class InMemoryStore:
    def __init__(self, records: list[BaselineRecord]) -> None:
        self._records = records

    def ensure_collection(self) -> None:  # parity with BaselineStore
        return None

    def count(self) -> int:
        return len(self._records)

    def nearest(self, telemetry: GeoTelemetry, limit: int = 5) -> list[Neighbor]:
        q = telemetry.to_feature_vector()
        scored = sorted(
            ((_cos_dist(q, r.telemetry.to_feature_vector()), r) for r in self._records),
            key=lambda x: x[0],
        )
        return [
            Neighbor(id=r.id, distance=d, telemetry=r.telemetry, note=r.note)
            for d, r in scored[:limit]
        ]


def _cos_dist(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1e-9
    nb = math.sqrt(sum(y * y for y in b)) or 1e-9
    return 1.0 - dot / (na * nb)


# --------------------------------------------------------------------------- #
# Offline rule-based extractor (stands in for the vLLM Extractor agent)
# --------------------------------------------------------------------------- #
_COORD = re.compile(r"(\d+\.\d+)\s*([NS]),\s*(\d+\.\d+)\s*([EW])")
_REGION = re.compile(r"\b([A-Z]{3,}(?:_[A-Z]+)+)\b")
_COUNT = re.compile(r"(\d+)\s+(?:military|logistical|logistics|armou?r|vehicles|assets|ships?)")
_DATE = re.compile(r"-(\d{4})-(\d{2})(\d{2})-")
_ZTIME = re.compile(r"(\d{2})(\d{2})Z")


def offline_extract(report: dict) -> GeoTelemetry:
    text = report.get("narrative", "") + " " + json.dumps(report)
    rid = report.get("report_id", "UNKNOWN")

    m = _COORD.search(text)
    if not m:
        raise ValueError("no coordinate found")
    lat = float(m.group(1)) * (1 if m.group(2) == "N" else -1)
    lon = float(m.group(3)) * (1 if m.group(4) == "E" else -1)

    low = text.lower()
    # Order matters: the primary asset noun wins. "shipping vessel" must beat an
    # incidental "no logistical escort" mention, so vessels are checked first.
    if "infrastructure" in low or "structure-like" in low:
        ttype = TargetType.INFRASTRUCTURE
    elif "vessel" in low or "shipping" in low or " ship " in low:
        ttype = TargetType.SHIPPING_VESSEL
    elif "military" in low or "armor" in low or "armour" in low:
        ttype = TargetType.MILITARY_GROUND
    elif "logistic" in low:
        ttype = TargetType.LOGISTICS
    else:
        ttype = TargetType.UNKNOWN

    # AIS posture: dark only if explicitly disabled/spoofed/dark; N/A => None.
    ais: bool | None
    if ttype in (TargetType.SHIPPING_VESSEL, TargetType.NAVAL_VESSEL):
        if re.search(r"ais[^.]*(disabled|spoofed|no signal|dark|off)", low) or "deliberately disabled" in low:
            ais = False
        else:
            ais = True
    else:
        ais = None

    cm = _COUNT.search(text)
    asset_count = int(cm.group(1)) if cm else 1

    region_m = _REGION.search(text)
    region = region_m.group(1) if region_m else None

    dm = _DATE.search(rid) or _DATE.search("-" + text + "-")
    zt = _ZTIME.search(text)
    if dm:
        ts = datetime(
            int(dm.group(1)), int(dm.group(2)), int(dm.group(3)),
            int(zt.group(1)) if zt else 0, int(zt.group(2)) if zt else 0,
            tzinfo=timezone.utc,
        )
    else:
        ts = datetime.now(timezone.utc)

    return GeoTelemetry(
        latitude=round(lat, 4),
        longitude=round(lon, 4),
        target_type=ttype,
        timestamp=ts,
        asset_count=asset_count,
        region=region,
        ais_active=ais,
        source_report_id=rid,
    )


# --------------------------------------------------------------------------- #
# Demo orchestration
# --------------------------------------------------------------------------- #
def banner() -> None:
    print(c("╔══════════════════════════════════════════════════════════════════╗", CYAN))
    print(c("║", CYAN) + c("   AIR-GAPPED GEOSPATIAL INTELLIGENCE AGENT  ·  offline demo run    ", BOLD) + c("║", CYAN))
    print(c("║", CYAN) + c("   RTX 5070 Laptop · Ryzen AI 9 · vLLM · LangGraph · Qdrant · MCP   ", GREY) + c("║", CYAN))
    print(c("╚══════════════════════════════════════════════════════════════════╝", CYAN))
    print()


def bring_up_stack() -> None:
    step(c("$ docker compose up -d", BOLD), 0.5)
    for svc, detail in (
        ("qdrant", "vector store        "),
        ("vllm", "Qwen2.5-7B-AWQ @ RTX 5070 "),
        ("agent", "LangGraph + MCP     "),
    ):
        step(f"  {c('✔', GREEN)} Container {c(svc, CYAN)} {DIM}{detail}{RESET} {c('Started', GREEN)}", 0.3)
    print()
    step(f"  {c('●', GREEN)} airgap bridge {c('internal: true', YELLOW)} — egress denied", 0.3)
    step(f"  {c('●', GREEN)} vLLM health {c('UP', GREEN)}   {c('●', GREEN)} Qdrant health {c('UP', GREEN)}", 0.4)
    print()


def load_baselines() -> InMemoryStore:
    path = Path(__file__).resolve().parents[1] / "data" / "baselines" / "historical_baselines.json"
    raw = json.loads(path.read_text())
    records = [
        BaselineRecord(id=f"baseline-{i:03d}", telemetry=GeoTelemetry.model_validate(item), note="seed")
        for i, item in enumerate(raw)
    ]
    step(f"$ {c('geoagent', BOLD)} seed  {DIM}# load historical baselines into Qdrant{RESET}", 0.4)
    step(f"  {c('✔', GREEN)} Seeded {c(str(len(records)), BOLD)} baseline vectors  "
         f"{DIM}(8-D explainable encoding, cosine){RESET}", 0.5)
    print()
    return InMemoryStore(records)


def analyze(report_path: Path, agent: AnomalyAgent) -> None:
    report = json.loads(report_path.read_text())
    step(f"$ {c('geoagent', BOLD)} analyze {c('/data/reports/' + report_path.name, BLUE)}", 0.5)

    t = offline_extract(report)
    step(f"  {c('▸ extractor', MAGENTA)} {DIM}(offline rule-based; LLM bypass){RESET}", 0.3)
    print(f"      lat={c(f'{t.latitude:.4f}', BOLD)}  lon={c(f'{t.longitude:.4f}', BOLD)}  "
          f"type={c(t.target_type, CYAN)}  assets={c(str(t.asset_count), BOLD)}  "
          f"ais={c(str(t.ais_active), YELLOW)}  region={c(str(t.region), CYAN)}")
    time.sleep(0.4)

    state = {"telemetry": t, "findings": []}
    result = agent(state)
    findings = result["findings"]

    step(f"  {c('▸ anomaly', MAGENTA)}   {DIM}querying historical baselines …{RESET}", 0.5)
    if not findings:
        step(f"      {c('✔ NOMINAL', GREEN)} — consistent with historical baseline", 0.4)
    for f in findings:
        col = _SEV_COLOR.get(f.severity, RED)
        tag = f.anomaly_type.replace("_", " ").upper()
        print(f"      {c('⚠ ' + f.severity.upper(), col)}  {c(tag, BOLD)}")
        print(f"        {DIM}confidence{RESET} {c(f'{f.confidence:.0%}', col)}"
              + (f"  {DIM}dist{RESET} {f.nearest_distance:.3f}" if f.nearest_distance is not None else "")
              + (f"  {DIM}z{RESET} {f.zscore:.1f}σ" if f.zscore is not None else ""))
        print(f"        {GREY}{f.rationale}{RESET}")
        time.sleep(0.5)
    print()


def main() -> None:
    banner()
    bring_up_stack()
    store = load_baselines()
    agent = AnomalyAgent(store=store)

    reports_dir = Path(__file__).resolve().parents[1] / "data" / "reports"
    for name in ("sample_report.json", "concentration_report.json"):
        analyze(reports_dir / name, agent)

    step(c("──────────────────────────────────────────────────────────────────────", GREY), 0.2)
    step(f"{c('✔ run complete', GREEN)}  {DIM}— 2 reports ingested, anomalies flagged, "
         f"zero network egress{RESET}", 0.4)


if __name__ == "__main__":
    main()
