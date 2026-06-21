"""Operator CLI entrypoint.

Usage:
    geoagent analyze <report.json>     Run the full pipeline over one report.
    geoagent health                    Probe vLLM + Qdrant reachability.
    geoagent batch <dir>               Analyze every *.json report in a directory.

Designed to run inside the agent container where vLLM and Qdrant are reachable
on the air-gapped bridge network.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .graph.workflow import ExtractionFailed, build_graph, run_pipeline
from .llm import LocalLLM
from .logging_setup import get_logger
from .vectorstore import BaselineStore

log = get_logger(__name__)


def _analyze_one(path: Path, app) -> int:
    raw = path.read_text(encoding="utf-8")
    try:
        report = run_pipeline(raw, report_id=path.stem, app=app)
    except ExtractionFailed as exc:
        log.error("analyze.extraction_failed", report=path.name, errors=exc.errors)
        print(f"[FAIL] {path.name}: extraction failed -> {exc.errors}", file=sys.stderr)
        return 2

    # Emit the validated product as JSON to stdout.
    print(report.model_dump_json(indent=2))
    flag = "ANOMALOUS" if report.anomalous else "nominal"
    print(
        f"[OK] {path.name}: {flag} "
        f"({len(report.findings)} finding(s))",
        file=sys.stderr,
    )
    return 1 if report.anomalous else 0


def cmd_analyze(args: argparse.Namespace) -> int:
    app = build_graph()
    return _analyze_one(Path(args.report), app)


def cmd_batch(args: argparse.Namespace) -> int:
    app = build_graph()
    rc = 0
    for path in sorted(Path(args.directory).glob("*.json")):
        rc = max(rc, _analyze_one(path, app))
    return rc


def cmd_health(_: argparse.Namespace) -> int:
    llm_ok = LocalLLM().health()
    try:
        store = BaselineStore()
        store.ensure_collection()
        qdrant_ok, count = True, store.count()
    except Exception as exc:  # noqa: BLE001
        qdrant_ok, count = False, -1
        log.warning("health.qdrant_failed", error=str(exc))
    print(f"vLLM   : {'UP' if llm_ok else 'DOWN'}")
    print(f"Qdrant : {'UP' if qdrant_ok else 'DOWN'} (baselines={count})")
    return 0 if (llm_ok and qdrant_ok) else 3


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="geoagent", description="Air-gapped geospatial intel agent.")
    sub = p.add_subparsers(dest="command", required=True)

    a = sub.add_parser("analyze", help="Analyze a single JSON report.")
    a.add_argument("report", help="Path to the report JSON file.")
    a.set_defaults(func=cmd_analyze)

    b = sub.add_parser("batch", help="Analyze every *.json in a directory.")
    b.add_argument("directory", help="Directory of report JSON files.")
    b.set_defaults(func=cmd_batch)

    h = sub.add_parser("health", help="Probe vLLM + Qdrant reachability.")
    h.set_defaults(func=cmd_health)
    return p


def cli(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(cli())
