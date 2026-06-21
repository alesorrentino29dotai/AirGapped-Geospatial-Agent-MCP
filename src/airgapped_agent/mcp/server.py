"""MCP server — the *only* sanctioned bridge between the agent and local disk.

Why an MCP server at all? It gives the agent a narrow, auditable capability
surface over the ``./data`` directory instead of raw filesystem access. Every
tool here enforces a hard sandbox: paths are resolved and checked to live under
``MCP_DATA_ROOT`` before any I/O, defeating ``..`` traversal and symlink escape.
Writes are denied unless ``MCP_ALLOW_WRITE`` is explicitly enabled.

Transport is stdio only. There is no network listener, by design — this server
cannot be reached from off-host even if the bridge network were misconfigured.

Exposed tools:
    list_reports()                 -> list of report file names under data/reports
    read_report(name)              -> raw contents of one report (sandboxed)
    list_baselines()               -> baseline seed files under data/baselines
    write_finding(name, content)   -> persist an IntelReport JSON (guarded)
"""

from __future__ import annotations

import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from ..config import get_settings
from ..logging_setup import get_logger

log = get_logger(__name__)
settings = get_settings()

DATA_ROOT = Path(settings.mcp_data_root).resolve()

mcp = FastMCP("airgapped-geo-data-bridge")


class SandboxViolation(PermissionError):
    """Raised when a requested path escapes the data sandbox."""


def _safe_path(*parts: str) -> Path:
    """Resolve ``parts`` under DATA_ROOT and refuse any escape.

    Guards against absolute-path injection, ``..`` traversal, and symlinks that
    point outside the sandbox. This is the single chokepoint for all file I/O.
    """
    candidate = (DATA_ROOT / Path(*parts)).resolve()
    # ``is_relative_to`` (py3.9+) gives us a clean containment check.
    if not candidate.is_relative_to(DATA_ROOT):
        log.error("mcp.sandbox_violation", requested=str(parts), resolved=str(candidate))
        raise SandboxViolation(f"path escapes data sandbox: {candidate}")
    return candidate


@mcp.tool()
def list_reports() -> list[str]:
    """List intelligence report files available under data/reports."""
    reports_dir = _safe_path("reports")
    if not reports_dir.exists():
        return []
    return sorted(p.name for p in reports_dir.iterdir() if p.is_file())


@mcp.tool()
def read_report(name: str) -> str:
    """Read one report's raw contents by file name (sandboxed to data/reports)."""
    path = _safe_path("reports", name)
    if not path.is_file():
        raise FileNotFoundError(f"no such report: {name}")
    log.info("mcp.read_report", name=name)
    return path.read_text(encoding="utf-8")


@mcp.tool()
def list_baselines() -> list[str]:
    """List baseline seed files available under data/baselines."""
    base_dir = _safe_path("baselines")
    if not base_dir.exists():
        return []
    return sorted(p.name for p in base_dir.iterdir() if p.is_file())


@mcp.tool()
def write_finding(name: str, content: str) -> str:
    """Persist a produced IntelReport JSON under data/findings.

    Denied unless MCP_ALLOW_WRITE=true. Even when enabled, the target is forced
    inside the sandbox and the name is basename-only.
    """
    if not settings.mcp_allow_write:
        raise PermissionError("writes are disabled (set MCP_ALLOW_WRITE=true to enable)")
    safe_name = os.path.basename(name)  # strip any directory component
    out_dir = _safe_path("findings")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = _safe_path("findings", safe_name)
    path.write_text(content, encoding="utf-8")
    log.info("mcp.write_finding", name=safe_name, bytes=len(content))
    return str(path.relative_to(DATA_ROOT))


def main() -> None:
    """Run the MCP server over stdio (no network listener)."""
    log.info("mcp.start", data_root=str(DATA_ROOT), allow_write=settings.mcp_allow_write)
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
