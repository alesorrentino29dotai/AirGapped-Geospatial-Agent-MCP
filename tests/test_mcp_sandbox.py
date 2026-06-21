"""MCP data-bridge sandbox tests.

The MCP server's security guarantee is path containment. These tests assert the
sandbox refuses traversal/absolute escapes and allows only in-root reads.
"""

from __future__ import annotations

import importlib

import pytest


@pytest.fixture
def mcp_module(tmp_path, monkeypatch):
    """Reload the MCP server with DATA_ROOT pointed at a temp sandbox."""
    data_root = tmp_path / "data"
    (data_root / "reports").mkdir(parents=True)
    (data_root / "reports" / "ok.json").write_text('{"x": 1}', encoding="utf-8")
    # A secret OUTSIDE the sandbox we must never be able to read.
    (tmp_path / "secret.txt").write_text("TOP SECRET", encoding="utf-8")

    monkeypatch.setenv("MCP_DATA_ROOT", str(data_root))
    monkeypatch.setenv("MCP_ALLOW_WRITE", "false")

    # get_settings is cached; clear it so the new env is picked up.
    from airgapped_agent import config

    config.get_settings.cache_clear()

    import airgapped_agent.mcp.server as server

    importlib.reload(server)
    return server


def test_list_and_read_within_sandbox(mcp_module):
    assert "ok.json" in mcp_module.list_reports()
    assert mcp_module.read_report("ok.json") == '{"x": 1}'


def test_traversal_escape_blocked(mcp_module):
    # read_report joins under <root>/reports, so escaping the root needs `../../`.
    # (A single `../` resolves to <root>/secret.txt — still safely inside the sandbox.)
    with pytest.raises(mcp_module.SandboxViolation):
        mcp_module.read_report("../../secret.txt")


def test_absolute_path_escape_blocked(mcp_module):
    with pytest.raises(mcp_module.SandboxViolation):
        mcp_module.read_report("/etc/passwd")


def test_write_denied_when_readonly(mcp_module):
    with pytest.raises(PermissionError):
        mcp_module.write_finding("out.json", "{}")
