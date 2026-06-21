"""Structured, air-gap-friendly logging.

JSON logs to stdout only — no remote sinks, no telemetry. Container log drivers
collect them locally.
"""

from __future__ import annotations

import logging

import structlog

from .config import get_settings

_CONFIGURED = False


def configure_logging() -> None:
    """Idempotently configure structlog + stdlib logging for JSON stdout output."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    level = getattr(logging, get_settings().log_level.upper(), logging.INFO)
    logging.basicConfig(format="%(message)s", level=level)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        cache_logger_on_first_use=True,
    )
    _CONFIGURED = True


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a configured structured logger."""
    configure_logging()
    return structlog.get_logger(name)
