"""LangGraph orchestration package.

``GraphState`` is imported eagerly (it is a light TypedDict with no agent
dependencies). ``build_graph`` / ``run_pipeline`` live in ``workflow``, which
imports the agents — importing them here eagerly would create an
agents <-> graph cycle, so they are exposed lazily via module ``__getattr__``.
"""

from .state import GraphState

__all__ = ["GraphState", "build_graph", "run_pipeline"]


def __getattr__(name: str):  # PEP 562 lazy re-export to avoid an import cycle
    if name in ("build_graph", "run_pipeline"):
        from . import workflow

        return getattr(workflow, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
