"""Thin client over the local vLLM OpenAI-compatible endpoint.

vLLM exposes ``/v1/chat/completions`` with guided-decoding extensions. We use
``guided_json`` (a.k.a. structured outputs) so the model is *constrained* at the
token level to emit a document matching our Pydantic schema — critical for an
offline pipeline where we cannot retry against a cloud fallback.
"""

from __future__ import annotations

import json
from typing import Any, Type, TypeVar

from openai import OpenAI
from pydantic import BaseModel, ValidationError

from .config import get_settings
from .logging_setup import get_logger

log = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """Raised when the local model fails to produce a schema-valid result."""


class LocalLLM:
    """Wraps the OpenAI SDK pointed at the in-cluster vLLM server."""

    def __init__(self) -> None:
        s = get_settings()
        self._client = OpenAI(
            base_url=s.vllm_base_url,
            api_key=s.vllm_api_key,
            timeout=s.llm_timeout_s,
            max_retries=2,
        )
        self._model = s.llm_model
        self._temperature = s.llm_temperature
        self._max_tokens = s.llm_max_tokens

    def complete_json(
        self,
        *,
        system: str,
        user: str,
        schema: Type[T],
    ) -> T:
        """Run a constrained chat completion and parse it into ``schema``.

        The JSON schema is pushed to vLLM via ``extra_body['guided_json']`` so the
        sampler can only walk token paths that keep the output valid. We still
        validate with Pydantic afterwards as defense-in-depth.
        """
        json_schema = schema.model_json_schema()
        log.info("llm.request", model=self._model, schema=schema.__name__)

        resp = self._client.chat.completions.create(
            model=self._model,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            # vLLM guided decoding — keeps generation on-schema at the token level.
            extra_body={"guided_json": json_schema, "guided_decoding_backend": "outlines"},
        )

        raw = resp.choices[0].message.content or ""
        try:
            payload: Any = json.loads(raw)
            return schema.model_validate(payload)
        except (json.JSONDecodeError, ValidationError) as exc:
            log.error("llm.parse_failed", raw=raw[:500], error=str(exc))
            raise LLMError(f"Model output failed {schema.__name__} validation: {exc}") from exc

    def health(self) -> bool:
        """Cheap reachability probe used by the orchestrator before a run."""
        try:
            self._client.models.list()
            return True
        except Exception as exc:  # noqa: BLE001 - health probe must never raise
            log.warning("llm.health_failed", error=str(exc))
            return False
