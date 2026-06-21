"""Centralized, environment-driven configuration.

All knobs are pulled from environment variables (see ``.env.example``) so the
exact same image can be redeployed across forward sites without code changes.
Nothing here may default to a non-local address — the system is air-gapped.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Process-wide settings, validated at import-time by Pydantic."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- vLLM / LLM ---
    vllm_base_url: str = Field("http://vllm:8000/v1", alias="VLLM_BASE_URL")
    vllm_api_key: str = Field("local-airgapped-key", alias="VLLM_API_KEY")
    llm_model: str = Field("Qwen/Qwen2.5-7B-Instruct-AWQ", alias="LLM_MODEL")
    llm_temperature: float = Field(0.0, alias="LLM_TEMPERATURE")
    llm_max_tokens: int = Field(1024, alias="LLM_MAX_TOKENS")
    llm_timeout_s: float = Field(120.0, alias="LLM_TIMEOUT_S")

    # --- Qdrant ---
    qdrant_url: str = Field("http://qdrant:6333", alias="QDRANT_URL")
    qdrant_collection: str = Field("geo_baselines", alias="QDRANT_COLLECTION")
    qdrant_vector_size: int = Field(8, alias="QDRANT_VECTOR_SIZE")

    # --- Anomaly thresholds ---
    anomaly_distance_threshold: float = Field(0.35, alias="ANOMALY_DISTANCE_THRESHOLD")
    concentration_zscore: float = Field(2.5, alias="CONCENTRATION_ZSCORE")

    # --- MCP data bridge ---
    mcp_data_root: str = Field("/data", alias="MCP_DATA_ROOT")
    mcp_allow_write: bool = Field(False, alias="MCP_ALLOW_WRITE")

    # --- Logging ---
    log_level: str = Field("INFO", alias="LOG_LEVEL")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached, validated settings singleton."""
    return Settings()
