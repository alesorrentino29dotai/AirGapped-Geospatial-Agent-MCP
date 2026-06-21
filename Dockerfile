# ---------------------------------------------------------------------------
# Agent service image. CPU-only by design: the heavy GPU work lives in the
# separate vLLM container. Keeping the agent slim makes it fast to rebuild and
# trivial to mirror into an air-gapped registry.
#
# Multi-stage so the final image carries no build toolchain. For a fully
# offline build, populate ./wheelhouse first (`make wheelhouse`) and the
# installer falls back to it with --find-links.
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build
COPY requirements.txt .

# Build wheels for all deps. In an air-gapped build, COPY ./wheelhouse and add
# `--no-index --find-links=/wheelhouse` to this line.
RUN pip wheel --wheel-dir /wheels -r requirements.txt


FROM python:3.11-slim AS runtime

LABEL org.opencontainers.image.title="airgapped-geospatial-agent" \
      org.opencontainers.image.source="https://github.com/alesorrentino29dotai/AirGapped-Geospatial-Agent-MCP" \
      org.opencontainers.image.description="Air-gapped multi-agent geospatial intel pipeline"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

# Run as non-root: the container only ever needs read access to /data.
RUN useradd --create-home --uid 10001 agent
WORKDIR /app

# Install pre-built wheels (no network needed at this layer once wheels exist).
COPY --from=builder /wheels /wheels
COPY requirements.txt .
RUN pip install --no-index --find-links=/wheels -r requirements.txt && rm -rf /wheels

# Application code.
COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
RUN pip install --no-deps -e .

USER agent

# Default: idle so `docker compose run` can drive subcommands. Override with the
# compose `command:` for a long-running role.
ENTRYPOINT ["geoagent"]
CMD ["health"]
