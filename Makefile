# Air-Gapped Geospatial Agent — operator shortcuts
.DEFAULT_GOAL := help
.PHONY: help install test lint wheelhouse up down logs seed run mcp

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install: ## Install package + dev deps into the current venv
	pip install -e ".[dev]"

test: ## Run the pytest suite (offline; LLM + Qdrant are mocked)
	pytest

lint: ## Static checks
	ruff check src tests
	mypy src

wheelhouse: ## Mirror dependencies for air-gapped install
	pip download -r requirements.txt -d ./wheelhouse

up: ## Bring up vLLM + Qdrant + agent (GPU)
	docker compose up -d --build

down: ## Tear down the stack
	docker compose down

logs: ## Tail the agent service logs
	docker compose logs -f agent

seed: ## Seed Qdrant with historical baseline vectors
	docker compose run --rm agent python -m scripts.bootstrap_qdrant

run: ## Run the pipeline over a sample report
	docker compose run --rm agent geoagent analyze /data/reports/sample_report.json

mcp: ## Launch the MCP data-bridge server (stdio)
	docker compose run --rm agent python -m airgapped_agent.mcp.server
