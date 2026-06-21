# AirGapped-Geospatial-Agent-MCP

> Production-grade, **offline-capable** multi-agent system that ingests intelligence
> reports, extracts geospatial telemetry, and flags tactical anomalies against a
> local vector baseline — with **zero network egress**.

Built for forward-deployed inference on a single workstation:
**NVIDIA RTX 5070 Laptop GPU · AMD Ryzen AI 9 · 32 GB RAM.**

---

## 1. Air-Gapped Tactical Deployment — Architecture

```
                         HOST (no internet route)
 ┌──────────────────────────────────────────────────────────────────────────┐
 │  docker network: airgap  (internal: true  ── egress physically denied)     │
 │                                                                            │
 │   ┌───────────────┐        ┌──────────────────────────────┐               │
 │   │   vllm         │  HTTP  │           agent              │   stdio       │
 │   │  RTX 5070 GPU  │◀──────▶│  ┌────────────────────────┐  │◀───────────┐  │
 │   │  Qwen2.5-7B    │  /v1   │  │   LangGraph workflow   │  │            │  │
 │   │  AWQ (4-bit)   │        │  │                        │  │     ┌──────┴─┐│
 │   │  PagedAttn KV  │        │  │  extractor ⇄ anomaly   │  │     │  MCP   ││
 │   └───────────────┘        │  └──────────┬─────────────┘  │     │ server ││
 │                            │             │ vectors        │     │(sandbox)│
 │   ┌───────────────┐  gRPC  │  ┌──────────▼─────────────┐  │     └────┬───┘│
 │   │   qdrant       │◀──────▶│  │  BaselineStore (cosine)│  │          │    │
 │   │  vector store  │  /6333 │  └────────────────────────┘  │   ./data │ ro │
 │   └───────────────┘        └──────────────────────────────┘◀─────────┘    │
 │                                                                            │
 └──────────────────────────────────────────────────────────────────────────┘
```

**Design tenets**

| Tenet | Implementation |
|---|---|
| No egress | `airgap` bridge is `internal: true`; vLLM runs `HF_HUB_OFFLINE=1`; no host ports on vllm/qdrant. |
| Fail-loud data contracts | Every inter-agent payload is a strict Pydantic v2 model (`extra="forbid"`, coordinate range + NaN guards). |
| Deterministic, auditable findings | Anomaly verdicts are statistics over the local vector store — explainable, reproducible — not opaque model judgement. |
| Narrow disk capability | The agent never touches the filesystem directly; the **MCP server** is the only bridge to `./data`, with hard path-sandboxing. |
| Schema-locked generation | vLLM `guided_json` constrains decoding to the Pydantic schema at the token level — no JSON-repair retries against a cloud fallback. |

---

## 2. Multi-Agent Workflow (LangGraph)

A **cyclic** state graph (`src/airgapped_agent/graph/workflow.py`):

```
 entry ─▶ extractor ──route_after_extract──▶ anomaly ─▶ END
              ▲                  │
              └─── retry (telemetry invalid & attempts < max) ───┘
```

- **Extractor Agent** (`agents/extractor.py`) — ingests raw report text/JSON and
  emits a validated `GeoTelemetry` (`latitude`, `longitude`, `target_type`,
  `timestamp`, `asset_count`, + AIS/region enrichment) via schema-guided decoding.
  On a validation miss it bumps the attempt counter; the conditional edge loops
  back for a bounded retry, then degrades gracefully.
- **Anomaly Agent** (`agents/anomaly.py`) — projects the observation into an
  8-D explainable feature vector, retrieves nearest historical baselines from
  Qdrant, and runs three deterministic detectors:

| Anomaly | Trigger |
|---|---|
| **Dark Vessel Movement** | Vessel-class asset with AIS explicitly disabled/spoofed; severity escalated when the fix is also spatially novel (off known lanes). |
| **Tactical Asset Concentration** | Military/logistics `asset_count` is a > *N*σ outlier vs. nearest historical baselines. |
| **Rapid Infrastructure Shift** | Structure-like feature with no close historical baseline; critical inside a named restricted zone. |

Thresholds (`ANOMALY_DISTANCE_THRESHOLD`, `CONCENTRATION_ZSCORE`) are env-tunable.

---

## 3. Hardware Optimization Notes — RTX 5070 Laptop / Ryzen AI 9

The RTX 5070 Laptop GPU ships **8 GB GDDR7** on the Blackwell (`sm_120`)
architecture. The serving config is tuned to extract throughput without OOMing a
32 GB host that is also running a desktop:

| vLLM flag | Value | Rationale |
|---|---|---|
| `--quantization=awq_marlin` | 4-bit AWQ | Qwen2.5-7B weights ≈ **~5 GB** at 4-bit — leaves KV-cache room on 8 GB. |
| `--gpu-memory-utilization` | `0.75` | Caps vLLM at ~6 GB; ~2 GB stays free for the compositor/NPU pipeline. |
| `--max-model-len` | `4096` | Bounds per-sequence KV-cache; recce reports are short — no need for long context. |
| `--max-num-seqs` | `16` | Continuous batching for **massive throughput** on bulk report ingestion. |
| `--dtype=float16` | fp16 | Activations in fp16; AWQ keeps weights in int4. |
| `ipc: host` | — | Stable CUDA-graph / shared-memory behavior on a single-GPU laptop. |

> **Blackwell note:** the RTX 5070 needs a CUDA 12.4+ / recent vLLM build with
> `sm_120` kernels. If you see *"no kernel image is available"*, pull a newer
> `vllm/vllm-openai` tag or build vLLM against a CUDA 12.6+ base.

> **Ryzen AI 9 NPU:** the XDNA NPU is not in the LLM path here (vLLM is CUDA-only).
> It is reserved for an optional pre-filter stage (lightweight on-NPU report
> triage / OCR) — a clean extension point, kept off the critical path so a
> missing NPU driver never blocks the pipeline.

---

## 4. Repository Layout

```
AirGapped-Geospatial-Agent-MCP/
├── docker-compose.yml          # vllm + qdrant + agent on an internal bridge
├── Dockerfile                  # slim, multi-stage, non-root agent image
├── pyproject.toml / requirements.txt
├── Makefile                    # operator shortcuts (up, seed, run, test)
├── .env.example                # all tunables; copy to .env
├── src/airgapped_agent/
│   ├── config.py               # env-driven Pydantic settings
│   ├── schemas.py              # GeoTelemetry / AnomalyFinding / IntelReport
│   ├── llm.py                  # vLLM OpenAI-compatible client (guided_json)
│   ├── vectorstore.py          # Qdrant baseline store (cosine)
│   ├── agents/
│   │   ├── extractor.py        # raw report -> GeoTelemetry
│   │   └── anomaly.py          # GeoTelemetry -> AnomalyFinding[]
│   ├── graph/
│   │   ├── state.py            # TypedDict workflow channel
│   │   └── workflow.py         # cyclic LangGraph wiring
│   ├── mcp/server.py           # sandboxed MCP data bridge (stdio)
│   └── main.py                 # `geoagent` CLI
├── scripts/bootstrap_qdrant.py # seed historical baselines
├── data/
│   ├── reports/                # input intelligence reports (.json)
│   ├── baselines/              # historical seed vectors
│   └── findings/               # produced IntelReports (write-gated)
└── tests/                      # pytest: schemas, graph transitions, MCP sandbox
```

---

## 5. Setup

### 5.1 Prerequisites
- Docker + Docker Compose, **NVIDIA Container Toolkit** (`nvidia-ctk`) on the host.
- Verify GPU passthrough:
  ```bash
  docker run --rm --gpus all nvidia/cuda:12.6.0-base-ubuntu22.04 nvidia-smi
  ```

### 5.2 Stage the model (one-time, on a connected host)
The runtime is air-gapped (`HF_HUB_OFFLINE=1`), so the model snapshot is
pre-staged into `./models` in the **HF cache layout** vLLM resolves offline.
Point `HF_HOME` at `./models` so the download lands at
`./models/hub/models--Qwen--Qwen2.5-7B-Instruct-AWQ/snapshots/<rev>/...`:
```bash
pip install -U "huggingface_hub[cli]"
HF_HOME="$(pwd)/models" huggingface-cli download Qwen/Qwen2.5-7B-Instruct-AWQ
```
Then physically transfer `./models` (and a `./wheelhouse`, see below) to the
air-gapped host.

### 5.3 Mirror Python deps for offline install (optional, fully air-gapped build)
```bash
make wheelhouse        # pip download -r requirements.txt -d ./wheelhouse
```

### 5.4 Configure & launch
```bash
cp .env.example .env
make up                # build agent + start vllm + qdrant (waits on healthchecks)
make seed              # load data/baselines into Qdrant
make run               # analyze data/reports/sample_report.json
```

### 5.5 Operate
```bash
docker compose run --rm agent geoagent health
docker compose run --rm agent geoagent analyze /data/reports/concentration_report.json
docker compose run --rm agent geoagent batch /data/reports
```

---

## 6. MCP Data Bridge

`src/airgapped_agent/mcp/server.py` is a stdio **Model Context Protocol** server —
the agent's only sanctioned path to disk. Every tool routes through one
`_safe_path()` chokepoint that resolves and *containment-checks* against
`MCP_DATA_ROOT`, defeating `..` traversal, absolute-path injection, and symlink
escape. Writes are denied unless `MCP_ALLOW_WRITE=true`. No network listener exists.

Tools: `list_reports`, `read_report`, `list_baselines`, `write_finding`.

Register with an MCP client (example for Claude-style `mcpServers` config):
```json
{
  "mcpServers": {
    "geo-data-bridge": {
      "command": "docker",
      "args": ["compose", "run", "--rm", "-T", "agent",
               "python", "-m", "airgapped_agent.mcp.server"]
    }
  }
}
```

---

## 7. Verification & Testing

The suite runs **fully offline** — vLLM and Qdrant are replaced with deterministic
fakes (`tests/conftest.py`), so it validates logic on any build host with no GPU.

```bash
make install     # pip install -e ".[dev]"
make test        # pytest
```

Coverage:
- `test_schemas.py` — Pydantic serialization, coordinate/NaN/range guards, `extra=forbid`, anomalous-flag sync.
- `test_graph.py` — cyclic LangGraph transitions: happy path, **retry loop-back**, exhaustion, and each anomaly detector.
- `test_mcp_sandbox.py` — traversal/absolute-path escape rejection, read-only write denial.

---

## 8. Terminal Demo

End-to-end run over the bundled sample reports — stack bring-up, baseline seed,
extraction, and live anomaly verdicts (**Dark Vessel Movement** + **Tactical
Asset Concentration**), with zero network egress:

![Air-Gapped Geospatial Agent demo](assets/demo.gif)

> 🎞️ **Video (MP4):** [`assets/demo.mp4`](assets/demo.mp4)

The recording is reproducible from source — it drives the **real** detection
stack (real 8-D feature vectors, real cosine retrieval, the real three
detectors) via `scripts/demo.py`, with the LLM stubbed by an offline rule-based
extractor so no GPU is needed to record. Regenerate with
[Charmbracelet VHS](https://github.com/charmbracelet/vhs):

```bash
vhs demo.tape          # writes assets/demo.gif and assets/demo.mp4
# or just run the demo live in your terminal:
python scripts/demo.py
```

> **Live GPU run:** swap the offline extractor for the vLLM Extractor agent by
> bringing the stack up (`make up`) and running `make run` — the LangGraph
> workflow then performs schema-guided extraction on the RTX 5070 before the
> identical anomaly stage shown above.

---

## 9. Security Posture (summary)

- **Network:** internal-only bridge, no published ports on model/vector services, offline HF hub.
- **Identity:** agent container runs as non-root UID 10001; `./data` mounted read-only by default.
- **Capability:** disk access mediated by a sandboxed MCP server, write-gated.
- **Data integrity:** strict schemas reject malformed telemetry before it can reach the vector store.

> Synthetic sample data only. This repository ships no classified or operational data.
```
