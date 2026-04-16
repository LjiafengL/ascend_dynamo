# vLLM Ascend Disaggregated Serving — Agent Guide

> A disaggregated inference server for Huawei Ascend NPU, supporting prefill-decode separation similar to NVIDIA Dynamo.

---

## Project Overview

This package (`vllm-ascend-disagg`) builds on top of **vLLM 0.13.0** and **vllm-ascend 0.13.0** to run LLM inference in a *disaggregated* mode:
- **Prefill nodes** handle the compute-heavy prompt processing.
- **Decode nodes** handle the memory-bandwidth-bound token generation.
- **Router** exposes an OpenAI-compatible API, routes requests, and manages sticky sessions via `request_id`.
- **KV Transfer Engine** moves KV caches from prefill to decode nodes using HCCP (preferred on Ascend), RDMA, or TCP, with optional 4-bit/8-bit quantization.

The project is pure Python, packaged with `setuptools`, and containerized with Docker (`ascendai/cann:8.0.0-ubuntu22.04-py3.10`).

---

## Technology Stack

| Layer | Dependency |
|-------|------------|
| Runtime | Python >=3.10 |
| LLM Engine | `vllm==0.13.0`, `vllm-ascend==0.13.0` |
| API Server | `fastapi>=0.115.0`, `uvicorn>=0.24.0` |
| Data Models | `pydantic>=2.12.0` |
| Config / Client | `pyyaml>=6.0`, `aiohttp>=3.9.0` |
| Session Storage (optional) | `redis>=5.0.0`, `etcd3>=0.12.0` |
| NPU Runtime | `torch`, `torch_npu` (Ascend CANN environment) |

---

## Directory Layout

```
.
├── setup.py                          # setuptools entry point
├── Dockerfile                        # ascendai/cann:8.0.0-ubuntu22.04-py3.10
├── docker-compose.yaml               # Multi-node example (router + prefill + decode + redis)
├── ARCHITECTURE.md                   # Detailed architecture doc
├── README.md                         # User-facing readme
├── examples/
│   ├── config_hybrid.yaml            # Single-node prefill+decode
│   ├── config_router.yaml            # Router-only node
│   ├── config_prefill_node.yaml      # Prefill-only worker
│   ├── config_decode_node.yaml       # Decode-only worker
│   └── ... (benchmarks, clients, Helm charts, dashboards)
└── vllm_ascend_disagg/               # Main source package
    ├── __init__.py
    ├── plugin.py                     # vLLM KVConnector plugin registration
    ├── api/
    │   └── router.py                 # FastAPI app + lifespan + endpoints
    ├── config/
    │   └── config.py                 # Dataclass-based YAML config parser
    ├── protocol/
    │   └── models.py                 # Pydantic/dataclass models (requests, sessions, node load)
    ├── router/
    │   ├── request_router.py         # Request routing + sticky sessions + health checks
    │   └── load_balancer.py          # Routing strategies (least_kv_usage, round_robin, weighted, least_load)
    ├── session/
    │   ├── session_manager.py        # Session lifecycle manager
    │   └── storage.py                # Storage backends: memory, Redis, etcd
    ├── server/
    │   ├── disagg_server.py          # Main orchestrator (4 operating modes)
    │   ├── prefill_engine.py         # vLLM AsyncLLM wrapper for prefill
    │   └── decode_engine.py          # vLLM AsyncLLM wrapper for decode
    └── kv_transfer/
        ├── ascend_connector.py       # vLLM KVConnectorBase_V1 implementation
        ├── transfer_engine.py        # HCCP/RDMA/TCP transfer + task tracking
        └── quantize.py               # 4-bit / 8-bit KV cache quantizer
```

---

## Build and Run Commands

### Local Installation

```bash
# Install base dependencies
pip install vllm==0.13.0 vllm-ascend==0.13.0

# Install this package
pip install -e .
```

### Running the Server

```bash
# Hybrid mode (single node, both prefill and decode)
python -m vllm_ascend_disagg.api.router examples/config_hybrid.yaml

# Router-only node
python -m vllm_ascend_disagg.api.router examples/config_router.yaml

# Prefill-only worker
python -m vllm_ascend_disagg.api.router examples/config_prefill_node.yaml

# Decode-only worker
python -m vllm_ascend_disagg.api.router examples/config_decode_node.yaml
```

### Docker

```bash
# Build image
docker build -t vllm-ascend-disagg .

# Run multi-node stack (includes optional decode-2 scale profile)
docker compose --profile scale up
```

---

## Testing and Linting

Development extras are defined in `setup.py` under `extras_require["dev"]`:

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Format code
black vllm_ascend_disagg/

# Type check
mypy vllm_ascend_disagg/
```

> There is no `tox`, `nox`, or `Makefile` in the repo; use the commands above directly.

---

## Code Style Guidelines

- **License header**: Every Python file starts with `# SPDX-License-Identifier: Apache-2.0`.
- **Docstrings**: Use Google-style docstrings (`Args:`, `Returns:`, `Yields:`).
- **Type hints**: Required on public methods and dataclass fields.
- **Imports**: Grouped as stdlib → third-party → first-party.
- **Logging**: Use `logging.getLogger(__name__)`; avoid `print`.
- **Exports**: `__init__.py` files should declare `__all__` for public symbols.

---

## Configuration System

All runtime behavior is driven by a single YAML file parsed into `DisaggServerConfig` (`vllm_ascend_disagg/config/config.py`).

Key sections:
- `server`: `host`, `port`, `workers`
- `node_role`: `router` | `prefill` | `decode` | `hybrid`
- `prefill.nodes`: list of `PrefillNodeConfig`
- `decode.nodes`: list of `DecodeNodeConfig`
- `kv_transfer`: backend (`hccp`/`rdma`/`tcp`), quantization settings, buffer sizes
- `session`: backend (`memory`/`redis`/`etcd`), TTL, connection params
- `routing`: strategy (`least_kv_usage`/`least_load`/`round_robin`/`weighted`/`prefix_cache_aware`), health-check interval, sticky session toggle

---

## Key Architectural Concepts

### Operating Modes

1. **ROUTER** — Runs FastAPI, `RequestRouter`, and `SessionManager`. Forwards requests to remote prefill/decode nodes.
2. **PREFILL** — Runs `PrefillEngineWrapper` (a `vllm.AsyncLLM` optimized for prefill). Starts a heartbeat loop.
3. **DECODE** — Runs `DecodeEngineWrapper` (a `vllm.AsyncLLM` optimized for decode). Accepts KV cache loads from prefill nodes.
4. **HYBRID** — Runs both prefill and decode engines locally for single-machine testing.

### Request Flow

1. Client sends `request_id` (or server generates a UUID).
2. Router checks session storage:
   - **New** → load-balance to a healthy prefill node.
   - **Existing** → sticky-route to the same decode node.
3. Prefill node processes the prompt and yields the first token.
4. KV cache metadata is prepared; router selects a decode node.
5. `AscendTransferEngine` transfers KV cache (quantized optionally).
6. Decode node generates remaining tokens.

### Session Lifecycle States

`WAITING` → `PREFILLING` → `TRANSFERRING` → `DECODING` → `FINISHED`  
(with a `FAILED` fallback path).

### KV Connector Integration

`AscendKVConnector` implements `vllm.distributed.kv_transfer.kv_connector.v1.KVConnectorBase_V1`. It has two halves:
- **Scheduler-side**: plans which blocks to load/save via `build_connector_meta()`.
- **Worker-side**: executes async sends/receives inside the attention forward pass via `start_load_kv()`, `save_kv_layer()`, and `wait_for_layer()`.

---

## Security Considerations

- The server binds to `0.0.0.0` by default; adjust `server.host` in production.
- Redis/etcd credentials live in the YAML config; do not commit real passwords.
- No built-in authentication or TLS is implemented in this repo; place the service behind a reverse proxy or API gateway if exposing to untrusted networks.
- The heartbeat endpoint (`/v1/disagg/nodes/heartbeat`) and stats endpoint (`/v1/disagg/stats`) are exposed without auth.

---

## Common Pitfalls for Agents

- **Do not assume CUDA** — this project targets **Ascend NPU** (`torch_npu`, HCCP).
- **Do not break the vLLM KV Connector V1 interface** — `AscendKVConnector` must keep method signatures compatible with `KVConnectorBase_V1`.
- **Keep config in sync** — when adding new fields to `DisaggServerConfig`, update both `from_dict()` and `to_yaml()`.
- **Session backends are swappable** — any new storage backend must inherit from `SessionStorage` in `session/storage.py`.
- **Placeholder vs. real HCCP/RDMA** — the transfer engine has placeholder implementations for HCCP and RDMA that fall back to TCP if `torch_npu` or RDMA libs are unavailable.
