# ts_agent — Offline Coding Agents on HPC & Local GPUs

Run open-weight coding agents completely offline using **[llama.cpp](https://github.com/ggml-org/llama.cpp)** (`llama-server`) and **[opencode](https://opencode.ai)** across HPC clusters and local workstations.

No cloud API keys, no code leaving your site, and reproducible machine-specific recipes that capture the real hardware, scheduler, and filesystem gotchas for each platform.

```text
  Laptop / Login Node                              Compute Node (or Local GPU)
  ┌─────────────────────────┐   HTTP + Bearer Key  ┌──────────────────────────────┐
  │ opencode                │ ───────────────────▶ │ llama-server (llama.cpp)     │
  │ (reads/edits your repo) │  (direct or SSH -L)  │  • OpenAI-compatible /v1 API │
  └─────────────────────────┘                      │  • GGUF weights + --jinja    │
                                                   │  • Optional DSpark drafter   │
                                                   └──────────────────────────────┘
```

## Supported Machines

| Machine | Hardware | Backend | Scheduler | Guide | Status |
|---|---|---|---|---|---|
| **LUMI-G** | 8× MI250X GCDs (512 GB HBM2e) | ROCm / HIP (`gfx90a`) | Slurm (`small-g` / `standard-g`) | [RUN_ON_LUMI.md](docs/RUN_ON_LUMI.md) | Verified |
| **Apple Silicon Mac** | Unified memory (M1–M4) | Metal | Local | `docs/RUN_ON_MAC.md` | Planned |
| **New site** | CUDA / ROCm / Metal | — | Slurm / Local | [machines/template](machines/template/README.md) | Starter |

## Quickstart (LUMI-G example)

```bash
git clone https://github.com/tbrandvik/ts_agent.git
cd ts_agent/machines/lumi
export LLM_PROJECT=project_XXXXXXXXX

# One-time setup
./install_llama_cpp.sh
./install_opencode.sh
./download_model.sh inkling2-small        # includes mmproj-BF16.gguf for vision
./download_model.sh inkling2-mini         # optional 22 GiB fast subagent model

# Serve on a compute node (single-model or dual-model Small + Mini on 1 node)
./serve.sh inkling2-small --time=24:00:00
LLM_SUBAGENT_MODEL=inkling2-mini ./serve.sh inkling2-small --time=24:00:00
```

Once the model finishes loading, `serve.sh` writes a user-only `opencode.json` (plus a laptop variant for SSH tunneling) and prints the exact `--standalone` command to start or resume `opencode` from a login node or your laptop.

## Repository Layout

- **`common/`** — Machine-agnostic model presets ([models.sh](common/models.sh)), resumable Hugging Face GGUF downloader ([download_model.sh](common/download_model.sh)), OS/arch-aware `opencode` installer ([install_opencode.sh](common/install_opencode.sh)), client config writer ([client_config.sh](common/client_config.sh)), and end-to-end agent smoke test ([smoke_test.sh](common/smoke_test.sh)).
- **`machines/<site>/`** — Site-specific module stacks, `llama.cpp` build flags, scheduler submission scripts, and storage layout.
- **`docs/`** — Operational runbooks and reference guides:
  - [RUN_ON_LUMI.md](docs/RUN_ON_LUMI.md) — LUMI-G (MI250X / ROCm / Lustre)
  - [MODELS.md](docs/MODELS.md) — Curated open-weight coding models, VRAM budgets, samplers, and `reasoning_effort`
  - [CONCEPTS.md](docs/CONCEPTS.md) — Why `llama.cpp` + `opencode`, KV cache math, quantization, and speculative decoding
  - [SECURITY.md](docs/SECURITY.md) — Multi-tenant HPC networking, per-job API keys, and SSH tunneling

## Adding a Machine

Every site only needs four small files in `machines/<site>/` (`env.sh`, `install_llama_cpp.sh`, `serve.sh`, and optionally `serve_job.sh`) plus a `docs/RUN_ON_<SITE>.md` runbook with measured numbers from [common/smoke_test.sh](common/smoke_test.sh). See [machines/template/README.md](machines/template/README.md).
