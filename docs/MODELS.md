# Model Presets

All presets live in [common/models.sh](../common/models.sh) and are shared across every machine recipe.

| Preset | Model | Quant | Weights | Min VRAM | Default Context | Notes |
|---|---|---|---:|---:|---:|---|
| `inkling2-small` | Inkling-2-Small (594B / 17B active) | `UD-Q4_K_XL` | 330 GiB (354 GB) | ~384 GB | 131,072 | Bit-exact native NVFP4 experts; verified on LUMI `standard-g` |
| `inkling2-small-q8` | Inkling-2-Small (594B / 17B active) | `Q8_0` | 387 GB | ~420 GB | 131,072 | Bit-exact native NVFP4 experts + 8-bit rest |
| `inkling2-mini` | Inkling-2-Mini (26.4B / 5.4B active, looped) | `UD-Q8_K_XL` | 21 GB | ~32 GB | 131,072 | Single GPU or Apple Silicon Mac |
| `deepseek-v4.1-flash` | DeepSeek-V4.1-Flash-1017 (MoE + Engram) | `UD-Q8_K_XL` + `Q6_K` Engram | 473 + 151 GiB | ~384 GB VRAM + 180 GB RAM | 131,072 | Verified on LUMI `standard-g`; uses `--lazy-mode off --no-host` to keep Engram in host RAM (23.5 t/s decode) |
| `glm-flash` | GLM-5.3-Flash (320B MoE) | `Q8_0` | 318 GB | ~384 GB | 131,072 | Verified on LUMI `standard-g` |
| `qwen` | Qwen3.8-27B | `UD-Q8_K_XL` | 30 GB | ~48 GB | 131,072 | Verified on LUMI `small-g` (1 GCD) |

*Note on Inkling 2 DSpark speculative decoding:* `serve_job.sh` supports `LLM_WITH_DRAFT=1`, and a native `Q8_0` DSpark drafter converted with `llama.cpp`'s `convert_hf_to_gguf.py --dspark` loads cleanly (community GGUFs padded to 201024 fail `#33091`). However, on 8× MI250X `-sm layer`, DSpark did not beat plain `rocWMMA` + `-ub 2048` on end-to-end coding agent wall-clock time (see [RUN_ON_LUMI.md](RUN_ON_LUMI.md)).

## Tuning Knobs

Override defaults with environment variables before invoking `serve.sh`:

- **`LLM_CTX`** — Override per-slot context window (e.g. `LLM_CTX=262144 ./serve.sh inkling2-small`).
- **`LLM_PARALLEL`** — Number of concurrent `llama-server` slots (default `1`). Set `LLM_PARALLEL=4` to let `opencode` fan out parallel subagents across multiple slots (total `--ctx-size` scales to `LLM_CTX * LLM_PARALLEL`; Inkling 2's SWA-1024 layers keep 4×128k KV cache at ~17 GiB).
- **`LLM_SUBAGENT_MODEL`** — Dual-model single-node mode on LUMI `standard-g` (e.g. `LLM_SUBAGENT_MODEL=inkling2-mini`): runs the primary model (`inkling2-small`) on GCDs 0–6 and a fast dedicated subagent model (`inkling2-mini` with `--parallel 4`) on GCD 7, wiring `opencode`'s `explore` subagents and `small_model` (titles/compaction) to GCD 7 with zero contention. Set `LLM_SUBAGENT_GENERAL=1` to also route `general` subagents to the mini model.
- **`LLM_REASONING_EFFORT`** — For Inkling 2 presets: `none`, `minimal`, `low` (default, 0.2), `medium` (0.7), `high` (0.9), or `xhigh` (0.99). `low` avoids long thinking blocks on routine tool calls (~1.7×–2.2× faster end-to-end turns); raise to `medium` or `high` for harder architecture/debugging sessions.
- **`LLM_WITH_DRAFT=1`** — Load the preset's speculative drafter (download first with `./download_model.sh <preset> --with-draft`).
- **`LLM_NO_VISION=1`** — Disable loading the preset's multimodal projector (`mmproj-BF16.gguf`, enabled automatically when present so `opencode` can read plots/images).
- **`LLM_EXTRA_ARGS`** — Append arbitrary `llama-server` flags for experiments (e.g. `LLM_EXTRA_ARGS="--ubatch-size 512"`).

## Adding a Preset

Add a new `case` entry in [common/models.sh](../common/models.sh) with:
- `MODEL_ID` (directory name and API model alias)
- `MODEL_REPO`, `MODEL_PATTERN`, `MODEL_FILE`
- `MODEL_VRAM_GB`, `MODEL_CTX`
- `MODEL_ARGS` (bash array of sampler/backend flags)
- Optional `MODEL_DRAFT_REPO`, `MODEL_DRAFT_FILE`, `MODEL_DRAFT_ARGS`
