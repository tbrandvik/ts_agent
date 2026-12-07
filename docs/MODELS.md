# Model Presets

All presets live in [common/models.sh](../common/models.sh) and are shared across every machine recipe.

| Preset | Model | Quant | Weights | Min VRAM | Default Context | Notes |
|---|---|---|---:|---:|---:|---|
| `inkling2-small` | Inkling-2-Small (594B / 17B active) | `UD-Q4_K_XL` | 330 GiB (354 GB) | ~384 GB | 131,072 | Bit-exact native NVFP4 experts; verified on LUMI `standard-g` |
| `inkling2-small-q8` | Inkling-2-Small (594B / 17B active) | `Q8_0` | 387 GB | ~420 GB | 131,072 | Bit-exact native NVFP4 experts + 8-bit rest |
| `inkling2-mini` | Inkling-2-Mini (26.4B / 5.4B active, looped) | `UD-Q8_K_XL` | 21 GB | ~32 GB | 131,072 | Single GPU or Apple Silicon Mac |
| `glm-flash` | GLM-5.3-Flash (320B MoE) | `Q8_0` | 318 GB | ~384 GB | 131,072 | Verified on LUMI `standard-g` |
| `qwen` | Qwen3.8-27B | `UD-Q8_K_XL` | 30 GB | ~48 GB | 131,072 | Verified on LUMI `small-g` (1 GCD) |

*Note on Inkling 2 DSpark speculative decoding:* `serve_job.sh` supports `LLM_WITH_DRAFT=1`, but Inkling 2 DSpark GGUFs currently hit an upstream tensor-shape check bug (`ggml-org/llama.cpp#33091`, padded vocab 201024 vs unpadded 200058). Drafter presets will be re-enabled once fixed in `llama.cpp`.

## Tuning Knobs

Override defaults with environment variables before invoking `serve.sh`:

- **`LLM_CTX`** — Override context window (e.g. `LLM_CTX=262144 ./serve.sh inkling2-small`).
- **`LLM_REASONING_EFFORT`** — For Inkling 2 presets: `none`, `minimal`, `low`, `medium` (default), `high`, or `xhigh`. `medium` or `low` keeps interactive tool-calling loops snappy; use `high` for harder architecture/debugging sessions.
- **`LLM_WITH_DRAFT=1`** — Load the preset's speculative drafter (download first with `./download_model.sh <preset> --with-draft`).
- **`LLM_EXTRA_ARGS`** — Append arbitrary `llama-server` flags for experiments (e.g. `LLM_EXTRA_ARGS="--ubatch-size 512"`).

## Adding a Preset

Add a new `case` entry in [common/models.sh](../common/models.sh) with:
- `MODEL_ID` (directory name and API model alias)
- `MODEL_REPO`, `MODEL_PATTERN`, `MODEL_FILE`
- `MODEL_VRAM_GB`, `MODEL_CTX`
- `MODEL_ARGS` (bash array of sampler/backend flags)
- Optional `MODEL_DRAFT_REPO`, `MODEL_DRAFT_FILE`, `MODEL_DRAFT_ARGS`
