#!/bin/bash
# Slurm batch script behind serve.sh; not meant to be submitted by hand.
# Expects LLM_RECIPE, LLM_REPO_ROOT, LLM_PRESET, and LLM_RUNS in the environment.
set -euo pipefail
source "$LLM_RECIPE/env.sh"
source "$LLM_REPO_ROOT/common/models.sh"
llm_load_modules
llm_preset "$LLM_PRESET"

# Port derived from the job id so jobs sharing a small-g node do not clash
# (serve.sh computes the same value).
PORT=$((20000 + SLURM_JOB_ID % 20000))

# --load-mode none: the default mmap load stalls on LUMI. Most of the
# weights upload, then ROCm hangs in a device copy from the memory-mapped
# Lustre file (seen with GLM-5.3-Flash: 2 h without finishing vs 4 min unmapped).
# LLM_PARALLEL (default 1): set to 4 to give opencode parent + 3 parallel
# subagents dedicated 128k KV-cache slots without cache thrashing.
PARALLEL=${LLM_PARALLEL:-1}
TOTAL_CTX=$((MODEL_CTX * PARALLEL))

CMD=(
    "$LLM_ENV/llama.cpp/bin/llama-server"
    --model "$MODEL_DIR/$MODEL_FILE"
    --alias "$MODEL_ID"
    --host 0.0.0.0
    --port "$PORT"
    --api-key-file "$LLM_RUNS/$SLURM_JOB_ID/api_key"
    --n-gpu-layers 999
    --ctx-size "$TOTAL_CTX"
    --parallel "$PARALLEL"
    --jinja
    --load-mode none
    "${MODEL_ARGS[@]}"
)

# Optional multimodal vision projector (--mmproj) when bundled with the preset
# and present on disk (lets opencode inspect PNG plots/screenshots directly).
if [ "${LLM_NO_VISION:-0}" != 1 ] && [ -n "${MODEL_MMPROJ:-}" ] && [ -f "$MODEL_DIR/$MODEL_MMPROJ" ]; then
    CMD+=(--mmproj "$MODEL_DIR/$MODEL_MMPROJ")
fi

# Optional speculative decoding (e.g. DSpark for Inkling 2) when requested via
# LLM_WITH_DRAFT=1 and the draft GGUF has been downloaded.
if [ "${LLM_WITH_DRAFT:-0}" = 1 ] && [ -n "${MODEL_DRAFT_FILE:-}" ]; then
    DRAFT_PATH="$MODEL_DIR/$MODEL_DRAFT_FILE"
    if [ -f "$DRAFT_PATH" ]; then
        CMD+=(--model-draft "$DRAFT_PATH" --n-gpu-layers-draft 999 "${MODEL_DRAFT_ARGS[@]}")
    else
        echo "Warning: LLM_WITH_DRAFT=1 but draft model not found at $DRAFT_PATH; continuing without draft." >&2
    fi
fi

# Append any caller-supplied experimental flags (word-split intentionally).
if [ -n "${LLM_EXTRA_ARGS:-}" ]; then
    # shellcheck disable=SC2206
    EXTRA=( $LLM_EXTRA_ARGS )
    CMD+=("${EXTRA[@]}")
fi

exec srun "${CMD[@]}"
