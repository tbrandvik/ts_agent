#!/bin/bash
# Slurm batch script behind serve.sh; not meant to be submitted by hand.
# Expects LLM_RECIPE, LLM_REPO_ROOT, LLM_PRESET, and LLM_RUNS in the environment.
# Optional: LLM_SUBAGENT_MODEL=<preset> runs the main model on GCDs 0-6 (PORT)
# and a fast dedicated subagent model (e.g. inkling2-mini) on GCD 7 (PORT+1).
set -euo pipefail
source "$LLM_RECIPE/env.sh"
source "$LLM_REPO_ROOT/common/models.sh"
llm_load_modules

# Port derived from the job id so jobs sharing a small-g node do not clash
# (serve.sh computes the same value).
PORT=$((20000 + SLURM_JOB_ID % 20000))

build_server_cmd() {
    local preset=$1 port=$2 parallel=$3
    llm_preset "$preset"
    local total_ctx=$((MODEL_CTX * parallel))

    CMD=(
        "$LLM_ENV/llama.cpp/bin/llama-server"
        --model "$MODEL_DIR/$MODEL_FILE"
        --alias "$MODEL_ID"
        --host 0.0.0.0
        --port "$port"
        --api-key-file "$LLM_RUNS/$SLURM_JOB_ID/api_key"
        --n-gpu-layers 999
        --ctx-size "$total_ctx"
        --parallel "$parallel"
        --jinja
        --load-mode none
        "${MODEL_ARGS[@]}"
    )

    # Optional multimodal vision projector (--mmproj) when bundled with the preset
    # and present on disk (lets opencode inspect PNG plots/screenshots directly).
    if [ "${LLM_NO_VISION:-0}" != 1 ] && [ -n "${MODEL_MMPROJ:-}" ] && [ -f "$MODEL_DIR/$MODEL_MMPROJ" ]; then
        CMD+=(--mmproj "$MODEL_DIR/$MODEL_MMPROJ")
    fi

    # Optional speculative decoding when requested via LLM_WITH_DRAFT=1.
    if [ "${LLM_WITH_DRAFT:-0}" = 1 ] && [ -n "${MODEL_DRAFT_FILE:-}" ]; then
        local draft_path="$MODEL_DIR/$MODEL_DRAFT_FILE"
        if [ -f "$draft_path" ]; then
            CMD+=(--model-draft "$draft_path" --n-gpu-layers-draft 999 "${MODEL_DRAFT_ARGS[@]}")
        else
            echo "Warning: LLM_WITH_DRAFT=1 but draft model not found at $draft_path; continuing without draft." >&2
        fi
    fi
}

if [ -n "${LLM_SUBAGENT_MODEL:-}" ]; then
    # Dual-model single-node mode on standard-g (8 GCDs):
    #   GCDs 0-6 -> primary model (PORT); equal 7-GCD split keeps every GCD
    #               <= 61.7 / 64 GiB with Inkling-2-Small + mmproj + 2 slots.
    #   GCD  7   -> fast subagent model (PORT+1) with 4 parallel slots.
    MAIN_PARALLEL=${LLM_PARALLEL:-2}
    SUB_PARALLEL=${LLM_SUBAGENT_PARALLEL:-4}
    SUB_PORT=$((PORT + 1))

    build_server_cmd "$LLM_PRESET" "$PORT" "$MAIN_PARALLEL"
    MAIN_CMD=("${CMD[@]}")
    if [ -n "${LLM_TENSOR_SPLIT:-}" ]; then
        MAIN_CMD+=(--tensor-split "$LLM_TENSOR_SPLIT")
    fi
    if [ -n "${LLM_EXTRA_ARGS:-}" ]; then
        # shellcheck disable=SC2206
        EXTRA=( $LLM_EXTRA_ARGS )
        MAIN_CMD+=("${EXTRA[@]}")
    fi

    build_server_cmd "$LLM_SUBAGENT_MODEL" "$SUB_PORT" "$SUB_PARALLEL"
    SUB_CMD=("${CMD[@]}")

    PIDS=()
    trap 'for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done' EXIT INT TERM

    ROCR_VISIBLE_DEVICES=0,1,2,3,4,5,6 "${MAIN_CMD[@]}" &
    PIDS+=($!)
    ROCR_VISIBLE_DEVICES=7 "${SUB_CMD[@]}" &
    PIDS+=($!)

    wait -n "${PIDS[@]}"
    exit $?
fi

# Single-model mode.
# --load-mode none: the default mmap load stalls on LUMI (ROCm hangs in a
# device copy from the memory-mapped Lustre file).
PARALLEL=${LLM_PARALLEL:-1}
build_server_cmd "$LLM_PRESET" "$PORT" "$PARALLEL"

if [ -n "${LLM_EXTRA_ARGS:-}" ]; then
    # shellcheck disable=SC2206
    EXTRA=( $LLM_EXTRA_ARGS )
    CMD+=("${EXTRA[@]}")
fi

exec srun "${CMD[@]}"
