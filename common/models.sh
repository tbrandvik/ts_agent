# Shared model presets for offline open-weight coding agents.
# Source, do not execute. Expects LLM_MODELS to be set before calling llm_preset.
#
# Sets:
#   MODEL_ID          Short model identifier (used as directory name and API alias)
#   MODEL_REPO        Hugging Face repo holding the GGUF weights
#   MODEL_PATTERN     Regex selecting files in MODEL_REPO to download
#   MODEL_FILE        Path inside MODEL_DIR handed to llama-server (first shard if split)
#   MODEL_VRAM_GB     Approximate minimum total GPU VRAM / unified memory in GB
#   MODEL_CTX         Default context window in tokens
#   MODEL_ARGS        Bash array of model-specific llama-server flags (samplers, FA, etc.)
#   MODEL_DRAFT_REPO  Optional HF repo for a speculative draft model
#   MODEL_DRAFT_FILE  Optional filename inside MODEL_DIR for the draft model
#   MODEL_DRAFT_ARGS  Optional bash array of extra flags when draft model is enabled

llm_preset() {
    local preset=$1
    local reasoning=${LLM_REASONING_EFFORT:-medium}

    MODEL_DRAFT_REPO=""
    MODEL_DRAFT_FILE=""
    MODEL_DRAFT_ARGS=()
    MODEL_ARGS=()

    case "$preset" in
    inkling2-small)
        # Inkling-2-Small (594B total / 17B active MoE, native NVFP4, 1M max ctx).
        # UD-Q4_K_XL (~354 GB / 330 GiB) keeps the native NVFP4 experts bit-exact
        # (98.0% top-1 agreement vs lossless UD-Q8_K_XL, KLD 0.0029) while leaving
        # ~158 GB of VRAM headroom on an 8x 64 GB node.
        MODEL_ID=inkling-2-small-ud-q4
        MODEL_REPO=unsloth/Inkling-2-Small-GGUF
        MODEL_PATTERN='^UD-Q4_K_XL/'
        MODEL_FILE=UD-Q4_K_XL/Inkling-2-Small-UD-Q4_K_XL-00001-of-00009.gguf
        MODEL_VRAM_GB=384
        MODEL_CTX=${LLM_CTX:-131072}
        MODEL_ARGS=(
            -fa on
            --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0
            --chat-template-kwargs "{\"reasoning_effort\":\"${reasoning}\"}"
        )
        # DSpark drafter (needmorevramog/Inkling-2-Small-DSpark-GGUF) is currently
        # blocked in llama.cpp v1.1.1 by ggml-org/llama.cpp#33091 (vocab padding
        # check 200058 vs 201024 on markov_w1.weight). Re-enable once fixed.
        ;;
    inkling2-small-q8)
        # Inkling-2-Small Q8_0 (~386.5 GB): bit-exact NVFP4 experts + 8-bit rest
        # (98.1% top-1 agreement vs lossless, KLD 0.0027). Fits an 8x 64 GB node
        # with ~125 GB headroom (KV cache is ~4.2 GB at 128k thanks to 40/48 SWA layers).
        MODEL_ID=inkling-2-small-q8
        MODEL_REPO=unsloth/Inkling-2-Small-GGUF
        MODEL_PATTERN='^Q8_0/'
        MODEL_FILE=Q8_0/Inkling-2-Small-Q8_0-00001-of-00009.gguf
        MODEL_VRAM_GB=420
        MODEL_CTX=${LLM_CTX:-131072}
        MODEL_ARGS=(
            -fa on
            --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0
            --chat-template-kwargs "{\"reasoning_effort\":\"${reasoning}\"}"
        )
        # DSpark drafter (needmorevramog/Inkling-2-Small-DSpark-GGUF) is currently
        # blocked in llama.cpp v1.1.1 by ggml-org/llama.cpp#33091 (vocab padding
        # check 200058 vs 201024 on markov_w1.weight). Re-enable once fixed.
        ;;
    inkling2-mini)
        # Inkling-2-Mini (26.4B total / 5.4B active looped MoE).
        # Fits a single 32-64 GB GPU or Apple Silicon Mac.
        MODEL_ID=inkling-2-mini
        MODEL_REPO=unsloth/Inkling-2-Mini-GGUF
        MODEL_PATTERN='^Inkling-2-Mini-UD-Q8_K_XL\.gguf$'
        MODEL_FILE=Inkling-2-Mini-UD-Q8_K_XL.gguf
        MODEL_VRAM_GB=32
        MODEL_CTX=${LLM_CTX:-131072}
        MODEL_ARGS=(
            -fa on
            --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0
            --chat-template-kwargs "{\"reasoning_effort\":\"${reasoning}\"}"
        )
        # See note on ggml-org/llama.cpp#33091 before enabling DSpark drafter.
        ;;
    glm-flash)
        # GLM-5.3-Flash (320B MoE), 8-bit: ~318 GB across 8x 64 GB GPUs.
        MODEL_ID=glm-5.3-flash
        MODEL_REPO=unsloth/GLM-5.3-Flash-GGUF
        MODEL_PATTERN='^Q8_0/'
        MODEL_FILE=Q8_0/GLM-5.3-Flash-Q8_0-00001-of-00008.gguf
        MODEL_VRAM_GB=384
        MODEL_CTX=${LLM_CTX:-131072}
        MODEL_ARGS=(--temp 1.0 --top-p 0.95)
        ;;
    qwen)
        # Qwen3.8-27B, 8-bit: ~30 GB on a single 48-64 GB GPU.
        MODEL_ID=qwen3.8-27b
        MODEL_REPO=unsloth/Qwen3.8-27B-GGUF
        MODEL_PATTERN='^Qwen3\.8-27B-UD-Q8_K_XL\.gguf$'
        MODEL_FILE=Qwen3.8-27B-UD-Q8_K_XL.gguf
        MODEL_VRAM_GB=48
        MODEL_CTX=${LLM_CTX:-131072}
        MODEL_ARGS=(--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0)
        ;;
    *)
        echo "Unknown model preset '$preset'" >&2
        echo "Available presets: inkling2-small, inkling2-small-q8, inkling2-mini, glm-flash, qwen" >&2
        return 1
        ;;
    esac

    MODEL_DIR="${LLM_MODELS:?LLM_MODELS is unset}/$MODEL_ID"
}
