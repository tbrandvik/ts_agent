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
#   MODEL_MMPROJ      Optional vision projector filename inside MODEL_DIR (--mmproj)
#   MODEL_DRAFT_REPO  Optional HF repo for a speculative draft model
#   MODEL_DRAFT_FILE  Optional filename inside MODEL_DIR for the draft model
#   MODEL_DRAFT_ARGS  Optional bash array of extra flags when draft model is enabled

llm_preset() {
    local preset=$1
    # Inkling 2's effort map is non-linear (low=0.2, medium=0.7, high=0.9).
    # Defaulting to low avoids heavy thinking overhead on routine tool calls
    # (~1.7x-2.2x faster end-to-end agent turns); set LLM_REASONING_EFFORT=medium
    # or high for harder planning/debugging sessions.
    local reasoning=${LLM_REASONING_EFFORT:-low}

    MODEL_MMPROJ=""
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
        MODEL_PATTERN='^(UD-Q4_K_XL/|mmproj-BF16\.gguf$)'
        MODEL_FILE=UD-Q4_K_XL/Inkling-2-Small-UD-Q4_K_XL-00001-of-00009.gguf
        MODEL_MMPROJ=mmproj-BF16.gguf
        MODEL_VRAM_GB=384
        MODEL_CTX=${LLM_CTX:-131072}
        MODEL_ARGS=(
            -fa on
            -ub 2048
            --no-reasoning-preserve
            --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0
            --chat-template-kwargs "{\"reasoning_effort\":\"${reasoning}\"}"
        )
        # Note: community Inkling-2-Small DSpark GGUFs padded to 201024 fail
        # llama.cpp's vocab check (#33091). A native Q8_0 DSpark converted via
        # convert_hf_to_gguf.py --dspark works, but on 8x MI250X -sm layer it
        # did not beat plain rocWMMA + -ub 2048 (25.6 vs 25.1 t/s avg decode).
        ;;
    inkling2-small-q8)
        # Inkling-2-Small Q8_0 (~386.5 GB): bit-exact NVFP4 experts + 8-bit rest
        # (98.1% top-1 agreement vs lossless, KLD 0.0027). Fits an 8x 64 GB node
        # with ~125 GB headroom (KV cache is ~4.2 GB at 128k thanks to 40/48 SWA layers).
        MODEL_ID=inkling-2-small-q8
        MODEL_REPO=unsloth/Inkling-2-Small-GGUF
        MODEL_PATTERN='^(Q8_0/|mmproj-BF16\.gguf$)'
        MODEL_FILE=Q8_0/Inkling-2-Small-Q8_0-00001-of-00009.gguf
        MODEL_MMPROJ=mmproj-BF16.gguf
        MODEL_VRAM_GB=420
        MODEL_CTX=${LLM_CTX:-131072}
        MODEL_ARGS=(
            -fa on
            -ub 2048
            --no-reasoning-preserve
            --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0
            --chat-template-kwargs "{\"reasoning_effort\":\"${reasoning}\"}"
        )
        # Note: community Inkling-2-Small DSpark GGUFs padded to 201024 fail
        # llama.cpp's vocab check (#33091). A native Q8_0 DSpark converted via
        # convert_hf_to_gguf.py --dspark works, but on 8x MI250X -sm layer it
        # did not beat plain rocWMMA + -ub 2048 (25.6 vs 25.1 t/s avg decode).
        ;;
    inkling2-mini)
        # Inkling-2-Mini (26.4B total / 5.4B active looped MoE).
        # Fits a single 32-64 GB GPU or Apple Silicon Mac.
        MODEL_ID=inkling-2-mini
        MODEL_REPO=unsloth/Inkling-2-Mini-GGUF
        MODEL_PATTERN='^(Inkling-2-Mini-UD-Q8_K_XL\.gguf|mmproj-BF16\.gguf)$'
        MODEL_FILE=Inkling-2-Mini-UD-Q8_K_XL.gguf
        MODEL_MMPROJ=mmproj-BF16.gguf
        MODEL_VRAM_GB=32
        MODEL_CTX=${LLM_CTX:-131072}
        MODEL_ARGS=(
            -fa on
            -ub 2048
            --no-reasoning-preserve
            --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0
            --chat-template-kwargs "{\"reasoning_effort\":\"${reasoning}\"}"
        )
        # See note on ggml-org/llama.cpp#33091 before enabling DSpark drafter.
        ;;
    deepseek-v4.1-flash)
        # DeepSeek-V4.1-Flash-1017 (UD-Q8_K_XL): ~330 GiB VRAM across 8x 64 GiB
        # GPUs + 151 GiB external Q6_K Engram table (--ple avoids the MXFP8
        # f8_e4m3 scale check in stock llama.cpp v1.1.1).
        # --lazy-mode off --no-host loads the 151 GiB Engram table sequentially
        # into regular host CPU RAM once at startup (~176/503 GiB RAM on LUMI
        # standard-g) instead of lazy per-token Lustre reads (18x faster decode:
        # 1.3 -> 23.5 t/s, no /dev/shm staging required).
        MODEL_ID=deepseek-v4.1-flash-1017
        MODEL_REPO=unsloth/DeepSeek-V4.1-Flash-1017-GGUF
        MODEL_PATTERN='^(UD-Q8_K_XL/|engram/DeepSeek-V4\.1-Flash-1017-engram-Q6_K\.gguf_file$|mmproj-BF16\.gguf$)'
        MODEL_FILE=UD-Q8_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00001-of-00009.gguf
        MODEL_MMPROJ=mmproj-BF16.gguf
        MODEL_VRAM_GB=384
        MODEL_CTX=${LLM_CTX:-131072}
        MODEL_ARGS=(
            -fa on
            -ub 2048
            --lazy-mode off
            --no-host
            --no-reasoning-preserve
            --ple "${LLM_MODELS:?LLM_MODELS is unset}/${MODEL_ID}/engram/DeepSeek-V4.1-Flash-1017-engram-Q6_K.gguf_file"
            --temp 1.0 --top-p 1.0
        )
        # Opt-in via LLM_WITH_DRAFT=1 (reaches ~28.9 t/s / 89% accept on synth
        # decode, but currently hits a ROCm GPU memory fault on multi-turn slot
        # reuse in llama.cpp v1.1.1 — leave off by default on AMD GPUs).
        MODEL_DRAFT_REPO=unsloth/DeepSeek-V4.1-Flash-1017-GGUF
        MODEL_DRAFT_FILE=dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf
        MODEL_DRAFT_ARGS=(--spec-type draft-dspark --spec-draft-n-max 3 -ngld 999)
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
        echo "Available presets: inkling2-small, inkling2-small-q8, inkling2-mini, deepseek-v4.1-flash, glm-flash, qwen" >&2
        return 1
        ;;
    esac

    MODEL_DIR="${LLM_MODELS:?LLM_MODELS is unset}/$MODEL_ID"
}
