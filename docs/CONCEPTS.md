# Concepts & Design Choices

## Why `llama.cpp` + `opencode`

- **Single portable stack:** `llama.cpp` builds natively from source on AMD ROCm/HIP (LUMI MI250X), NVIDIA CUDA (GH200/H100/A100), and Apple Metal (M-series Macs) with no container runtime required.
- **Standard OpenAI-compatible API:** `llama-server` exposes `/v1/chat/completions` with Jinja chat templates (`--jinja`) and tool-call parsing, which `opencode` talks to via `@ai-sdk/openai-compatible`.
- **Single-user agent workload:** Interactive coding agents are latency-bound (batch size = 1, long prompt prefix reuse via KV cache). `llama.cpp`'s single-slot (`--parallel 1`) LCP prefix caching excels here—re-evaluating only the new tool output each turn rather than the full 10k–100k token conversation.

## Memory Budget: Weights + KV Cache + Compute Buffers

Total GPU memory needed is roughly:

```text
Total VRAM ≈ Model weights + KV cache + Compute buffers (~5–15% headroom)
```

### KV Cache Sizing

For standard full-attention GQA models, F16 KV cache per token is:

$$\text{bytes/token} = 2 \text{ (K+V)} \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times 2 \text{ (F16)}$$

Hybrid sliding-window attention (SWA) models drastically reduce this. For example, **Inkling-2-Small** has 48 layers, of which 40 use a 1024-token sliding window and only **8 are global layers** (`n_kv_heads=8`, `head_dim=128`):
- Global layers: $2 \times 8 \times 8 \times 128 \times 2 = 32\text{ KiB/token}$ → **~4.0 GiB at 128k context**, **~8.0 GiB at 256k**.
- Local SWA-1024 layers: fixed **~160 MiB** regardless of context length.

Because the KV cache is already small on hybrid/SWA models, keeping the default **F16 KV cache** avoids the decode dequantization slowdown of `-ctk q4_0` / `-ctk q8_0` while preserving full attention precision.

## Quantization Strategy

- **Native FP4 models (e.g. Inkling-2-Small):** Trained natively in `NVFP4`. Unsloth's `UD-Q4_K_XL` and `Q8_0` keep all native NVFP4 experts bit-exact (with per-expert scales) and only vary the non-expert weights, giving ~98.0–98.1% top-1 token agreement with the lossless BF16-rest reference (`KLD < 0.003`).
- **Standard BF16-trained models (e.g. GLM-5.3-Flash, Qwen3.8-27B):** When you have abundant HPC VRAM (64–512 GB), `Q8_0` / `UD-Q8_K_XL` gives essentially lossless quality and avoids low-bit dequantization overhead.

## Speculative Decoding (DSpark / MTP)

Large MoE models are memory-bandwidth bound during token generation. Models that ship a matched multi-token prediction drafter (such as Inkling 2's 5-layer **DSpark** head) can verify multiple drafted tokens per target forward pass:
- Mathematically **lossless**—the target model verifies every drafted token.
- Especially effective for coding agents (refactoring, diffs, boilerplate, and structured tool calls routinely hit 70–80% acceptance).
- Enabled via `LLM_WITH_DRAFT=1` after downloading with `--with-draft`.
