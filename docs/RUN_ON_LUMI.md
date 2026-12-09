# Running Offline Agents on LUMI-G

Serve open-weight coding models on LUMI-G (AMD MI250X / `gfx90a`) with `llama.cpp` (HIP backend) and connect [opencode](https://opencode.ai) from a LUMI login node or from your laptop over an SSH tunnel.

Each LUMI-G node provides four MI250X modules—**eight Graphics Compute Dies (GCDs) with 64 GB HBM2e each (512 GB total)**. Slurm counts each GCD as one GPU: small models use `small-g` (billed per GCD), while full-node MoE models use `standard-g` (exclusive 8-GCD node).

## Storage and Account Setup

Set your LUMI project before running any script:

```bash
export LLM_PROJECT=project_XXXXXXXXX
```

If your GPU billing account differs from your storage project, also set `export LLM_ACCOUNT=project_YYYYYYYYY`.

The recipe splits files across LUMI's three filesystems deliberately:

| Purpose | Default path | Filesystem | Why |
|---|---|---|---|
| `llama.cpp` + `opencode` binaries | `/projappl/$LLM_PROJECT/llm_env_lumi` | `/projappl` | Small (~200 MB), shared across nodes, quota-limited (50 GB). |
| Model GGUF weights | `/scratch/$LLM_PROJECT/llm_models/<model>` | `/scratch` | Large (30–400 GB), fast parallel reads on compute nodes. |
| Slurm logs & build tree | `/scratch/$LLM_PROJECT/llm_runs`, `llm_build_tmp` | `/scratch` | Ephemeral build/log data. |
| Per-job API key & `opencode` configs | `$HOME/.llm_runs/<jobid>` | `$HOME` | Written only from login nodes—avoids Lustre metadata hangs during compute-node I/O. |

## One-Time Setup

Run these on a LUMI login node:

```bash
export LLM_PROJECT=project_XXXXXXXXX
cd machines/lumi

./install_llama_cpp.sh                   # ~10 min, builds HIP backend for gfx90a
./install_opencode.sh                    # downloads prebuilt linux-x64 binary
./download_model.sh inkling2-small       # resumable (--http1.1, ~330 GiB)
```

The build loads `LUMI/25.03`, `partition/G`, `PrgEnv-gnu`, `rocm/6.3.4`, and `buildtools`, and compiles `llama.cpp` with:
- `-DGGML_HIP=ON -DGPU_TARGETS=gfx90a` — targets MI250X directly (CDNA2 MFMA FlashAttention, `GGML_HIP_MMQ_MFMA`, and `GGML_HIP_GRAPHS` are enabled automatically in `llama.cpp >= v1.1.1`).
- `-DGGML_NATIVE=OFF` — LUMI login and compute nodes use different EPYC CPUs; native host tuning on a login node can trap with `SIGILL` on compute nodes.
- `-DCMAKE_INSTALL_RPATH='$ORIGIN/../lib64'` — binaries locate their own shared libraries without `LD_LIBRARY_PATH`.

## Serving and Connecting

```bash
cd machines/lumi
./serve.sh inkling2-small                # or: inkling2-small-q8, inkling2-mini, glm-flash, qwen
```

Extra arguments are forwarded directly to `sbatch` (default walltime is `08:00:00`):

```bash
./serve.sh inkling2-small --time=24:00:00
LLM_REASONING_EFFORT=medium ./serve.sh inkling2-small   # default is low (0.2); medium is 0.7
LLM_PARALLEL=4 ./serve.sh inkling2-small                # 4x 128k slots for parallel opencode subagents
LLM_SUBAGENT_MODEL=inkling2-mini ./serve.sh inkling2-small --time=24:00:00  # Dual-model: Small (GCDs 0-6) + Mini (GCD 7)
```

`serve.sh` submits the job, waits for `/health` to return `200`, generates user-only (`umask 077`) `opencode` configs in `$HOME/.llm_runs/<jobid>`, and prints the exact commands for both connection modes:

- **From a LUMI login node:**
  ```bash
  OPENCODE_CONFIG=$HOME/.llm_runs/<jobid>/opencode.json /projappl/$LLM_PROJECT/llm_env_lumi/opencode/bin/opencode --standalone
  ```
- **From your laptop (with `opencode` installed locally):**
  ```bash
  scp lumi:~/.llm_runs/<jobid>/opencode.laptop.json ./opencode.lumi.json
  ssh -N -L <port>:<nidXXXXXX>:<port> lumi &
  OPENCODE_CONFIG=./opencode.lumi.json opencode --standalone
  ```

To **resume an existing conversation** after restarting the Slurm server (new job ID / node / port), pass `-c` (continue last session in the current directory) or `-s <session_id>` (list IDs with `opencode session list`):

```bash
OPENCODE_CONFIG=$HOME/.llm_runs/<new_jobid>/opencode.json /projappl/$LLM_PROJECT/llm_env_lumi/opencode/bin/opencode --standalone -c
```

Always keep `--standalone` when pointing `opencode` at per-job configs (see Gotcha #9 below). Generated configs include a `600000 ms` (10 min) HTTP timeout so resuming large (~100k-token) sessions over a cold KV cache does not time out. Reprint instructions for an active job at any time with `./serve.sh connect <jobid>`, and stop the server with `scancel <jobid>`.

### Dual-Model Mode (`Inkling-2-Small` + `Inkling-2-Mini`) & `opencode` Tips

On an 8-GCD `standard-g` node, `LLM_SUBAGENT_MODEL=inkling2-mini` runs both models simultaneously on separate physical GCDs at zero extra billing cost:
- **GCDs 0–6 (`:PORT`):** `Inkling-2-Small` + vision (`mmproj-BF16.gguf`) for your main `build`/`plan` session (`~26.8 tok/s`).
- **GCD 7 (`:PORT+1`):** `Inkling-2-Mini` + vision with 4 parallel slots (`1,444 tok/s` prefill, `40 tok/s` single / `63.5 tok/s` 4-way combined).

How to make the most of it inside `opencode` (`v2.4.5`, leader key **`Ctrl+X`**):
- **Automatic background offload (`small_model`):** Session titles, summaries, and context compaction run on `Inkling-2-Mini` automatically without touching `Inkling-2-Small`'s GPUs.
- **Parallel subagents (`explore`):** Nudge `Inkling-2-Small` to delegate searches (e.g. *"Use parallel `explore` subagents to inspect X, Y, and Z"*) or invoke `@explore <question>` directly. Each subagent starts with a tiny ~2k-token context (~2 s prefill) and runs on GCD 7.
- **Switching models mid-session:** Press **`Ctrl+X` then `m`** (or **`F2`**) to flip between `inkling-2-small-ud-q4` and `inkling-2-mini`. Keep `Inkling-2-Small` active for complex debugging/plotting and use `Mini` for fast searches and simple edits.
- **Seeing more of what `opencode` is doing:**
  - **`Ctrl+P`** (Command Palette) → `Cycle transcript verbosity` (expand full tool outputs), `Toggle related tool call grouping` (show every read/grep individually), `Toggle thinking blocks visibility`.
  - **`Ctrl+X` then `b`** (sidebar: context %, files, todos), **`Ctrl+X` then `t`** (terminal pane), **`Ctrl+X` then `c`** (compact long context), **`Ctrl+X` then `u`** (undo last turn).
  - **`Down` / `Left` / `Right` / `Up`** to jump into and inspect running child subagent sessions live.
- **Live tok/s & slot monitor (in a second terminal):**
  ```bash
  srun --jobid=<jobid> --overlap --ntasks=1 tail -f /scratch/$LLM_PROJECT/llm_runs/slurm-<jobid>.out
  ```
- **Optional bleeding-edge build:** `install_llama_cpp.sh` pins `LLAMA_REF=v1.1.1` by default; pass `LLAMA_REF=master ./install_llama_cpp.sh` to pick up newer upstream HIP/Inkling commits.

## Verified Models and Benchmarks

Every entry below was verified end-to-end through `opencode run` on a file read-and-edit task:

| Preset | Model | Quant | Weights | Allocation | VRAM used | Load time | 14.4k Prefill | Generation | Date |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `inkling2-small` | Inkling-2-Small (594B MoE / 17B active) | `UD-Q4_K_XL` + `mmproj` | 331 GiB | `standard-g` (7–8 GCDs) | 354 / 512 GiB | 3m 55s | **579–581 tok/s** (`-ub 2048`) | **26.8 tok/s** (36.5 combined @ `-np 4`) | 2026-12-08 |
| `inkling2-mini` | Inkling-2-Mini (26.4B / 5.4B active, looped) | `UD-Q8_K_XL` + `mmproj` | 22 GiB | `small-g` (1 GCD) or GCD 7 | 41.7 / 64 GiB (`-np 4`) | **49 s** | **1,444 tok/s** | **40.0 tok/s** (**63.5 combined @ `-np 4`**) | 2026-12-08 |
| `deepseek-v4.1-flash` | DeepSeek-V4.1-Flash-1017 (MoE + Engram) | `UD-Q8_K_XL` + `Q6_K` Engram | 473 + 151 GiB | `standard-g` (8 GCDs) | 330 / 512 GiB (+176 GiB RAM) | 7m 09s | **374 tok/s** (`--lazy-mode off --no-host`) | **23.5 tok/s** (23.1 agent avg) | 2026-12-08 |
| `glm-flash` | GLM-5.3-Flash (320B MoE) | `Q8_0` | 318 GB | `standard-g` (8 GCDs) | — | ~4 min | ~1000 tok/s | ~24 tok/s | 2026-11-19 |
| `qwen` | Qwen3.8-27B | `UD-Q8_K_XL` | 30 GB | `small-g` (1 GCD) | — | <1 min | ~890 tok/s | ~28 tok/s | 2026-11-19 |

### MI250X Optimization Bake-Off (`Inkling-2-Small UD-Q4_K_XL`, `standard-g`)

All variants below were benchmarked on the same real multi-step `opencode` CFD planning prompt (`--agent plan`):

| Variant | Build / Flags | Load | 14.4k Prefill | Avg Agent Prefill | Decode | Prompt Wall-Clock |
|---|---|---:|---:|---:|---:|---:|
| Baseline | `v1.1.1`, `-sm layer`, `-ub 512`, `effort=medium` | 4m 02s | 363 t/s | 282 t/s | 25.5 t/s | 486 s (8m 06s) |
| Tuned flags | `v1.1.1`, `-sm layer`, `-ub 2048`, `--no-reasoning-preserve`, `effort=low` | 4m 08s | 557 t/s | 391 t/s | 24.5 t/s | 288 s (4m 48s) |
| **`rocWMMA` + tuned (default)** | `v1.1.1` + **`-DGGML_HIP_ROCWMMA_FATTN=ON`**, `-sm layer`, `-ub 2048`, `--no-reasoning-preserve`, `effort=low` | **3m 57s** | **581 t/s** | **433 t/s** | **25.1 t/s** | **222 s (3m 42s)** |
| Native DSpark (`-sm layer`) | `v1.1.1` + converted `Q8_0` DSpark (`n_max=3`), `-ub 2048`, `effort=low` | 4m 07s | 504 t/s | 353 t/s | 25.6 t/s | 404 s (6m 44s) |
| `-sm tensor` + RCCL (`-ub 2048`) | PR `#32751` + `RCCL` + `rocWMMA` + 1D gather upload, no DSpark | 8m 44s | **1,338 t/s** | **722 t/s** | 13.9 t/s | 514 s (8m 34s) |
| `-sm tensor` + RCCL + DSpark (`-ub 512`) | PR `#32751` + `RCCL` + `rocWMMA` + DSpark (`n_max=7`) | 7m 37s | 903 t/s | 466 t/s | 33.4 med / 46.9 max (26.7 avg) | 288 s (4m 48s) |
| Parallel subagents (`LLM_PARALLEL=4`) | Tuned + `--parallel 4 --ctx-size 524288` | 4m 07s | — | — | **36.5 t/s combined** (4× 11.3) | Verified 4/4 active slots |
| **Dual-model (`LLM_SUBAGENT_MODEL=inkling2-mini`)** | `Small` on GCDs 0–6 + `Mini` (`-np 4`) on GCD 7, `master` + PR `#34098` | 3m 55s + 32s | **579** (`Small`) / **1,444** (`Mini`) | — | **26.8** (`Small`) + **63.5** (`Mini` 4-way) | **True parallel GPUs**, zero contention |
| `Small` + DSpark `n_max=7` (`probabilistic` / `FORCE_MMQ`) | `master`, `-sm layer`, `n_max=7`, stock vs `FORCE_MMQ` | 4m 00s | — | — | 15.4 / 16.2 t/s (32–54% acc) | Slower than plain (do not enable) |
| `Mini` + DSpark `n_max=7` (`probabilistic`) | `master` + PR `#34098`, GCD 7 | 12 s | 1,444 t/s | — | 21.1 t/s (26.7% acc) | Slower than plain `40.0 t/s` |
| `DeepSeek-V4.1-Flash` (lazy Lustre) | `UD-Q8_K_XL` + `--ple Q6_K`, `--lazy-mode auto` (default) | 4m 12s | 245 t/s | — | 1.3 t/s | Throttled by Lustre I/O |
| **`DeepSeek-V4.1-Flash` (RAM Engram, default)** | `UD-Q8_K_XL` + `--ple Q6_K`, **`--lazy-mode off --no-host`**, `-ub 2048` | 7m 09s | **374 t/s** | 186 t/s | **23.5 t/s** (23.1 agent) | **18× faster decode** (176/503 GiB RAM) |
| `DeepSeek-V4.1-Flash` + DSpark | Same + `dspark Q8_0` (`n_max=3`, `-ngld 999`) | 7m 12s | 372 t/s | — | **28.9 t/s** (89.4% acc, synth) | ROCm GPU fault on multi-turn slot reuse |

Key takeaways:
- **`-ub 2048` + `rocWMMA` + `--no-reasoning-preserve` + `effort=low` is the best default** (**2.19× faster** end-to-end than baseline on stock `llama.cpp v1.1.1`). At `-ub 2048`, each of Inkling-2-Small's 384 experts sees ~43 tokens/pass instead of ~11, saturating MI250X MFMA units.
- **Why `-sm tensor` didn't beat `-sm layer` for single-user decode:** 8-way Tensor Parallelism over RCCL/XGMI boosted prefill to **1,338 tok/s**, but 96 AllReduces per single token dropped `batch=1` decode to **13.9 tok/s** (only DSpark verification bursts amortized it back up to 33–47 tok/s).
- **Parallel subagents (`LLM_PARALLEL=4`):** Verified clean on `Inkling-2-Small` with zero `#33150` repetition errors; `opencode` fans out parallel Explore subagents across all 4 slots simultaneously.
- **`DeepSeek-V4.1-Flash-1017` Engram fix (`--lazy-mode off --no-host`):** By default, `--lazy-mode auto` forces tensors >4 GiB (`per_layer_token_embd.weight`) to `mmap` + random per-token Lustre reads (`1.3 tok/s`), even under `--load-mode none`. Adding `--lazy-mode off --no-host` (now the default in `common/models.sh`) reads the 151 GiB `Q6_K` Engram table sequentially into regular host CPU RAM once at startup (`176 / 503 GiB` RAM used), unlocking **23.5 tok/s decode (18× faster)** and **374 tok/s prefill** with zero `/dev/shm` staging required. Leave DSpark off on ROCm for now (`LLM_WITH_DRAFT=1` hits a GPU memory access fault on multi-turn slot reuse in `v1.1.1`).

## LUMI-G & MI250X Gotchas

1. **`--load-mode none` is mandatory on LUMI.** With `llama.cpp`'s default `mmap` loading, large models upload most of their weights and then hang indefinitely inside a ROCm device copy from the memory-mapped Lustre file (observed on `GLM-5.3-Flash`: stalled >2 h with `mmap` vs ~4 min unmapped). `serve_job.sh` always passes `--load-mode none`.
2. **Keep per-job keys and configs in `$HOME`, never `/scratch`.** When `opencode.json` lived in a `/scratch` directory that the compute node also wrote to, login-node Lustre metadata lookups (and therefore `opencode` startup) hung for minutes while a full-node job was active.
3. **Do not `tail` a live job log from a login node** if Lustre metadata is under load; inspect it from the compute node instead:
   ```bash
   srun --jobid=<jobid> --overlap --ntasks=1 tail -n 40 /scratch/$LLM_PROJECT/llm_runs/slurm-<jobid>.out
   ```
4. **Access control on compute-node networks.** Compute nodes are reachable from other LUMI login/compute nodes. `serve.sh` generates a fresh random bearer token per job (`chmod 600` in `chmod 700` `$HOME/.llm_runs`) and passes it via `--api-key-file` so it does not appear in `ps` / `sacct`.
5. **Port collisions on shared `small-g` nodes.** Ports are derived as `20000 + SLURM_JOB_ID % 20000` so concurrent `small-g` jobs on the same physical node do not collide.
6. **Inkling 2 on HIP (`llama.cpp >= v1.1.1`).**
   - Requires `v1.1.1`+ for Inkling 2 (`#32217`), NVFP4 per-expert scales (`#32657`), HIP indexed-bias Flash Attention (`#33063`), and the CDNA `bf16` MFMA fix (`#33086`).
   - Keep `-fa on` (required so indexed-bias attention does not materialize $O(N^2)$ tensors). `LLM_PARALLEL=4` (`--parallel 4 --ctx-size 524288`) is verified clean on `Inkling-2-Small` with zero `#33150` repetition errors and lets `opencode` run parallel subagents across all 4 slots.
   - Use default layer splitting (`-sm layer`), not `-sm tensor` (Inkling 2 tensor split speeds up prefill to 1,338 t/s, but 96 RCCL AllReduces/token cut single-stream decode in half).
   - Leave KV cache at F16: 40 of 48 layers in Inkling-2-Small use SWA-1024, so 128k context takes only ~4.2 GB of F16 KV cache across all 8 GCDs (~17 GiB for 4×128k slots).
   - **DSpark speculative drafter:** Community GGUFs padded to vocab 201024 fail `#33091`; a native `Q8_0` DSpark converted via `convert_hf_to_gguf.py --dspark` loads cleanly, but on 8× MI250X `-sm layer` it did not beat plain `rocWMMA` + `-ub 2048` on end-to-end agent latency.
   - **Vision / image reading (`--mmproj`):** `Inkling-2-Small`, `Inkling-2-Mini`, and `DeepSeek-V4.1-Flash` include `mmproj-BF16.gguf` (~0.66 GB), downloaded automatically with the model and loaded via `--mmproj` when present so `opencode` can read PNG plots/screenshots directly (set `LLM_NO_VISION=1` to disable).
7. **Hugging Face multi-GB downloads.** `common/download_model.sh` forces `--http1.1` and wraps `curl -C -` in a retry loop because HF CDN occasionally drops multi-hour HTTP/2 streams with `curl: (92) HTTP/2 stream ... CANCEL`.
8. **Why `llama.cpp` instead of vLLM on LUMI-G.** `llama.cpp` builds natively against the system `rocm/6.3.4` module in ~10 minutes with zero container overhead, while vLLM has no prebuilt `gfx90a` wheels and requires maintaining a custom Singularity/Apptainer image.
9. **`opencode v2` background daemon (`ECONNREFUSED` after restarting a Slurm job).** By default, `opencode v2` spawns a persistent background `opencode serve --service` daemon that caches the `OPENCODE_CONFIG` from the first job it connected to. If you cancel that Slurm job and start a new one on a different port/node, launching `opencode` without `--standalone` re-attaches to the stale daemon and fails with `ECONNREFUSED`. Always pass `--standalone` (now printed by `serve.sh` and used by `smoke_test.sh`), and run `opencode service stop` if a stale daemon is already running.
