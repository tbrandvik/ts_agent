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
- `-DGGML_HIP=ON -DGPU_TARGETS=gfx90a` — targets MI250X directly instead of every AMD ISA.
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
LLM_REASONING_EFFORT=high ./serve.sh inkling2-small
```

`serve.sh` submits the job, waits for `/health` to return `200`, generates user-only (`umask 077`) `opencode` configs in `$HOME/.llm_runs/<jobid>`, and prints the exact commands for both connection modes:

- **From a LUMI login node:**
  ```bash
  OPENCODE_CONFIG=$HOME/.llm_runs/<jobid>/opencode.json /projappl/$LLM_PROJECT/llm_env_lumi/opencode/bin/opencode
  ```
- **From your laptop (with `opencode` installed locally):**
  ```bash
  scp lumi:~/.llm_runs/<jobid>/opencode.laptop.json ./opencode.lumi.json
  ssh -N -L <port>:<nidXXXXXX>:<port> lumi &
  OPENCODE_CONFIG=./opencode.lumi.json opencode
  ```

Reprint instructions for an active job at any time with `./serve.sh connect <jobid>`, and stop the server with `scancel <jobid>`.

## Verified Models and Benchmarks

Every entry below was verified end-to-end through `opencode run` on a file read-and-edit task:

| Preset | Model | Quant | Weights | Allocation | VRAM used | Load time | Prompt | Generation | Date |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `inkling2-small` | Inkling-2-Small (594B MoE / 17B active) | `UD-Q4_K_XL` | 330 GiB (354 GB) | `standard-g` (8 GCDs) | 354 / 512 GiB | 4m 25s | 363 tok/s (14.4k ctx) | 27 tok/s | 2026-12-07 |
| `glm-flash` | GLM-5.3-Flash (320B MoE) | `Q8_0` | 318 GB | `standard-g` (8 GCDs) | — | ~4 min | ~1000 tok/s | ~24 tok/s | 2026-11-19 |
| `qwen` | Qwen3.8-27B | `UD-Q8_K_XL` | 30 GB | `small-g` (1 GCD) | — | <1 min | ~890 tok/s | ~28 tok/s | 2026-11-19 |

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
   - Keep `-fa on` (required so indexed-bias attention does not materialize $O(N^2)$ tensors) and `--parallel 1` (avoids HIP multi-slot repetition bug `#33150`).
   - Use default layer splitting (`-sm layer`), not `-sm tensor` (Inkling 2 tensor split is still WIP in `#32751`).
   - Leave KV cache at F16: 40 of 48 layers in Inkling-2-Small use SWA-1024, so 128k context takes only ~4.2 GB of F16 KV cache across all 8 GCDs.
   - **DSpark speculative drafter (`#33091`):** Loading the community DSpark GGUF (`dspark-Inkling-2-Small-Q8_0.gguf`) currently fails in `llama.cpp v1.1.1` with `tensor 'markov_w1.weight' has wrong shape; expected 256, 200058, got 256, 201024` (tracked upstream in `ggml-org/llama.cpp#33091`). Once fixed upstream, `serve_job.sh` already supports `LLM_WITH_DRAFT=1`.
7. **Hugging Face multi-GB downloads.** `common/download_model.sh` forces `--http1.1` and wraps `curl -C -` in a retry loop because HF CDN occasionally drops multi-hour HTTP/2 streams with `curl: (92) HTTP/2 stream ... CANCEL`.
8. **Why `llama.cpp` instead of vLLM on LUMI-G.** `llama.cpp` builds natively against the system `rocm/6.3.4` module in ~10 minutes with zero container overhead, while vLLM has no prebuilt `gfx90a` wheels and requires maintaining a custom Singularity/Apptainer image.
