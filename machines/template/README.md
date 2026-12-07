# Adding a New Machine Recipe

To add support for a new cluster or workstation (e.g. `mac`, `sigma2`, `csd3`, `linux-cuda`):

1. Copy `machines/template/` to `machines/<site>/`.
2. Fill in:
   - `env.sh` — Storage paths (`LLM_ENV`, `LLM_MODELS`, `LLM_LOGS`, `LLM_RUNS`, `LLM_BUILD`) and any module/environment loader. Never hardcode personal account or project IDs.
   - `install_llama_cpp.sh` — Backend-specific CMake flags (e.g. `-DGGML_CUDA=ON`, `-DGGML_METAL=ON`, `-DGGML_HIP=ON`) and pinned `LLAMA_REF`.
   - `install_opencode.sh` and `download_model.sh` — Thin wrappers sourcing `env.sh` and delegating to `../../common/`.
   - `serve.sh` (and `serve_job.sh` for Slurm/PBS sites) — Allocates GPUs, starts `llama-server`, waits for `/health`, writes `opencode.json` via `common/client_config.sh`, and prints connection instructions.
3. Add `docs/RUN_ON_<SITE>.md` following [docs/RUN_ON_LUMI.md](../../docs/RUN_ON_LUMI.md):
   - Hardware summary
   - One-time setup & launch commands
   - Verified benchmark table (measured with `common/smoke_test.sh`)
   - Machine-specific gotchas
4. Add a row to the table in the top-level [README.md](../../README.md).
