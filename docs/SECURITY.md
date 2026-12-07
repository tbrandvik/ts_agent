# Security & Multi-Tenant HPC Networking

On shared HPC clusters, compute nodes sit on an internal network that **every user on the cluster can reach**. Binding `llama-server` to `0.0.0.0` without authentication allows any other user to send prompts to your job (consuming your GPU allocation and polluting your KV cache).

## Built-in Protections

1. **Per-job random API key:** Every `serve.sh` invocation generates a 32-byte random token under `umask 077` inside `$HOME/.llm_runs/<jobid>/api_key` (directory mode `700`, file mode `600`).
2. **`--api-key-file`, never `--api-key`:** Passing keys via `--api-key-file` prevents the secret from appearing in `ps`, `/proc/<pid>/cmdline`, or Slurm accounting (`sacct --format=SubmitLine`).
3. **Restricted `opencode` configs:** Both `opencode.json` and `opencode.laptop.json` embed the bearer token and are created with `umask 077` (`600`). Do **not** commit them into git repositories or copy them to world-readable `/scratch` folders.
4. **Encrypted laptop access via SSH port forwarding:** When running `opencode` on your laptop, never expose compute-node ports publicly. Forward a single port through your existing SSH jump host:
   ```bash
   ssh -N -L <PORT>:<COMPUTE_NODE>:<PORT> <cluster-ssh-alias> &
   ```
   `opencode.laptop.json` connects to `http://localhost:<PORT>/v1` with the same bearer token.
5. **No external telemetry / cloud fallback:** `opencode.json` defines only the local/HPC provider (`@ai-sdk/openai-compatible`) pointing to your compute node, keeping source code and prompts strictly inside your site.
