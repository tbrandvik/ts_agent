# Common settings for the LUMI-G (MI250X / gfx90a) recipe. Source, do not execute.
#
# Required:
#   export LLM_PROJECT=project_XXXXXXXXX
#
# Optional overrides:
#   LLM_ACCOUNT   Slurm account billed for GPU hours (defaults to $LLM_PROJECT)
#   LLM_ENV       Directory for llama.cpp and opencode binaries (/projappl)
#   LLM_MODELS    Directory for GGUF weights (/scratch)
#   LLM_LOGS      Directory for Slurm logs (/scratch)
#   LLM_RUNS      Per-job API keys and opencode configs (keep in $HOME!)
#   LLM_BUILD     Temporary build tree (/scratch)

if [ -z "${LLM_PROJECT:-}" ]; then
    echo "Error: LLM_PROJECT is not set." >&2
    echo "Run: export LLM_PROJECT=project_XXXXXXXXX" >&2
    return 1 2>/dev/null || exit 1
fi

export LLM_ACCOUNT=${LLM_ACCOUNT:-$LLM_PROJECT}
# Binaries are small (~200 MB); /projappl is quota-limited (50 GB default).
export LLM_ENV=${LLM_ENV:-/projappl/$LLM_PROJECT/llm_env_lumi}
# Model weights (tens to hundreds of GB) and Slurm logs belong on /scratch.
export LLM_MODELS=${LLM_MODELS:-/scratch/$LLM_PROJECT/llm_models}
export LLM_LOGS=${LLM_LOGS:-/scratch/$LLM_PROJECT/llm_runs}
# Per-job API key and opencode configs. Kept in $HOME and only ever written
# from the login node: keeping them in a scratch directory that a compute node
# also writes to caused login-node Lustre lookups (and opencode startup) to
# hang for minutes while a full-node job was running.
export LLM_RUNS=${LLM_RUNS:-$HOME/.llm_runs}
export LLM_BUILD=${LLM_BUILD:-/scratch/$LLM_PROJECT/llm_build_tmp}

llm_load_modules() {
    if [ -f /opt/cray/pe/lmod/lmod/init/bash ]; then
        # shellcheck disable=SC1091
        . /opt/cray/pe/lmod/lmod/init/bash
    fi
    module --force purge
    module load LUMI/25.03
    module load partition/G
    module load PrgEnv-gnu
    module load rocm/6.3.4
    module load buildtools
}
