# Template environment file for a new machine recipe.
# Copy machines/template/ to machines/<site>/ and adapt paths & modules.

export LLM_ENV=${LLM_ENV:-$HOME/.local/llm_env}
export LLM_MODELS=${LLM_MODELS:-$HOME/.cache/llm_models}
export LLM_LOGS=${LLM_LOGS:-$HOME/.llm_runs/logs}
export LLM_RUNS=${LLM_RUNS:-$HOME/.llm_runs}
export LLM_BUILD=${LLM_BUILD:-/tmp/llm_build_tmp}

llm_load_modules() {
    : # Load site-specific compiler/GPU modules here (if applicable).
}
