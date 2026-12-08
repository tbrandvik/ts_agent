# Helper to write opencode JSON config files pointing at a local/HPC llama-server.
# Source, do not execute.

# write_opencode_config <output_file> <base_url> <provider_id> <provider_name> <model_id> <context_limit> <api_key_file>
write_opencode_config() {
    local out_file=$1
    local base_url=$2
    local provider_id=$3
    local provider_name=$4
    local model_id=$5
    local ctx_limit=$6
    local api_key_file=$7
    local out_limit=${LLM_OUTPUT_LIMIT:-32768}

    (
        umask 077
        cat > "$out_file" <<EOF
{
  "\$schema": "https://opencode.ai/config.json",
  "model": "${provider_id}/${model_id}",
  "provider": {
    "${provider_id}": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "${provider_name}",
      "options": {
        "baseURL": "${base_url}/v1",
        "apiKey": "$(cat "$api_key_file")",
        "timeout": 600000
      },
      "models": {
        "${model_id}": {
          "name": "${model_id}",
          "limit": {
            "context": ${ctx_limit},
            "output": ${out_limit}
          }
        }
      }
    }
  }
}
EOF
    )
}

# write_opencode_dual_config <out_file> <main_url> <main_prov> <main_name> <main_model> <main_ctx>
#                            <sub_url>  <sub_prov>  <sub_name>  <sub_model>  <sub_ctx>  <api_key_file>
# Routes primary build/plan turns to the main model and explore subagents +
# background small_model tasks (titles, summaries, compaction) to the dedicated
# fast subagent model. Set LLM_SUBAGENT_GENERAL=1 to also route general subagents.
write_opencode_dual_config() {
    local out_file=$1
    local main_url=$2 main_prov=$3 main_name=$4 main_model=$5 main_ctx=$6
    local sub_url=$7  sub_prov=$8  sub_name=$9  sub_model=${10} sub_ctx=${11}
    local api_key_file=${12}
    local out_limit=${LLM_OUTPUT_LIMIT:-32768}
    local api_key
    api_key=$(cat "$api_key_file")

    local extra_agents=""
    if [ "${LLM_SUBAGENT_GENERAL:-0}" = 1 ]; then
        extra_agents=",
    \"general\": { \"model\": \"${sub_prov}/${sub_model}\" }"
    fi

    (
        umask 077
        cat > "$out_file" <<EOF
{
  "\$schema": "https://opencode.ai/config.json",
  "model": "${main_prov}/${main_model}",
  "small_model": "${sub_prov}/${sub_model}",
  "agent": {
    "explore": { "model": "${sub_prov}/${sub_model}" }${extra_agents}
  },
  "provider": {
    "${main_prov}": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "${main_name}",
      "options": {
        "baseURL": "${main_url}/v1",
        "apiKey": "${api_key}",
        "timeout": 600000
      },
      "models": {
        "${main_model}": {
          "name": "${main_model}",
          "limit": {
            "context": ${main_ctx},
            "output": ${out_limit}
          }
        }
      }
    },
    "${sub_prov}": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "${sub_name}",
      "options": {
        "baseURL": "${sub_url}/v1",
        "apiKey": "${api_key}",
        "timeout": 600000
      },
      "models": {
        "${sub_model}": {
          "name": "${sub_model}",
          "limit": {
            "context": ${sub_ctx},
            "output": ${out_limit}
          }
        }
      }
    }
  }
}
EOF
    )
}
