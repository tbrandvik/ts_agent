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
        "apiKey": "$(cat "$api_key_file")"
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
