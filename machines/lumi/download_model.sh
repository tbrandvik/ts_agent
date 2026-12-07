#!/bin/bash
# Download a model preset (and optional --with-draft) into LUMI's $LLM_MODELS.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/env.sh"
exec "$HERE/../../common/download_model.sh" "$@"
