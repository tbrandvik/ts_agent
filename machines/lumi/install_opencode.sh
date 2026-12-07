#!/bin/bash
# Install opencode into LUMI's $LLM_ENV/opencode.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/env.sh"
exec "$HERE/../../common/install_opencode.sh" "$@"
