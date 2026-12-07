#!/bin/bash
# Download the GGUF files of a model preset into $LLM_MODELS/<model>.
# Resumable: rerun after an interruption and it continues where it stopped.
#
#   usage: download_model.sh <preset> [--with-draft]
#
# Requires LLM_MODELS to be set (source your machine's env.sh first).
set -euo pipefail
COMMON_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$COMMON_DIR/models.sh"

: "${LLM_MODELS:?LLM_MODELS is unset. Source machines/<site>/env.sh first.}"
PRESET=${1:?usage: download_model.sh <preset> [--with-draft]}
shift
WITH_DRAFT=${LLM_WITH_DRAFT:-0}
for arg in "$@"; do
    case "$arg" in
        --with-draft) WITH_DRAFT=1 ;;
        *) echo "Unknown option: $arg" >&2; exit 1 ;;
    esac
done

llm_preset "$PRESET"

download_hf_pattern() {
    local repo=$1 pattern=$2 dest=$3 listfile=$4
    mkdir -p "$dest"
    (
        cd "$dest"
        # "<size> <path>" for every repo file matching the pattern.
        curl -fsSL "https://huggingface.co/api/models/$repo/tree/main?recursive=1" \
            | python3 -c '
import json, re, sys
pattern = re.compile(sys.argv[1])
for f in json.load(sys.stdin):
    if f["type"] == "file" and pattern.search(f["path"]):
        print(f["size"], f["path"])
' "$pattern" > "$listfile"

        [ -s "$listfile" ] || { echo "No files match $pattern in $repo" >&2; exit 1; }
        awk '{s+=$1} END {printf "Downloading %d file(s), %.2f GiB, from %s to %s\n", NR, s/2^30, r, d}' \
            r="$repo" d="$dest" "$listfile"

        fetch() {
            local size=$1 path=$2 actual attempt
            mkdir -p "$(dirname "$path")"
            for attempt in 1 2 3 4 5 6; do
                if [ -f "$path" ]; then
                    actual=$(stat -c %s "$path" 2>/dev/null || stat -f %z "$path")
                    if [ "$actual" = "$size" ]; then
                        echo "ok       $path"
                        return 0
                    fi
                fi
                # --http1.1 avoids sporadic HTTP/2 stream CANCEL errors on
                # multi-GB Hugging Face CDN transfers; -C - resumes partial files.
                curl -fsSL --http1.1 --retry 5 --retry-delay 10 -C - -o "$path" \
                    "https://huggingface.co/$HF_REPO/resolve/main/$path" || true
                actual=$(stat -c %s "$path" 2>/dev/null || stat -f %z "$path" || echo 0)
                if [ "$actual" = "$size" ]; then
                    echo "fetched  $path"
                    return 0
                fi
                echo "retry $attempt  $path ($actual / $size bytes)" >&2
                sleep 5
            done
            echo "SIZE MISMATCH $path ($actual != $size)" >&2
            return 1
        }
        export -f fetch
        export HF_REPO="$repo"
        xargs -P "${DOWNLOAD_JOBS:-4}" -L 1 bash -c 'fetch "$0" "$1"' < "$listfile"
    )
}

download_hf_pattern "$MODEL_REPO" "$MODEL_PATTERN" "$MODEL_DIR" ".filelist"
echo "Model ready: $MODEL_DIR/$MODEL_FILE"

if [ "$WITH_DRAFT" = 1 ]; then
    if [ -n "${MODEL_DRAFT_REPO:-}" ] && [ -n "${MODEL_DRAFT_FILE:-}" ]; then
        draft_pattern="^$(printf '%s' "$MODEL_DRAFT_FILE" | sed 's/[.[\*^$()+?{|]/\\&/g')$"
        download_hf_pattern "$MODEL_DRAFT_REPO" "$draft_pattern" "$MODEL_DIR" ".filelist.draft"
        echo "Draft model ready: $MODEL_DIR/$MODEL_DRAFT_FILE"
    else
        echo "No speculative draft model configured for preset '$PRESET'; skipping."
    fi
fi
