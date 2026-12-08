#!/bin/bash
# Serve an offline open-weight model on LUMI-G (MI250X) and print opencode
# connection instructions.
#
#   serve.sh <preset> [sbatch options...]   submit and wait until ready
#   serve.sh connect <jobid>                reprint instructions for a running job
#
# Presets: inkling2-small, inkling2-small-q8, inkling2-mini, glm-flash, qwen
# Extra arguments go straight to sbatch and override defaults, e.g.:
#   serve.sh inkling2-small --time=24:00:00
#   LLM_WITH_DRAFT=1 serve.sh inkling2-small
#   LLM_REASONING_EFFORT=high serve.sh inkling2-small
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$HERE/../.." && pwd)
source "$HERE/env.sh"
source "$REPO_ROOT/common/models.sh"
source "$REPO_ROOT/common/client_config.sh"

usage() { sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1; }
[ $# -ge 1 ] || usage

if [ "$1" = connect ]; then
    JOBID=${2:?usage: serve.sh connect <jobid>}
    PRESET=$(cat "$LLM_RUNS/$JOBID/preset")
else
    PRESET=$1
    shift
fi
llm_preset "$PRESET"
mkdir -p "$LLM_RUNS" "$LLM_LOGS"
chmod 700 "$LLM_RUNS"

# Each MI250X GCD has 64 GB HBM2e; reserve enough GCDs for MODEL_VRAM_GB.
MODEL_GPUS=$(( (MODEL_VRAM_GB + 63) / 64 ))
if [ "$MODEL_GPUS" -gt 4 ]; then
    MODEL_GPUS=8
fi

if [ -z "${JOBID:-}" ]; then
    [ -f "$MODEL_DIR/$MODEL_FILE" ] || {
        echo "Model not downloaded. Run: $HERE/download_model.sh $PRESET" >&2; exit 1; }
    [ -x "$LLM_ENV/llama.cpp/bin/llama-server" ] || {
        echo "llama.cpp not built. Run: $HERE/install_llama_cpp.sh" >&2; exit 1; }

    # A full node goes to standard-g (allocated whole anyway); smaller models
    # go to small-g, which bills only the GCDs requested.
    if [ "$MODEL_GPUS" -ge 8 ]; then
        RESOURCES=(--partition=standard-g --exclusive --gpus-per-node=8 --cpus-per-task=56)
    else
        RESOURCES=(--partition=small-g --gpus="$MODEL_GPUS"
                   --cpus-per-task=$((7 * MODEL_GPUS)) --mem=$((60 * MODEL_GPUS))G)
    fi

    # The compute-node network is reachable by all LUMI users, so each job gets
    # its own random API key readable only by the submitting user.
    RUN=$(mktemp -d "$LLM_RUNS/pending.XXXXXX")
    echo "$PRESET" > "$RUN/preset"
    (umask 077; head -c 32 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' > "$RUN/api_key")

    JOBID=$(sbatch --parsable --hold \
        --account="$LLM_ACCOUNT" --job-name="llm-$MODEL_ID" \
        --nodes=1 --ntasks=1 --time=08:00:00 \
        --output="$LLM_LOGS/slurm-%j.out" \
        --export=ALL,LLM_RECIPE="$HERE",LLM_REPO_ROOT="$REPO_ROOT",LLM_PRESET="$PRESET",LLM_RUNS="$LLM_RUNS" \
        "${RESOURCES[@]}" "$@" "$HERE/serve_job.sh"
    )
    JOBID=${JOBID%%;*}
    # Submitted held so the run dir has its final name before the job starts.
    mv "$RUN" "$LLM_RUNS/$JOBID"
    scontrol release "$JOBID"
    echo "Submitted job $JOBID ($MODEL_ID, ${MODEL_GPUS} GCD(s)). Log: $LLM_LOGS/slurm-$JOBID.out"
    echo "Waiting for it to start (Ctrl-C is safe; later run: $0 connect $JOBID)"
fi

RUN="$LLM_RUNS/$JOBID"
LOG="$LLM_LOGS/slurm-$JOBID.out"

# Wait for the job to run, then for llama-server to finish loading weights
# (/health returns 503 until the model is ready).
LAST=
while :; do
    STATE=$(squeue -h -j "$JOBID" -o %T 2>/dev/null || true)
    if [ -z "$STATE" ]; then
        echo "Job $JOBID is no longer in the queue. Last log lines:" >&2
        timeout 20 tail -n 20 "$LOG" >&2 || true
        exit 1
    fi
    if [ "$STATE" = RUNNING ]; then
        STATE="loading model"
        ENDPOINT="http://$(squeue -h -j "$JOBID" -o %N):$((20000 + JOBID % 20000))"
        if curl -fs -m 5 -o /dev/null "$ENDPOINT/health"; then
            break
        fi
    fi
    [ "$STATE" = "$LAST" ] || echo "  $(date +%H:%M:%S) $STATE"
    LAST=$STATE
    sleep 10
done

NODE=${ENDPOINT#http://}; NODE=${NODE%%:*}
PORT=${ENDPOINT##*:}

write_opencode_config "$RUN/opencode.json" "$ENDPOINT" "lumi" "LUMI offline model" "$MODEL_ID" "$MODEL_CTX" "$RUN/api_key"
write_opencode_config "$RUN/opencode.laptop.json" "http://localhost:$PORT" "lumi" "LUMI offline model" "$MODEL_ID" "$MODEL_CTX" "$RUN/api_key"

cat <<EOF

$MODEL_ID is serving on $NODE (job $JOBID, time left $(squeue -h -j "$JOBID" -o %L)).

From a LUMI login node (--standalone ensures opencode reads this job's config):
  OPENCODE_CONFIG=$RUN/opencode.json $LLM_ENV/opencode/bin/opencode --standalone
  # Add -c to continue the last session in the current directory, or -s <session_id>

From your own machine (with opencode installed locally):
  scp lumi:$RUN/opencode.laptop.json ./opencode.lumi.json
  ssh -N -L $PORT:$NODE:$PORT lumi &
  OPENCODE_CONFIG=./opencode.lumi.json opencode --standalone

Smoke test:
  $REPO_ROOT/common/smoke_test.sh $RUN/opencode.json $LLM_ENV/opencode/bin/opencode

Stop the server:
  scancel $JOBID
EOF
