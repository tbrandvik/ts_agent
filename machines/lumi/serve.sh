#!/bin/bash
# Serve an offline open-weight model on LUMI-G (MI250X) and print opencode
# connection instructions.
#
#   serve.sh <preset> [sbatch options...]   submit and wait until ready
#   serve.sh connect <jobid>                reprint instructions for a running job
#
# Presets: inkling2-small, inkling2-small-q8, inkling2-mini, deepseek-v4.1-flash, glm-flash, qwen
# Extra arguments go straight to sbatch and override defaults, e.g.:
#   serve.sh inkling2-small --time=24:00:00
#   LLM_PARALLEL=4 serve.sh inkling2-small
#   LLM_SUBAGENT_MODEL=inkling2-mini serve.sh inkling2-small --time=24:00:00
#   LLM_REASONING_EFFORT=medium serve.sh inkling2-small
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$HERE/../.." && pwd)
source "$HERE/env.sh"
source "$REPO_ROOT/common/models.sh"
source "$REPO_ROOT/common/client_config.sh"

usage() { sed -n '2,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1; }
[ $# -ge 1 ] || usage

SUB_PRESET=${LLM_SUBAGENT_MODEL:-}
if [ "$1" = connect ]; then
    JOBID=${2:?usage: serve.sh connect <jobid>}
    PRESET=$(cat "$LLM_RUNS/$JOBID/preset")
    [ -f "$LLM_RUNS/$JOBID/subagent" ] && SUB_PRESET=$(cat "$LLM_RUNS/$JOBID/subagent")
else
    PRESET=$1
    shift
fi

llm_preset "$PRESET"
MAIN_ID=$MODEL_ID
MAIN_CTX=$MODEL_CTX
MAIN_VRAM_GB=$MODEL_VRAM_GB
MAIN_DIR=$MODEL_DIR
MAIN_FILE=$MODEL_FILE

SUB_ID="" SUB_CTX="" SUB_DIR="" SUB_FILE=""
if [ -n "$SUB_PRESET" ]; then
    llm_preset "$SUB_PRESET"
    SUB_ID=$MODEL_ID
    SUB_CTX=$MODEL_CTX
    SUB_DIR=$MODEL_DIR
    SUB_FILE=$MODEL_FILE
    # Restore main preset globals
    llm_preset "$PRESET"
fi

mkdir -p "$LLM_RUNS" "$LLM_LOGS"
chmod 700 "$LLM_RUNS"

# Each MI250X GCD has 64 GB HBM2e; reserve enough GCDs for MODEL_VRAM_GB.
MODEL_GPUS=$(( (MAIN_VRAM_GB + 63) / 64 ))
if [ "$MODEL_GPUS" -gt 4 ] || [ -n "$SUB_PRESET" ]; then
    MODEL_GPUS=8
fi

if [ -z "${JOBID:-}" ]; then
    [ -f "$MAIN_DIR/$MAIN_FILE" ] || {
        echo "Model not downloaded. Run: $HERE/download_model.sh $PRESET" >&2; exit 1; }
    if [ -n "$SUB_PRESET" ] && [ ! -f "$SUB_DIR/$SUB_FILE" ]; then
        echo "Subagent model not downloaded. Run: $HERE/download_model.sh $SUB_PRESET" >&2; exit 1
    fi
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
    [ -n "$SUB_PRESET" ] && echo "$SUB_PRESET" > "$RUN/subagent"
    (umask 077; head -c 32 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' > "$RUN/api_key")

    JOBID=$(sbatch --parsable --hold \
        --account="$LLM_ACCOUNT" --job-name="llm-$MAIN_ID" \
        --nodes=1 --ntasks=1 --time=08:00:00 \
        --output="$LLM_LOGS/slurm-%j.out" \
        --export=ALL,LLM_RECIPE="$HERE",LLM_REPO_ROOT="$REPO_ROOT",LLM_PRESET="$PRESET",LLM_SUBAGENT_MODEL="$SUB_PRESET",LLM_RUNS="$LLM_RUNS" \
        "${RESOURCES[@]}" "$@" "$HERE/serve_job.sh"
    )
    JOBID=${JOBID%%;*}
    # Submitted held so the run dir has its final name before the job starts.
    mv "$RUN" "$LLM_RUNS/$JOBID"
    scontrol release "$JOBID"
    DESC="$MAIN_ID"
    [ -n "$SUB_ID" ] && DESC="$MAIN_ID (GCDs 0-6) + $SUB_ID (GCD 7)"
    echo "Submitted job $JOBID ($DESC, ${MODEL_GPUS} GCD(s)). Log: $LLM_LOGS/slurm-$JOBID.out"
    echo "Waiting for it to start (Ctrl-C is safe; later run: $0 connect $JOBID)"
fi

RUN="$LLM_RUNS/$JOBID"
LOG="$LLM_LOGS/slurm-$JOBID.out"

# Wait for the job to run, then for llama-server (and optional subagent server)
# to finish loading weights (/health returns 503 until the model is ready).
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
        NODE=$(squeue -h -j "$JOBID" -o %N)
        PORT=$((20000 + JOBID % 20000))
        ENDPOINT="http://$NODE:$PORT"
        if curl -fs -m 5 -o /dev/null "$ENDPOINT/health"; then
            if [ -z "$SUB_PRESET" ] || curl -fs -m 5 -o /dev/null "http://$NODE:$((PORT + 1))/health"; then
                break
            fi
        fi
    fi
    [ "$STATE" = "$LAST" ] || echo "  $(date +%H:%M:%S) $STATE"
    LAST=$STATE
    sleep 10
done

if [ -n "$SUB_PRESET" ]; then
    SUB_PORT=$((PORT + 1))
    write_opencode_dual_config "$RUN/opencode.json" \
        "http://$NODE:$PORT" "lumi" "LUMI $MAIN_ID (GCDs 0-6)" "$MAIN_ID" "$MAIN_CTX" \
        "http://$NODE:$SUB_PORT" "lumi-sub" "LUMI $SUB_ID (GCD 7)" "$SUB_ID" "$SUB_CTX" \
        "$RUN/api_key"
    write_opencode_dual_config "$RUN/opencode.laptop.json" \
        "http://localhost:$PORT" "lumi" "LUMI $MAIN_ID (GCDs 0-6)" "$MAIN_ID" "$MAIN_CTX" \
        "http://localhost:$SUB_PORT" "lumi-sub" "LUMI $SUB_ID (GCD 7)" "$SUB_ID" "$SUB_CTX" \
        "$RUN/api_key"

    cat <<EOF

$MAIN_ID (GCDs 0-6, :$PORT) + $SUB_ID (GCD 7, :$SUB_PORT) serving on $NODE (job $JOBID, time left $(squeue -h -j "$JOBID" -o %L)).

From a LUMI login node (--standalone ensures opencode reads this job's config):
  OPENCODE_CONFIG=$RUN/opencode.json $LLM_ENV/opencode/bin/opencode --standalone
  # Add -c to continue the last session in the current directory, or -s <session_id>

From your own machine (with opencode installed locally):
  scp lumi:$RUN/opencode.laptop.json ./opencode.lumi.json
  ssh -N -L $PORT:$NODE:$PORT -L $SUB_PORT:$NODE:$SUB_PORT lumi &
  OPENCODE_CONFIG=./opencode.lumi.json opencode --standalone

Stop the server:
  scancel $JOBID
EOF
else
    write_opencode_config "$RUN/opencode.json" "$ENDPOINT" "lumi" "LUMI offline model" "$MAIN_ID" "$MAIN_CTX" "$RUN/api_key"
    write_opencode_config "$RUN/opencode.laptop.json" "http://localhost:$PORT" "lumi" "LUMI offline model" "$MAIN_ID" "$MAIN_CTX" "$RUN/api_key"

    cat <<EOF

$MAIN_ID is serving on $NODE (job $JOBID, time left $(squeue -h -j "$JOBID" -o %L)).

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
fi
