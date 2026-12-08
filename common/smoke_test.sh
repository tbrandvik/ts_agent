#!/bin/bash
# End-to-end smoke test and timing check for a running llama-server + opencode setup.
#
#   usage: smoke_test.sh <opencode_config.json> [opencode_bin]
#
# Runs:
#   1. A direct /v1/chat/completions generation probe (prints decode tok/s + draft stats).
#   2. A ~8k-token prompt-processing probe (prints sustained prompt tok/s).
#   3. An end-to-end `opencode run` read-and-edit task in a temporary directory,
#      verifying that tool calling (file read + edit + shell verify) works cleanly.
set -euo pipefail

CONFIG=${1:?usage: smoke_test.sh <opencode_config.json> [opencode_bin]}
OPENCODE_BIN=${2:-opencode}

[ -f "$CONFIG" ] || { echo "Config not found: $CONFIG" >&2; exit 1; }

read -r BASE_URL API_KEY MODEL_ID < <(python3 -c '
import json, sys
cfg = json.load(open(sys.argv[1]))
prov = next(iter(cfg["provider"].values()))
opts = prov["options"]
model_id = next(iter(prov["models"].keys()))
print(opts["baseURL"].rstrip("/"), opts["apiKey"], model_id)
' "$CONFIG")

run_probe() {
    local label=$1 prompt=$2 max_tokens=$3
    echo "=== $label ($MODEL_ID @ $BASE_URL) ==="
    local payload
    payload=$(python3 -c '
import json, sys
print(json.dumps({
    "model": sys.argv[1],
    "messages": [{"role": "user", "content": sys.argv[2]}],
    "max_tokens": int(sys.argv[3]),
}))
' "$MODEL_ID" "$prompt" "$max_tokens")

    curl -fsS "$BASE_URL/chat/completions" \
        -H "Authorization: Bearer $API_KEY" \
        -H "Content-Type: application/json" \
        -d "$payload" | python3 -c '
import json, sys
resp = json.load(sys.stdin)
t = resp.get("timings", {})
u = resp.get("usage", {})
pn = t.get("prompt_n", u.get("prompt_tokens", 0))
ps = t.get("prompt_per_second", 0.0)
gn = t.get("predicted_n", u.get("completion_tokens", 0))
gs = t.get("predicted_per_second", 0.0)
print(f"  prompt:     {pn} tokens @ {ps:.1f} tok/s")
print(f"  generation: {gn} tokens @ {gs:.1f} tok/s")
dn = t.get("draft_n", 0)
if dn:
    da = t.get("draft_n_accepted", 0)
    print(f"  draft:      {da}/{dn} accepted ({100.0 * da / max(1, dn):.1f}%)")
msg = resp["choices"][0]["message"]
lines = (msg.get("content") or msg.get("reasoning_content") or "").strip().splitlines()
if lines:
    print(f"  preview:    {lines[0][:100]}")
'
}

run_probe "1. Generation speed probe" \
    "Write a concise Python function implementing binary search with type hints and a 3-line docstring." \
    256

echo
LONG_PROMPT=$(python3 -c '
chunk = "def compute_flux(rho, u, v, w, p, gamma=1.4):\n    e = p / (gamma - 1.0) + 0.5 * rho * (u*u + v*v + w*w)\n    return rho * u, rho * u * u + p, (e + p) * u\n\n"
print("Below is a long repeated code listing. Reply with the single word OK.\n\n" + chunk * 180)
')
run_probe "2. Long-prompt prefill probe (~8k tokens)" "$LONG_PROMPT" 32

echo
echo "=== 3. End-to-end opencode read-and-edit test ==="
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
cat > "$TMP/calc.py" <<'PY'
def add(a: int, b: int) -> int:
    # Intentional bug for agent smoke test
    return a - b
PY
cat > "$TMP/test_calc.py" <<'PY'
from calc import add

def test_add():
    assert add(2, 3) == 5
    assert add(-1, 4) == 3

if __name__ == "__main__":
    test_add()
    print("PASS")
PY

(
    cd "$TMP"
    OPENCODE_CONFIG="$CONFIG" "$OPENCODE_BIN" run --standalone \
        "Read calc.py and test_calc.py, fix the bug in calc.py, and verify with python3 test_calc.py."
)

echo
echo "=== 4. Verification ==="
python3 "$TMP/test_calc.py"
