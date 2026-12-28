#!/usr/bin/env bash
set -uo pipefail

COLAB="$HOME/.local/bin/colab"
SESSION="arbo-v5-a100"
DIR="$HOME/arbo-v5"
LOG="$HOME/arbo-v5/v5_a100.log"
RETRY_SEC=300
MAX_TRIES=288
GPU_LIST="${GPU_LIST:-A100}"

mkdir -p "$DIR"

SESSION_ACTIVE=0
cleanup() {
    local rc=$?
    if [ "$SESSION_ACTIVE" -eq 1 ]; then
        echo "[launcher] Stopping Colab session $SESSION to protect CU (rc=$rc)..." | tee -a "$LOG"
        "$COLAB" stop -s "$SESSION" >> "$LOG" 2>&1 || true
    fi
    echo "[launcher] Balance check:" | tee -a "$LOG"
    "$COLAB" usage >> "$LOG" 2>&1 || true
    echo "[launcher] EXIT rc=$rc at $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$LOG"
    exit $rc
}
trap cleanup EXIT

echo "=== ARBO v5 A100 Launcher started $(date -u +%Y-%m-%dT%H:%M:%SZ) (GPU_LIST=$GPU_LIST) ===" | tee -a "$LOG"
"$COLAB" usage 2>&1 | tee -a "$LOG" || true

test -s "$DIR/train_bi_acc_v5_a100.py" || { echo "[launcher] ERROR: missing trainer script"; exit 2; }
test -s "$DIR/run_remote_v5.py" || { echo "[launcher] ERROR: missing run_remote_v5.py"; exit 2; }
test -s "$HOME/.cache/huggingface/token" || { echo "[launcher] ERROR: missing HF token file"; exit 2; }

ACQUIRED=0
ACQUIRED_GPU=""
for i in $(seq 1 "$MAX_TRIES"); do
    for GPU in $GPU_LIST; do
        echo "[retry $i/$MAX_TRIES] $(date -u +%Y-%m-%dT%H:%M:%SZ) Requesting $GPU session '$SESSION'..." | tee -a "$LOG"
        if "$COLAB" new -s "$SESSION" --gpu "$GPU" >> "$LOG" 2>&1; then
            SESSION_ACTIVE=1
            ACQUIRED=1
            ACQUIRED_GPU="$GPU"
            echo "[retry $i] $GPU ACQUIRED!" | tee -a "$LOG"
            break 2
        fi
        echo "[retry $i] $GPU unavailable." | tee -a "$LOG"
    done
    echo "[retry $i] All of [$GPU_LIST] unavailable; sleeping ${RETRY_SEC}s..." | tee -a "$LOG"
    sleep "$RETRY_SEC"
done

if [ "$ACQUIRED" -ne 1 ]; then
    echo "[launcher] ERROR: could not acquire GPU from [$GPU_LIST] after $MAX_TRIES tries." | tee -a "$LOG"
    exit 1
fi

echo "[upload] Uploading trainer script and HF token (silently)..." | tee -a "$LOG"
"$COLAB" upload -s "$SESSION" "$DIR/train_bi_acc_v5_a100.py" /content/train_bi_acc_v5_a100.py >> "$LOG" 2>&1 || exit 3
"$COLAB" upload -s "$SESSION" "$HOME/.cache/huggingface/token" /content/.hf_token >> "$LOG" 2>&1 || exit 3

echo "[exec] Starting Phase 1 (smoke test) + Phase 2 (full v5) on $ACQUIRED_GPU..." | tee -a "$LOG"
"$COLAB" exec -s "$SESSION" --timeout 0 -f "$DIR/run_remote_v5.py" 2>&1 | tee -a "$LOG"
RC=${PIPESTATUS[0]}
echo "[exec] Remote run exited with rc=$RC" | tee -a "$LOG"
exit "$RC"
