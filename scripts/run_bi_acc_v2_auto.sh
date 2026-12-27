#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

SESSION_NAME="arbo-bi-acc-v2"
GPU_ORDER=("L4")
SCRIPT="$HOME/arbo-tstt-id-runner/scripts/train_arbo_tstt_bi_acc_v2_colab.py"
RCLONE_CONF="$HOME/.config/rclone/rclone.conf"
GDRIVE_DEST="gdrive:arbo-tstt-id-en-accurate-v2/"
INIT_GDRIVE="gdrive:arbo-tstt-id-en-accurate/"
INIT_CKPT_NAME="arbo-tstt-id-en-accurate-epoch=00-val_wer=0.8479.ckpt"
INIT_TSTT_NAME="arbo-tstt-id-en-accurate.q8rs.tstt"
LOCAL_OUT="$HOME/arbo-tstt-id-runner/models_bi_acc_v2"
STATUS_FILE="$HOME/arbo-tstt-id-runner/MORNING_STATUS.txt"

MAX_ROUNDS=40
GPU_RETRY_SLEEP=15
ROTATION_SLEEP=60
POLL_INTERVAL=120
MAX_POLLS=90
TRAIN_TIMEOUT_SEC=9000
EXTRA_TRAIN_ARGS=("$@")

if [[ -z "${HF_TOKEN:-}" && -f "$HOME/.cache/huggingface/token" ]]; then
  HF_TOKEN="$(tr -d '\r\n' < "$HOME/.cache/huggingface/token")"
fi

if [[ ! -f "$SCRIPT" ]]; then
  echo "[auto] ERROR missing training script: $SCRIPT" >&2
  exit 1
fi

if ! command -v colab >/dev/null 2>&1; then
  echo "[auto] ERROR 'colab' CLI not found in PATH ($PATH)" >&2
  exit 1
fi

mkdir -p "$LOCAL_OUT" "$(dirname "$STATUS_FILE")"

SESSION_ACTIVE=0
POLL_PY=""
TMP_FILES=()

register_tmp() {
  TMP_FILES+=("$1")
}

stop_session() {
  if [[ "$SESSION_ACTIVE" -eq 1 ]]; then
    echo "[auto] Stopping Colab session '$SESSION_NAME'..."
    timeout 60 colab stop --session "$SESSION_NAME" >/dev/null 2>&1 || true
    SESSION_ACTIVE=0
  fi
  local sessions_check=""
  sessions_check="$(timeout 30 colab sessions 2>/dev/null || true)"
  if echo "$sessions_check" | grep -qF "$SESSION_NAME"; then
    echo "[auto] Safety cleanup: '$SESSION_NAME' still listed; stopping..."
    timeout 60 colab stop --session "$SESSION_NAME" >/dev/null 2>&1 || true
  fi
}

cleanup() {
  local rc=$?
  stop_session
  local f
  for f in "${TMP_FILES[@]:-}"; do
    [[ -n "$f" ]] && rm -f "$f"
  done
  exit "$rc"
}
trap cleanup EXIT INT TERM

upload_with_retry() {
  local local_path="$1"
  local remote_path="$2"
  local try rc
  for try in 1 2 3 4; do
    rc=0
    timeout 180 colab upload --session "$SESSION_NAME" "$local_path" "$remote_path" || rc=$?
    if [[ "$rc" -eq 0 ]]; then
      return 0
    fi
    echo "[auto] colab upload attempt $try failed (rc=$rc) for $remote_path; retrying in 10s..."
    sleep 10
  done
  return 1
}

download_with_retry() {
  local remote_path="$1"
  local local_path="$2"
  local try rc
  for try in 1 2 3; do
    rc=0
    timeout 180 colab download --session "$SESSION_NAME" "$remote_path" "$local_path" || rc=$?
    if [[ "$rc" -eq 0 && -s "$local_path" ]]; then
      return 0
    fi
    echo "[auto] colab download attempt $try failed (rc=$rc) for $remote_path; retrying in 10s..."
    sleep 10
  done
  return 1
}

run_remote_py() {
  local exec_timeout="$1"
  local code="$2"
  shift 2
  local tmp_py
  tmp_py="$(mktemp /tmp/colab_bi_acc_v2_XXXXXX.py)"
  register_tmp "$tmp_py"
  printf '%s\n' "$code" > "$tmp_py"
  local rc=1 try
  for try in 1 2 3 4 5; do
    rc=0
    timeout $((exec_timeout > 0 ? exec_timeout + 30 : 120)) \
      colab exec --session "$SESSION_NAME" --timeout "$exec_timeout" "$@" --file "$tmp_py" || rc=$?
    if [[ "$rc" -eq 0 ]]; then
      rm -f "$tmp_py"
      return 0
    fi
    echo "[auto] colab exec attempt $try failed (rc=$rc); retrying in 10s..."
    sleep 10
  done
  rm -f "$tmp_py"
  return "$rc"
}

write_status() {
  local outcome="$1"
  local gpu="$2"
  local train_rc="$3"
  local start_bal="$4"
  local end_bal="$5"
  local report_path="$LOCAL_OUT/eval_report_bi_acc_v2.json"
  local log_path="$LOCAL_OUT/train_bi_acc_v2.log"
  local summary=""

  if [[ -s "$report_path" ]]; then
    summary="$(python3 - "$report_path" << 'PYSUM' || true
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
print(f"Elapsed: {data.get('elapsed_sec')}s | Soup: {data.get('soup_checkpoints')}")
ev = data.get("eval") or {}
for name in ("baseline", "after_q8rs", "after_q4"):
    entry = ev.get(name)
    if not isinstance(entry, dict):
        continue
    fid = entry.get("fleurs_id") or {}
    len_ = entry.get("librispeech_en") or {}
    print(
        f"  {name}: "
        f"ID WER={fid.get('wer')} CER={fid.get('cer')} RTF={fid.get('rtf')} | "
        f"EN WER={len_.get('wer')} CER={len_.get('cer')} RTF={len_.get('rtf')}"
    )
PYSUM
)"
  fi

  {
    echo "=== arbo-tstt-id-en-accurate-v2 overnight run ==="
    echo "Timestamp (UTC): $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
    echo "Outcome: $outcome"
    echo "Exit Code: $train_rc"
    echo "GPU: $gpu"
    echo "Drive Dest: $GDRIVE_DEST"
    echo "Local Out: $LOCAL_OUT"
    echo "Eval Report: $report_path ($([[ -s "$report_path" ]] && echo present || echo missing))"
    echo "Train Log: $log_path ($([[ -s "$log_path" ]] && echo present || echo missing))"
    echo "--- Start Balance (colab usage) ---"
    echo "$start_bal"
    echo "--- End Balance (colab usage) ---"
    echo "$end_bal"
    if [[ -n "$summary" ]]; then
      echo "--- Eval Summary ---"
      echo "$summary"
    fi
  } > "$STATUS_FILE"
  echo "[auto] Updated status file: $STATUS_FILE"
}

POLL_PY="$(mktemp /tmp/colab_poll_bi_acc_v2_XXXXXX.py)"
register_tmp "$POLL_PY"
cat << 'PYPOLL' > "$POLL_PY"
import os, subprocess
if os.path.exists("/content/BI_ACC_V2_DONE.txt"):
    with open("/content/BI_ACC_V2_DONE.txt", encoding="utf-8", errors="replace") as fh:
        print("DONE_MARKER:", fh.read().strip())
gpu = subprocess.run(
    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
    capture_output=True,
    text=True,
)
print("GPU:", gpu.stdout.strip() or "n/a")
if os.path.exists("/content/train_bi_acc_v2.log"):
    with open("/content/train_bi_acc_v2.log", encoding="utf-8", errors="replace") as fh:
        all_lines = fh.read().splitlines()
    if os.path.exists("/content/BI_ACC_V2_DONE.txt"):
        print("--- LOG TAIL (DONE) ---")
        for ln in all_lines[-40:]:
            print(ln)
    else:
        for ln in all_lines[-8:]:
            print(ln)
PYPOLL

EXTRA_ARGS_JSON="$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "${EXTRA_TRAIN_ARGS[@]}")"

echo "[auto] Starting autonomous runner (session=$SESSION_NAME, max_rounds=$MAX_ROUNDS, gpus=${GPU_ORDER[*]})"

for ((round = 1; round <= MAX_ROUNDS; round++)); do
  ACQUIRED_GPU=""
  for GPU in "${GPU_ORDER[@]}"; do
    echo "[auto] Round $round/$MAX_ROUNDS at $(date -u '+%Y-%m-%dT%H:%M:%SZ'): requesting $GPU..."
    new_rc=0
    timeout 240 colab new --gpu "$GPU" --session "$SESSION_NAME" || new_rc=$?
    if [[ "$new_rc" -eq 0 ]]; then
      SESSION_ACTIVE=1
      ACQUIRED_GPU="$GPU"
      echo "[auto] Acquired $GPU session '$SESSION_NAME' on round $round."
      break
    fi

    echo "[auto] $GPU acquisition failed (rc=$new_rc); checking colab sessions..."
    sessions_out="$(timeout 30 colab sessions 2>&1 || true)"
    if [[ "$new_rc" -eq 124 ]]; then
      if [[ -n "$sessions_out" ]] && ! echo "$sessions_out" | grep -iqE "no active|0 active|no sessions"; then
        echo "[auto] Timeout rc=124 left active assignment on server; running colab stop --all..."
        timeout 60 colab stop --all >/dev/null 2>&1 || true
      fi
    elif echo "$sessions_out" | grep -qF "$SESSION_NAME"; then
      echo "[auto] Cleaning up partial session '$SESSION_NAME'..."
      timeout 60 colab stop --session "$SESSION_NAME" >/dev/null 2>&1 || true
    fi

    if [[ "$GPU" != "${GPU_ORDER[${#GPU_ORDER[@]} - 1]}" ]]; then
      echo "[auto] Sleeping ${GPU_RETRY_SLEEP}s before trying next GPU..."
      sleep "$GPU_RETRY_SLEEP"
    fi
  done

  if [[ -z "$ACQUIRED_GPU" ]]; then
    echo "[auto] No GPU acquired in round $round; sleeping ${ROTATION_SLEEP}s before next rotation..."
    sleep "$ROTATION_SLEEP"
    continue
  fi

  START_BALANCE="$(timeout 30 colab usage 2>&1 || true)"
  echo "[auto] Start balance recorded for $ACQUIRED_GPU session."

  if ! upload_with_retry "$SCRIPT" "/content/train_arbo_tstt_bi_acc_v2_colab.py"; then
    echo "[auto] ERROR failed to upload training script; releasing session and retrying."
    stop_session
    sleep "$ROTATION_SLEEP"
    continue
  fi

  if [[ -f "$RCLONE_CONF" ]]; then
    if upload_with_retry "$RCLONE_CONF" "/content/rclone.conf"; then
      if ! run_remote_py 120 "import os, shutil
os.makedirs('/root/.config/rclone', exist_ok=True)
shutil.copyfile('/content/rclone.conf', '/root/.config/rclone/rclone.conf')
os.chmod('/root/.config/rclone/rclone.conf', 0o600)
print('rclone.conf installed')"; then
        echo "[auto] WARNING failed to install rclone.conf on remote; continuing."
      fi
    else
      echo "[auto] WARNING failed to upload rclone.conf; continuing without Drive upload."
    fi
  else
    echo "[auto] WARNING local rclone.conf not found at $RCLONE_CONF."
  fi

  EXEC_ENV_ARGS=(--env "ARBO_EXTRA_ARGS_JSON=$EXTRA_ARGS_JSON")
  if [[ -n "${HF_TOKEN:-}" ]]; then
    EXEC_ENV_ARGS+=(--env "HF_TOKEN=$HF_TOKEN")
  fi

  LAUNCHER_CODE="$(cat << PYLAUNCH
import json, os, shlex, subprocess

extra_args = json.loads(os.environ.get("ARBO_EXTRA_ARGS_JSON", "[]"))
gdrive_dest = "${GDRIVE_DEST}"
init_gdrive = "${INIT_GDRIVE}"
init_ckpt_name = "${INIT_CKPT_NAME}"
init_tstt_name = "${INIT_TSTT_NAME}"
train_timeout = ${TRAIN_TIMEOUT_SEC}

cmd = [
    "python3", "-u", "/content/train_arbo_tstt_bi_acc_v2_colab.py",
    "--resume-ckpt", f"/content/init/{init_ckpt_name}",
    "--baseline-tstt", f"/content/init/{init_tstt_name}",
    "--gdrive-dest", gdrive_dest,
    *extra_args,
]
cmd_str = " ".join(shlex.quote(x) for x in cmd)
ckpt_remote = shlex.quote(f"{init_gdrive.rstrip('/')}/{init_ckpt_name}")
tstt_remote = shlex.quote(f"{init_gdrive.rstrip('/')}/{init_tstt_name}")
ckpt_local_raw = f"/content/init/{init_ckpt_name}"
tstt_local_raw = f"/content/init/{init_tstt_name}"
ckpt_local = shlex.quote(ckpt_local_raw)
tstt_local = shlex.quote(tstt_local_raw)
log_dest = shlex.quote(f"{gdrive_dest.rstrip('/')}/train_bi_acc_v2.log")

wrapper = f"""#!/usr/bin/env bash
set -uo pipefail
export PYTHONUNBUFFERED=1
rm -f /content/BI_ACC_V2_DONE.txt

echo "[bg] Starting setup at \$(date -u +%Y-%m-%dT%H:%M:%SZ)"
python3 -c "import nemo.collections.asr, soundfile, pyarrow, huggingface_hub" 2>/dev/null || \\
  pip install -q "nemo_toolkit[asr]" soundfile pyarrow huggingface_hub
which rclone >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq rclone)

mkdir -p /content/init /content/arbo-bi-work/tokenizer_bilingual_bpe_1024
echo "[bg] Downloading reconstructed tokenizer_ep0 into /content/arbo-bi-work/tokenizer_bilingual_bpe_1024/..."
python3 -c "import os, shutil; from huggingface_hub import hf_hub_download; tok=os.environ.get('HF_TOKEN') or None; [shutil.copyfile(hf_hub_download(repo_id='arbo-team/arbo-tstt-id-ckpts', filename='tokenizer_ep0/'+fn, repo_type='model', token=tok), '/content/arbo-bi-work/tokenizer_bilingual_bpe_1024/'+fn) for fn in ('tokenizer.model','tokenizer.vocab','vocab.txt')]; print('[bg] tokenizer_ep0 OK:', sorted(os.listdir('/content/arbo-bi-work/tokenizer_bilingual_bpe_1024')))" || true
if [[ ! -s {ckpt_local} ]]; then
  echo "[bg] Downloading init checkpoint from private Hugging Face repo (arbo-team/arbo-tstt-id-ckpts)..."
  python3 -c "import os, shutil; from huggingface_hub import hf_hub_download; p=hf_hub_download(repo_id='arbo-team/arbo-tstt-id-ckpts', filename={init_ckpt_name!r}, repo_type='model', token=os.environ.get('HF_TOKEN') or None); shutil.copyfile(p, {ckpt_local_raw!r}); print('[bg] HF init ckpt downloaded:', os.path.getsize({ckpt_local_raw!r}))" || true
fi
if [[ ! -s {ckpt_local} ]]; then
  echo "[bg] HF download failed; falling back to Google Drive rclone with retries..."
  for i in 1 2 3 4 5; do
    rclone copyto {ckpt_remote} {ckpt_local} --drive-pacer-min-sleep 200ms --retries 5 --low-level-retries 10 && break
    sleep \$((i * 20))
  done
fi
if [[ ! -s {tstt_local} ]]; then
  echo "[bg] Downloading baseline tstt from public Hugging Face repo (arbo-team/arbo-tstt-id)..."
  python3 -c "import os, shutil; from huggingface_hub import hf_hub_download; p=hf_hub_download(repo_id='arbo-team/arbo-tstt-id', filename={init_tstt_name!r}, repo_type='model', token=os.environ.get('HF_TOKEN') or None); shutil.copyfile(p, {tstt_local_raw!r}); print('[bg] HF baseline tstt downloaded:', os.path.getsize({tstt_local_raw!r}))" || true
fi
if [[ ! -s {tstt_local} ]]; then
  echo "[bg] HF baseline failed; falling back to Google Drive rclone..."
  rclone copyto {tstt_remote} {tstt_local} --drive-pacer-min-sleep 200ms --retries 3 --low-level-retries 5 || true
fi

if [[ ! -s {ckpt_local} ]] || [[ ! -s /content/arbo-bi-work/tokenizer_bilingual_bpe_1024/tokenizer.model ]]; then
  echo "[bg] ERROR missing init ckpt or tokenizer.model"
  rc=2
else
  echo "[bg] Preflight testing load_from_checkpoint (before downloading 107k clips)..."
  python3 -c "from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel; m=EncDecHybridRNNTCTCBPEModel.load_from_checkpoint({ckpt_local_raw!r}, map_location='cpu'); print('[bg] PREFLIGHT_LOAD_OK vocab=', len(m.decoder.vocabulary), 'ctc_shape=', tuple(m.ctc_decoder.decoder_layers[0].weight.shape))"
  prc=\$?
  if [[ \$prc -ne 0 ]]; then
    echo "[bg] ERROR preflight load_from_checkpoint failed (rc=\$prc); aborting before dataset download!"
    rc=\$prc
  else
    echo "[bg] Running training (timeout={train_timeout}s)..."
    timeout {train_timeout} {cmd_str}
    rc=\$?
  fi
fi

echo "[bg] Training exited with rc=\$rc at \$(date -u +%Y-%m-%dT%H:%M:%SZ)"
if command -v rclone >/dev/null 2>&1 && [[ -f /root/.config/rclone/rclone.conf ]]; then
  rclone copyto /content/train_bi_acc_v2.log {log_dest} --retries 3 --low-level-retries 5 || true
fi
echo "EXIT=\$rc \$(date -u +%Y-%m-%dT%H:%M:%SZ)" > /content/BI_ACC_V2_DONE.txt
exit \$rc
"""

with open("/content/run_bi_acc_v2_bg.sh", "w", encoding="utf-8") as fh:
    fh.write(wrapper)
os.chmod("/content/run_bi_acc_v2_bg.sh", 0o755)
for stale in ("/content/BI_ACC_V2_DONE.txt", "/content/train_bi_acc_v2.log"):
    if os.path.exists(stale):
        os.remove(stale)

env = os.environ.copy()
p = subprocess.Popen(
    ["nohup", "bash", "-c", "bash /content/run_bi_acc_v2_bg.sh >> /content/train_bi_acc_v2.log 2>&1"],
    env=env,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
)
print("LAUNCHED_BG_PID:", p.pid)
PYLAUNCH
)"

  if ! run_remote_py 90 "$LAUNCHER_CODE" "${EXEC_ENV_ARGS[@]}"; then
    echo "[auto] ERROR failed to launch remote background job; releasing session and retrying."
    stop_session
    sleep "$ROTATION_SLEEP"
    continue
  fi

  consec_errors=0
  session_lost=0
  done_detected=0
  done_line=""

  for ((poll = 1; poll <= MAX_POLLS; poll++)); do
    sleep "$POLL_INTERVAL"
    echo "[auto] === POLL $poll/$MAX_POLLS (round $round, $ACQUIRED_GPU) $(date -u '+%Y-%m-%dT%H:%M:%SZ') ==="
    poll_rc=0
    poll_out="$(timeout 60 colab exec --session "$SESSION_NAME" --timeout 45 --file "$POLL_PY" 2>&1)" || poll_rc=$?
    echo "$poll_out"

    if [[ "$poll_rc" -ne 0 ]] || echo "$poll_out" | grep -iqE "session.*not found|no such session|disconnected|connection reset|session.*closed|runtime.*terminated"; then
      consec_errors=$((consec_errors + 1))
      echo "[auto] Poll error detected ($consec_errors/2, rc=$poll_rc)."
      if [[ "$consec_errors" -ge 2 ]]; then
        echo "[auto] Lost Colab session after 2 consecutive errors; breaking out to retry."
        session_lost=1
        break
      fi
      continue
    fi

    consec_errors=0
    if echo "$poll_out" | grep -q "DONE_MARKER:"; then
      done_detected=1
      done_line="$(echo "$poll_out" | grep -m1 "DONE_MARKER:" || true)"
      echo "[auto] Remote job finished: $done_line"
      break
    fi
  done

  if [[ "$session_lost" -eq 1 ]]; then
    stop_session
    SESSION_ACTIVE=0
    sleep "$ROTATION_SLEEP"
    continue
  fi

  train_rc=1
  if [[ "$done_detected" -eq 1 ]]; then
    parsed_rc="$(echo "$done_line" | sed -nE 's/.*EXIT=([0-9]+).*/\1/p')"
    train_rc="${parsed_rc:-1}"
  else
    echo "[auto] Reached MAX_POLLS ($MAX_POLLS) without DONE_MARKER."
    train_rc=124
  fi

  echo "[auto] Downloading eval_report_bi_acc_v2.json, log, and .tstt models -> $LOCAL_OUT"
  download_with_retry "arbo-bi-acc-v2-out/eval_report_bi_acc_v2.json" "$LOCAL_OUT/eval_report_bi_acc_v2.json" || \
    download_with_retry "/content/arbo-bi-acc-v2-out/eval_report_bi_acc_v2.json" "$LOCAL_OUT/eval_report_bi_acc_v2.json" || true
  download_with_retry "train_bi_acc_v2.log" "$LOCAL_OUT/train_bi_acc_v2.log" || \
    download_with_retry "/content/train_bi_acc_v2.log" "$LOCAL_OUT/train_bi_acc_v2.log" || true
  if [[ "$train_rc" -eq 0 ]]; then
    for mf in arbo-tstt-id-en-accurate-v2.q8rs.tstt arbo-tstt-id-en-accurate-v2.q4.tstt arbo-tstt-id-en-accurate-v2.q8.tstt; do
      download_with_retry "arbo-bi-acc-v2-out/$mf" "$LOCAL_OUT/$mf" || \
        download_with_retry "/content/arbo-bi-acc-v2-out/$mf" "$LOCAL_OUT/$mf" || true
    done
  fi

  if [[ ! -s "$LOCAL_OUT/eval_report_bi_acc_v2.json" ]] && command -v rclone >/dev/null 2>&1 && [[ -f "$RCLONE_CONF" ]]; then
    echo "[auto] Trying Drive fallback for eval_report_bi_acc_v2.json..."
    rclone copyto "${GDRIVE_DEST}eval_report_bi_acc_v2.json" "$LOCAL_OUT/eval_report_bi_acc_v2.json" --retries 3 || true
  fi

  END_BALANCE="$(timeout 30 colab usage 2>&1 || true)"
  stop_session

  if [[ "$train_rc" -eq 0 && -s "$LOCAL_OUT/eval_report_bi_acc_v2.json" ]]; then
    write_status "SUCCESS" "$ACQUIRED_GPU" "$train_rc" "$START_BALANCE" "$END_BALANCE"
    echo "[auto] SUCCESS: eval_report_bi_acc_v2.json verified at $LOCAL_OUT/eval_report_bi_acc_v2.json"
    exit 0
  fi

  write_status "RETRYING_AFTER_FAILURE" "$ACQUIRED_GPU" "$train_rc" "$START_BALANCE" "$END_BALANCE"
  echo "[auto] Run incomplete (train_rc=$train_rc, report_exists=$([[ -s "$LOCAL_OUT/eval_report_bi_acc_v2.json" ]] && echo yes || echo no)); sleeping ${ROTATION_SLEEP}s before retry..."
  sleep "$ROTATION_SLEEP"
done

FINAL_BALANCE="$(timeout 30 colab usage 2>&1 || true)"
write_status "FAILED_MAX_ROUNDS" "none" "1" "n/a" "$FINAL_BALANCE"
echo "[auto] Exhausted all $MAX_ROUNDS rounds without completing successfully." >&2
exit 1
