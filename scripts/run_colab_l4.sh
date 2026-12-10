#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TRAIN_SCRIPT="${SCRIPT_DIR}/train_arbo_tstt_id_colab.py"

SESSION_NAME="${SESSION_NAME:-arbo-tstt-id-l4}"
GPU_TYPE="${GPU_TYPE:-L4}"
RETRY_INTERVAL="${RETRY_INTERVAL:-300}"
RCLONE_CONF="${RCLONE_CONF:-${HOME}/.config/rclone/rclone.conf}"
GDRIVE_DEST="${GDRIVE_DEST:-gdrive:arbo-tstt-id/}"
LOCAL_OUT_DIR="${LOCAL_OUT_DIR:-${REPO_ROOT}/models}"
EXTRA_TRAIN_ARGS=("$@")

if [[ -z "${HF_TOKEN:-}" && -f "${HOME}/.cache/huggingface/token" ]]; then
  HF_TOKEN="$(tr -d '\r\n' < "${HOME}/.cache/huggingface/token")"
fi

if [[ ! -f "${TRAIN_SCRIPT}" ]]; then
  echo "[runner] ERROR missing training script: ${TRAIN_SCRIPT}" >&2
  exit 1
fi

if ! command -v colab >/dev/null 2>&1; then
  echo "[runner] ERROR 'colab' CLI not found in PATH" >&2
  exit 1
fi

mkdir -p "${LOCAL_OUT_DIR}"

SESSION_ACTIVE=0
cleanup() {
  local rc=$?
  if [[ "${SESSION_ACTIVE}" -eq 1 ]]; then
    echo "[runner] Releasing Colab session '${SESSION_NAME}' to prevent CU leak..."
    colab stop --session "${SESSION_NAME}" >/dev/null 2>&1 || true
    SESSION_ACTIVE=0
  fi
  exit "${rc}"
}
trap cleanup EXIT INT TERM

echo "[runner] Acquiring Colab ${GPU_TYPE} session '${SESSION_NAME}' (retry every ${RETRY_INTERVAL}s)..."
attempt=0
while true; do
  attempt=$((attempt + 1))
  echo "[runner] Attempt ${attempt} at $(date -u '+%Y-%m-%dT%H:%M:%SZ'): colab new --gpu ${GPU_TYPE} --session ${SESSION_NAME}"
  if colab new --gpu "${GPU_TYPE}" --session "${SESSION_NAME}"; then
    SESSION_ACTIVE=1
    echo "[runner] Acquired ${GPU_TYPE} session '${SESSION_NAME}' on attempt ${attempt}."
    break
  fi
  echo "[runner] ${GPU_TYPE} unavailable; sleeping ${RETRY_INTERVAL}s before retry..."
  sleep "${RETRY_INTERVAL}"
done

echo "[runner] Uploading ${TRAIN_SCRIPT} -> /content/train_arbo_tstt_id_colab.py"
colab upload --session "${SESSION_NAME}" "${TRAIN_SCRIPT}" "/content/train_arbo_tstt_id_colab.py"

run_remote_py() {
  local timeout="$1"
  local code="$2"
  shift 2
  local tmp_py
  tmp_py="$(mktemp /tmp/colab_exec_XXXXXX.py)"
  printf '%s\n' "${code}" > "${tmp_py}"
  local rc=1
  local try
  for try in 1 2 3 4 5; do
    rc=0
    timeout $((timeout > 0 ? timeout + 20 : 120)) colab exec --session "${SESSION_NAME}" --timeout "${timeout}" "$@" --file "${tmp_py}" || rc=$?
    if [[ "${rc}" -eq 0 ]]; then
      break
    fi
    echo "[runner] colab exec attempt ${try} failed (rc=${rc}); retrying in 10s..."
    sleep 10
  done
  rm -f "${tmp_py}"
  return "${rc}"
}

if [[ -f "${RCLONE_CONF}" ]]; then
  echo "[runner] Uploading rclone config -> /content/rclone.conf"
  colab upload --session "${SESSION_NAME}" "${RCLONE_CONF}" "/content/rclone.conf"
  run_remote_py 120 "import os, shutil
os.makedirs('/root/.config/rclone', exist_ok=True)
shutil.copyfile('/content/rclone.conf', '/root/.config/rclone/rclone.conf')
print('rclone.conf installed')"
else
  echo "[runner] No local rclone.conf at ${RCLONE_CONF}; continuing without Drive sync."
fi

echo "[runner] Launching detached background install + training in Colab..."
TRAIN_CMD=(python3 -u /content/train_arbo_tstt_id_colab.py --gdrive-dest "${GDRIVE_DEST}")
if [[ "${#EXTRA_TRAIN_ARGS[@]}" -gt 0 ]]; then
  TRAIN_CMD+=("${EXTRA_TRAIN_ARGS[@]}")
fi

TRAIN_CMD_JSON="$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "${TRAIN_CMD[@]}")"
echo "[runner] Training command: ${TRAIN_CMD[*]}"

EXEC_ENV_ARGS=()
if [[ -n "${HF_TOKEN:-}" ]]; then
  EXEC_ENV_ARGS+=(--env "HF_TOKEN=${HF_TOKEN}")
fi

run_remote_py 60 "import os, shlex, subprocess
cmd = ${TRAIN_CMD_JSON}
token = os.environ.get('HF_TOKEN', '')
cmd_str = ' '.join(shlex.quote(x) for x in cmd)
wrapper = f'''#!/usr/bin/env bash
set -e
export HF_TOKEN=\"{token}\"
export PYTHONUNBUFFERED=1
python3 -c \"import nemo, datasets, sentencepiece, pyarrow\" 2>/dev/null || pip install -q \"nemo_toolkit[asr]\" datasets sentencepiece soundfile soxr pyarrow
which rclone >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq rclone)
{cmd_str}
'''
with open('/content/run_bg.sh', 'w') as f:
    f.write(wrapper)
os.chmod('/content/run_bg.sh', 0o755)
for stale in ('/content/TRAIN_DONE.txt', '/content/train.log'):
    if os.path.exists(stale):
        os.remove(stale)
p = subprocess.Popen(['nohup', 'bash', '-c', 'bash /content/run_bg.sh > /content/train.log 2>&1; rc=\$?; echo \"EXIT=\$rc \$(date -u +%Y-%m-%dT%H:%M:%SZ)\" > /content/TRAIN_DONE.txt'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
print('LAUNCHED_BG_PID:', p.pid)" "${EXEC_ENV_ARGS[@]}"

POLL_PY="$(mktemp /tmp/colab_poll_XXXXXX.py)"
cat << 'PYCHK' > "${POLL_PY}"
import os, subprocess
if os.path.exists("/content/TRAIN_DONE.txt"):
    print("DONE_MARKER:", open("/content/TRAIN_DONE.txt").read().strip())
gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
print("GPU:", gpu)
if os.path.exists("/content/train.log"):
    for ln in open("/content/train.log", errors="replace").read().splitlines()[-12:]:
        print(ln)
PYCHK

while true; do
  sleep 120
  echo "[runner] === POLL $(date -u '+%Y-%m-%dT%H:%M:%SZ') ==="
  POLL_OUT="$(timeout 60 colab exec --session "${SESSION_NAME}" --timeout 45 --file "${POLL_PY}" 2>&1 || true)"
  echo "${POLL_OUT}"
  if echo "${POLL_OUT}" | grep -q "DONE_MARKER:"; then
    echo "[runner] Remote training finished."
    break
  fi
done
rm -f "${POLL_PY}"

echo "[runner] Downloading eval_report.json, arbo-tstt-id-tiny.q8.tstt, arbo-tstt-id-tiny.q8rs.tstt, and train.log -> ${LOCAL_OUT_DIR}"
colab download --session "${SESSION_NAME}" "/content/arbo-out/eval_report.json" "${LOCAL_OUT_DIR}/eval_report.json" || true
colab download --session "${SESSION_NAME}" "/content/arbo-out/arbo-tstt-id-tiny.q8.tstt" "${LOCAL_OUT_DIR}/arbo-tstt-id-tiny.q8.tstt" || true
colab download --session "${SESSION_NAME}" "/content/arbo-out/arbo-tstt-id-tiny.q8rs.tstt" "${LOCAL_OUT_DIR}/arbo-tstt-id-tiny.q8rs.tstt" || true
colab download --session "${SESSION_NAME}" "/content/train.log" "${LOCAL_OUT_DIR}/train.log" || true

if [[ -f "${RCLONE_CONF}" ]]; then
  echo "[runner] Verifying Google Drive artifacts at ${GDRIVE_DEST}..."
  if command -v rclone >/dev/null 2>&1; then
    rclone ls "${GDRIVE_DEST}"
  else
    run_remote_py 120 "import subprocess; subprocess.run(['rclone', 'ls', '${GDRIVE_DEST}'], check=False)"
  fi
fi

echo "[runner] Completed. Artifacts saved in ${LOCAL_OUT_DIR}"
ls -lh "${LOCAL_OUT_DIR}/eval_report.json" "${LOCAL_OUT_DIR}/arbo-tstt-id-tiny.q8.tstt"
