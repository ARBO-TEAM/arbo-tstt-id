import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

HF_CKPT_REPO = "arbo-team/arbo-tstt-id-ckpts"
HF_PREFIX = "v5_scale"
EP_NEMO_RE = re.compile(rf"^{re.escape(HF_PREFIX)}/v5_ep\d+\.nemo$")

tmp_tok = Path("/content/.hf_token")
dst_tok = Path("/root/.cache/huggingface/token")
if tmp_tok.is_file():
    dst_tok.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(tmp_tok), str(dst_tok))
    os.chmod(dst_tok, stat.S_IRUSR | stat.S_IWUSR)
    print("[setup] HF token installed to /root/.cache/huggingface/token (chmod 600).", flush=True)
else:
    print("[setup] ERROR: /content/.hf_token missing!", flush=True)
    sys.exit(2)

gpu_info = subprocess.run(
    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
    capture_output=True,
    text=True,
    check=False,
)
gpu_line = gpu_info.stdout.strip().splitlines()[0] if gpu_info.stdout.strip() else "unknown,0"
parts = [p.strip() for p in gpu_line.split(",")]
gpu_name = parts[0] if parts else "unknown"
vram_mib = int(float(parts[1])) if len(parts) > 1 and parts[1].replace(".", "", 1).isdigit() else 0

if vram_mib >= 70000:
    bs, ga, wbs, nw = "192", "1", "128", "8"
elif vram_mib >= 35000:
    bs, ga, wbs, nw = "96", "2", "96", "6"
elif vram_mib >= 20000:
    bs, ga, wbs, nw = "32", "6", "48", "4"
else:
    bs, ga, wbs, nw = "16", "12", "16", "4"

eff_bs = int(bs) * int(ga)
print(
    f"[setup] GPU: {gpu_name} ({vram_mib} MiB) -> bs={bs} ga={ga} (eff={eff_bs}) "
    f"whisper_bs={wbs} workers={nw}",
    flush=True,
)
if "A100" not in gpu_name and "L4" not in gpu_name:
    print(f"[setup] WARNING: unexpected GPU ({gpu_name}); continuing cautiously.", flush=True)

print("[setup] Checking disk headroom (df -h):", flush=True)
subprocess.run(["df", "-h"], check=False)

print("[setup] Installing packages...", flush=True)
subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "nemo_toolkit[asr]",
        "soundfile",
        "pyarrow",
        "sentencepiece",
        "huggingface_hub",
        "transformers",
        "soxr",
    ],
    check=True,
)
print("[setup] Packages ready.", flush=True)

script = "/content/train_bi_acc_v5_a100.py"

print("\n[phase1] Running --smoke-test --no-yodas (~2-4 min)...", flush=True)
p1 = subprocess.run(
    [
        sys.executable,
        "-u",
        script,
        "--smoke-test",
        "--no-yodas",
        "--batch-size",
        bs,
        "--grad-accum",
        ga,
        "--num-workers",
        nw,
        "--hf-prefix",
        "v5_smoke_test",
        "--work-dir",
        "/content/arbo-v5-smoke-work",
        "--out-dir",
        "/content/arbo-v5-smoke-out",
    ],
    check=False,
)
if p1.returncode != 0:
    print(f"[phase1] FAILED with rc={p1.returncode}! Aborting before full run to protect CU.", flush=True)
    sys.exit(p1.returncode)

shutil.rmtree("/content/arbo-v5-smoke-work", ignore_errors=True)
shutil.rmtree("/content/arbo-v5-smoke-out", ignore_errors=True)
print("[phase1] SMOKE TEST PASSED! Proceeding to Phase 2 full v5 run...\n", flush=True)

has_resume_ckpt = False
try:
    from huggingface_hub import HfApi

    token = dst_tok.read_text(encoding="utf-8").strip()
    repo_files = HfApi(token=token).list_repo_files(HF_CKPT_REPO, repo_type="model")
    matches = sorted(fn for fn in repo_files if EP_NEMO_RE.match(fn))
    if matches:
        has_resume_ckpt = True
        print(f"[phase2] Found existing v5 checkpoint(s) on HF: {matches}; enabling --resume-from-hf.", flush=True)
    else:
        print(f"[phase2] No existing {HF_PREFIX}/v5_ep*.nemo found; starting fresh from v4_scale/v4_ep00.nemo.", flush=True)
except Exception as exc:
    print(f"[phase2] WARNING could not inspect HF checkpoints ({exc}); starting without --resume-from-hf.", flush=True)

cmd = [
    sys.executable,
    "-u",
    script,
    "--max-gs2",
    "750000",
    "--max-cv11",
    "22906",
    "--max-en",
    "25000",
    "--fleurs-upsample",
    "3",
    "--yodas-shards",
    "1,2",
    "--max-yodas",
    "30000",
    "--save-yodas-hf",
    "--whisper-batch-size",
    wbs,
    "--batch-size",
    bs,
    "--grad-accum",
    ga,
    "--num-workers",
    nw,
    "--epochs",
    "2",
    "--lr",
    "3.5e-5",
    "--min-lr",
    "1.5e-6",
    "--warmup-steps",
    "400",
    "--hf-prefix",
    HF_PREFIX,
    "--skip-baseline-eval",
    "--work-dir",
    "/content/arbo-v5-work",
    "--out-dir",
    "/content/arbo-v5-out",
]
if has_resume_ckpt:
    cmd.append("--resume-from-hf")

print("[phase2] Launching full v5 A100 scaling run...", flush=True)
p2 = subprocess.run(cmd, check=False)
print(f"[phase2] FINISHED with rc={p2.returncode}", flush=True)
sys.exit(p2.returncode)
