# Running `train_bi_tdt_v6.py` on Colab Web L4

Use a **Colab L4 (22.5 GB VRAM)** runtime (A100 40/80 GB also auto-scales cleanly).
Store `HF_TOKEN` in **Colab Secrets** (key icon in the left sidebar) with access to:
- gated `speechcolab/gigaspeech2` (license accepted on Hugging Face)
- private `arbo-team/arbo-tstt-id-ckpts` (read + write)

## Single-Cell Runbook (install, smoke check, full 3-epoch v6 hybrid TDT+CTC run)

Upload `E:\test\arbo-tstt-id\scripts\train_bi_tdt_v6.py` to `/content/train_bi_tdt_v6.py`, then run this single cell:

```python
import os
from pathlib import Path

from google.colab import userdata

os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN").strip()
assert Path("/content/train_bi_tdt_v6.py").is_file(), "Upload train_bi_tdt_v6.py to /content/ first."

!pip install -q "nemo_toolkit[asr]" "soundfile" "pyarrow" "sentencepiece" "huggingface_hub" "soxr"

# Optional fast smoke test (verifies preflight, grafting, hybrid TDT+CTC loss, HF upload):
# !python3 -u /content/train_bi_tdt_v6.py --smoke-test --no-yodas --hf-prefix v6_smoke_test --skip-export

# Full 3-epoch v6 run (reuses archived datasets/yodas3_s12_20k.tar with ZERO Whisper CU cost):
# Auto-batch: L4 -> bs=24 ga=8 (eff=192, nw=8), A100 -> bs=64 ga=3 (eff=192, nw=8), bf16-mixed.
!python3 -u /content/train_bi_tdt_v6.py \
  --init-encoder-nemo v5_scale/v5_ep01.nemo \
  --use-hf-yodas \
  --yodas-hf-tar datasets/yodas3_s12_20k.tar \
  --yodas-hf-manifest datasets/yodas3_id.jsonl \
  --max-gs2 750000 \
  --max-cv11 22906 \
  --max-en 25000 \
  --fleurs-upsample 3 \
  --max-yodas 20000 \
  --vocab-size 1024 \
  --epochs 3 \
  --lr 1e-4 \
  --min-lr 2e-6 \
  --warmup-steps 500 \
  --head-warmup-steps 500 \
  --ctc-loss-weight 0.3 \
  --freeze-bn \
  --tstt-repo /content/tstt-v6 \
  --hf-prefix v6_tdt
```

## Resume After Disconnect

Re-run with `--resume-from-hf` and the same `--hf-prefix`:

```bash
!python3 -u /content/train_bi_tdt_v6.py \
  --resume-from-hf \
  --use-hf-yodas \
  --epochs 3 \
  --hf-prefix v6_tdt
```

## Uploaded Private Artifacts (`arbo-team/arbo-tstt-id-ckpts/v6_tdt/`)

- Per-epoch checkpoints: `v6_ep00.nemo`, `v6_ep01.nemo`, `v6_ep02.nemo`, plus `progress.json`.
- Dual `.tstt` exports from the best epoch:
  - TDT+CTC v2: `arbo-tstt-id-en-tdt-v6-tdt.q8rs.tstt`, `arbo-tstt-id-en-tdt-v6-tdt.q4.tstt`
  - CTC-only v1: `arbo-tstt-id-en-tdt-v6-ctc.q8rs.tstt`, `arbo-tstt-id-en-tdt-v6-ctc.q4.tstt`
- Dual evaluation report: `eval_report_v6.json` (`val_id_digits`, `val_id_numwords`, `val_id_no_digit`, `val_en_200`).

Do not promote to public Hugging Face until after inspecting `eval_report_v6.json`.
