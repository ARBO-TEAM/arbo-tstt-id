# Running `train_bi_acc_v4_l4_safe.py` on Colab Web L4

Use a **Colab L4 (22.5 GB VRAM)** runtime and store `HF_TOKEN` in **Colab Secrets** (key icon in the left sidebar) with access to:
- gated `speechcolab/gigaspeech2` (accept license on HF first)
- private `arbo-team/arbo-tstt-id-ckpts` (read + write)

## 1. Install dependencies & fetch script (single Colab cell)

```python
!pip install -q "nemo_toolkit[asr]" "soundfile" "pyarrow" "sentencepiece" "huggingface_hub" "transformers" "soxr"
!mkdir -p /content/arbo-tstt-id/scripts
# Upload E:\test\arbo-tstt-id\scripts\train_bi_acc_v4_l4_safe.py to /content/arbo-tstt-id/scripts/
# (or git clone your private/local copy into /content/arbo-tstt-id)
```

## 2. Fast smoke test (verify preflight, FLAC extraction, BN freeze, NaN guard, HF upload)

Run `--no-yodas` on smoke test so it skips downloading the 8 GB YODAS tar + Whisper weights:

```bash
!python3 -u /content/arbo-tstt-id/scripts/train_bi_acc_v4_l4_safe.py \
  --smoke-test \
  --no-yodas \
  --hf-prefix v4_smoke_test
```

## 3. Full run: 250k GS2 (FLAC) + CV11 + FLEURS x3 + 25k EN + 3 YODAS shards (Whisper SDPA)

```bash
!python3 -u /content/arbo-tstt-id/scripts/train_bi_acc_v4_l4_safe.py \
  --max-gs2 250000 \
  --max-cv11 29750 \
  --max-en 25000 \
  --fleurs-upsample 3 \
  --yodas-shards 0,1,2 \
  --whisper-batch-size 32 \
  --batch-size 32 \
  --grad-accum 2 \
  --epochs 3 \
  --lr 5e-5 \
  --min-lr 2e-6 \
  --warmup-steps 500 \
  --hf-prefix v4_scale
```

For a faster pure GS2+CV11+FLEURS+EN run (skips Whisper entirely), replace `--yodas-shards 0,1,2` with `--no-yodas`.

## 4. Resume after Colab disconnect

Pass `--resume-from-hf` with the same `--hf-prefix`. It downloads the latest `v4_epXX.nemo` and `progress.json` from `arbo-team/arbo-tstt-id-ckpts/v4_scale/` and continues from `last_epoch + 1`:

```bash
!python3 -u /content/arbo-tstt-id/scripts/train_bi_acc_v4_l4_safe.py \
  --resume-from-hf \
  --max-gs2 250000 \
  --max-cv11 29750 \
  --max-en 25000 \
  --fleurs-upsample 3 \
  --yodas-shards 0,1,2 \
  --epochs 3 \
  --hf-prefix v4_scale
```

Artifacts (`v4_epXX.nemo`, `progress.json`, best `.q8rs.tstt`, `.q4.tstt`, and `eval_report_v4.json`) are uploaded only to private `arbo-team/arbo-tstt-id-ckpts/<prefix>/`. Promote manually after inspecting `eval_report_v4.json`.
