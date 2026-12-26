# ARBO TSTT ID

**Live Browser Demo (100% Client-Side WebAssembly, 0% Server Cost)**: https://arbo-team.github.io/arbo-tstt-id-demo/
**Pretrained Weights (Hugging Face)**: https://huggingface.co/arbo-team/arbo-tstt-id

Indonesian-first and bilingual (ID + EN) Speech-to-Text models built on NVIDIA NeMo Conformer-CTC and FastConformer, compiled to `.tstt` for the pure-C99 and WebAssembly `spelabs-ai/tstt` engine:
- **Tier 1 Tiny (ID)**: `arbo-tstt-id-tiny.q8.tstt` (13.9 MB, 13M params, Conformer-CTC).
- **Tier 2 Accurate Bilingual (ID + EN)**: `arbo-tstt-id-en-accurate.q4.tstt` (59.6 MiB Q4) and `arbo-tstt-id-en-accurate.q8rs.tstt` (106.3 MiB Q8RS, 114M params, FastConformer).

This project lives separately from `E:\test\test-asr` (Cactus Whistle `.cact`) so both runtimes can be developed and benchmarked independently.

## Benchmark Results (Measured on AMD Ryzen 5 7600, WSL2 Ubuntu-2)

### Indonesian Head-to-Head (100 FLEURS ID Clips = 1,197.84 s / 20 min audio)

Benchmark references in `id_rows.json` were cleaned on 2026-12-26 after finding 2 corrupted rows (`row[6]` and `row[40]`) containing appended `\t` pipe-separated character transcripts and mojibake (`klã¶cker` -> `klöcker`). All locally available `tstt` models were re-measured on the exact same cleaned suite with 4 CPU threads (lowercase, punctuation stripped, digits preserved).

| Runtime and Model | Size (MB) | Compute (4t) | RTF / Speed | ID WER | ID CER | No-Digit WER / CER | Output |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `tstt` `arbo-tstt-id-tiny-v0.2.q8.tstt` (13M, 16 ep, 110k GS2 + 3x FLEURS) | 13.94 MB | 3.58 s | 0.0030 (335.1x RT) | 25.05% | 9.31% | 19.38% / 5.24% | lowercase |
| `tstt` `arbo-tstt-id-tiny-v0.3-v2enc-6ep.q8.tstt` (13M, 6 ep, CV11 + FLEURS) | 13.94 MB | 3.50 s | 0.0029 (342.0x RT) | 31.29% | 9.94% | 27.79% / 7.81% | cased + punct + digits |
| `tstt` `arbo-tstt-id-tiny-v0.3-gs2-20k.q8rs.tstt` (13M, 8 ep, 20k GS2 + CV11) | 14.17 MB | 3.55 s | 0.0030 (337.5x RT) | 27.01% | 8.24% | 22.79% / 6.60% | cased + punct + digits |
| `tstt` `arbo-tstt-id-tiny-v0.3-gs2-40k.q8.tstt` (13M, 6 ep, 40k GS2 + CV11) | 13.94 MB | 3.61 s | 0.0030 (331.6x RT) | 25.58% | 7.76% | 21.44% / 6.25% | cased + punct + digits |
| `tstt` `arbo-tstt-id-tiny-v0.3-gs2-40k.q8rs.tstt` (13M, 6 ep, 40k GS2 + CV11) | 14.17 MB | 3.40 s | 0.0028 (352.6x RT) | 25.58% | 7.76% | 21.44% / 6.25% | cased + punct + digits |
| `tstt` `arbo-tstt-id-en-accurate.q4.tstt` (114M, ID+EN) | 62.54 MB | 7.80 s | 0.0065 (153.6x RT) | 23.31% | 8.36% | 17.52% / 4.43% | lowercase |
| `tstt` `arbo-tstt-id-en-accurate.q8rs.tstt` (114M, ID+EN) | 111.49 MB | 9.32 s | 0.0078 (128.6x RT) | 22.25% | 7.90% | 16.43% / 3.89% | lowercase |
| `tstt` `arbo-tstt-id-accurate-ep3-ctc.q8.tstt` (114M, ID) | 110.83 MB | 7.55 s | 0.0063 (158.6x RT) | 18.66% | 7.77% | 13.35% / 3.97% | lowercase |

Legacy pre-fix 100-clip measurements (not yet re-run on cleaned `id_rows.json` because those weights are not present locally):
- Cactus `whistle-id-v7-soup50.cact` (55.15M, 29.35 MB): 15.586 s, 0.0130 (76.9x RT), Peak RSS 110.6 MiB, legacy WER 30.86% / CER 11.84%.
- `tstt` `arbo-tstt-id-tiny-v0.1.q8.tstt` (13M, 6 ep, 55k GS2, 13.94 MB): 3.492 s (4t), 0.0029 (343.0x RT), Peak RSS 29.9 MiB, legacy WER 61.07% / CER 22.98%.

### Full Hugging Face FLEURS ID Validation (291 Clips = 3,088.92 s, 4t)

Re-measured with the same normalized scorer (lowercase, punctuation stripped, digits preserved; earlier README `21.46%` for `tiny-v0.2` matched the no-digit subset exactly):

| Model | Size (MB) | Compute (4t) | Speed | WER (norm) | CER (norm) | No-Digit WER / CER |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `arbo-tstt-id-tiny-v0.2.q8.tstt` | 13.94 MB | 8.74 s | 353.6x RT | 24.44% | 8.22% | 21.46% / 5.92% |
| `arbo-tstt-id-tiny-v0.3-v2enc-6ep.q8.tstt` | 13.94 MB | 8.97 s | 344.3x RT | 31.10% | 9.22% | 29.99% / 8.43% |
| `arbo-tstt-id-tiny-v0.3-gs2-20k.q8rs.tstt` | 14.17 MB | 8.70 s | 355.2x RT | 26.39% | 7.65% | 25.14% / 7.07% |
| `arbo-tstt-id-tiny-v0.3-gs2-40k.q8rs.tstt` | 14.17 MB | 8.76 s | 352.8x RT | 24.94% | 7.18% | 23.69% / 6.68% |
| `arbo-tstt-id-en-accurate.q4.tstt` | 62.54 MB | 19.98 s | 154.6x RT | 21.04% | 7.06% | 18.27% / 4.90% |
| `arbo-tstt-id-en-accurate.q8rs.tstt` | 111.49 MB | 22.84 s | 135.3x RT | 19.48% | 6.56% | 16.59% / 4.33% |
| `arbo-tstt-id-accurate-ep3-ctc.q8.tstt` | 110.83 MB | 19.47 s | 158.6x RT | 17.61% | 6.39% | 14.62% / 4.16% |

With capitalization and punctuation scored verbatim (`eval_report_tiny_v3.json`), `arbo-tstt-id-tiny-v0.3-gs2-40k.q8rs.tstt` records **29.63% WER** / **8.25% CER** on the 291-clip FLEURS ID val. Previous bilingual report (`models/eval_report_bilingual.json`) on 200-clip LibriSpeech EN clean val: `arbo-tstt-id-en-accurate.q8rs.tstt` = **3.86% WER** / **1.40% CER**.

### English Baseline (100 EN LibriSpeech Clips = 690.67 s)

| Runtime and Model | Size | Load | Compute | RTF / Speed | Peak RSS | EN WER |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Cactus `whistle-id-v6-soup50.cact` (55.15M, ID+EN) | 29.35 MB | 299.2 ms | 9.108 s | 0.0132 (75.8x RT) | 118.1 MiB | 7.39% |
| `tstt` `tiny.q8.tstt` 1 thread (13M, EN) | 13.8 MB | 0.5 ms | 5.864 s | 0.0085 (117.8x RT) | 25.7 MiB | 4.20% |
| `tstt` `tiny.q8.tstt` 4 threads (13M, EN) | 13.8 MB | 0.4 ms | 1.997 s | 0.0029 (345.9x RT) | 28.7 MiB | 4.20% |
| `tstt` `arbo-tstt-id-en-accurate.q8rs.tstt` (114M, ID+EN, 4t) | 106.3 MiB | — | 5.68 s | 0.0082 (121.5x RT) | 126.5 MiB | 4.69% (1.54% CER) |
| `tstt` `arbo-tstt-id-en-accurate.q4.tstt` (114M, ID+EN, 4t) | 59.6 MiB | — | 5.52 s | 0.0080 (125.2x RT) | 139.0 MiB | 5.22% (1.53% CER) |

## Hard Compatibility Constraints (`spelabs-ai/tstt` `tools/convert.py`)

Any Indonesian checkpoint trained here must preserve these exact NeMo parameters so `convert.py` succeeds without changing the C99 engine:

- Preprocessor: 16 kHz, `features: 80`, `n_fft: 512`, `window_size: 0.025`, `window_stride: 0.01`, `normalize: per_feature`, `frame_splicing: 1`.
- Encoder:
  - Tier 1 (Tiny, ~14 MB int8): Conformer-CTC `subsampling: striding`, `subsampling_factor: 4`, `d_model: 176`, `n_heads: 4`, `n_layers: 16`, `conv_kernel_size: 31` (initialized from `nvidia/stt_en_conformer_ctc_small`).
  - Tier 2 (Accurate, ~117 MB int8): FastConformer `subsampling: dw_striding`, `subsampling_factor: 8`, hybrid TDT/CTC (initialized from `nvidia/parakeet-tdt_ctc-110m`).
- Attention and Conv: `self_attention_model: rel_pos`, `att_context_size: [-1, -1]`, `conv_norm_type: batch_norm`, `causal_downsampling: false`.
- Vocabulary: SentencePiece BPE (`vocab_size: 1024`) stored as NUL-separated UTF-8 pieces.

## Directory Layout

- `docs/ROADMAP.md`: Step-by-step build, training, conversion, and evaluation plan.
- `configs/`: NeMo training YAML and tokenizer configs.
- `scripts/`: Manifest converters, evaluation harnesses, and `.tstt` benchmarks.
- `notebooks/`: Colab L4/A100 training notebooks.
- `models/`: Local `.nemo` and `.tstt` artifacts (gitignored).
- `data/`: NeMo JSONL manifests (gitignored).

## Attribution

- Engine: [spelabs-ai/tstt](https://github.com/spelabs-ai/tstt) (MIT License)
- Base pretrained weights: NVIDIA NeMo (`nvidia/stt_en_conformer_ctc_small`, `nvidia/parakeet-tdt_ctc-110m`, CC-BY-4.0)
