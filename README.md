# ARBO TSTT ID

**Live Browser Demo (100% Client-Side WebAssembly, 13.9 MB, 0% Server Cost)**: https://arbo-team.github.io/arbo-tstt-id-demo/
**Pretrained Weights (Hugging Face)**: https://huggingface.co/arbo-team/arbo-tstt-id

Indonesian-first Speech-to-Text model built on NVIDIA NeMo Conformer-CTC and FastConformer, compiled to `.tstt` for the pure-C99 and WebAssembly `spelabs-ai/tstt` engine.

This project lives separately from `E:\test\test-asr` (Cactus Whistle `.cact`) so both runtimes can be developed and benchmarked independently.

## Benchmark Results (Measured on AMD Ryzen 5 7600, WSL2 Ubuntu-2)

### Indonesian Head-to-Head (100 FLEURS ID Clips = 1,197.84 s / 20 min audio)

| Runtime and Model | Size | Load | Compute | RTF / Speed | Peak RSS | ID WER | ID CER |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Cactus `whistle-id-v7-soup50.cact` (55.15M) | 29.35 MB | 316.4 ms | 15.586 s | 0.0130 (76.9x RT) | 110.6 MiB | 30.86% | 11.84% |
| `tstt` `arbo-tstt-id-tiny-v0.1.q8.tstt` (13M, 6 ep, 55k GS2) | 13.94 MB | 0.3 ms | 3.492 s (4t) | 0.0029 (343.0x RT) | 29.9 MiB | 61.07% | 22.98% |
| `tstt` `arbo-tstt-id-tiny-v0.2.q8.tstt` (13M, 16 ep, 110k GS2 + 3x FLEURS, 1t) | 13.94 MB | 0.4 ms | 10.107 s | 0.0084 (118.5x RT) | 25.3 MiB | 33.89% | 12.56% |
| `tstt` `arbo-tstt-id-tiny-v0.2.q8.tstt` (13M, 16 ep, 110k GS2 + 3x FLEURS, 4t) | 13.94 MB | 0.5 ms | 3.712 s | 0.0031 (322.7x RT) | 28.1 MiB | 33.89% | 12.56% |

On the full 291-clip Hugging Face FLEURS Indonesian validation set (`3,088.92 s` audio, `models/eval_report.json`), `arbo-tstt-id-tiny-v0.2.q8.tstt` achieves **21.46% WER** and **6.17% CER** (fp32 best checkpoint at Epoch 14: `21.08%` WER; int8 quantization delta only `+0.38%`).

### English Baseline (100 EN LibriSpeech Clips = 690.67 s)

| Runtime and Model | Size | Load | Compute | RTF / Speed | Peak RSS | EN WER |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Cactus `whistle-id-v6-soup50.cact` (55.15M, ID+EN) | 29.35 MB | 299.2 ms | 9.108 s | 0.0132 (75.8x RT) | 118.1 MiB | 7.39% |
| `tstt` `tiny.q8.tstt` 1 thread (13M, EN) | 13.8 MB | 0.5 ms | 5.864 s | 0.0085 (117.8x RT) | 25.7 MiB | 4.20% |
| `tstt` `tiny.q8.tstt` 4 threads (13M, EN) | 13.8 MB | 0.4 ms | 1.997 s | 0.0029 (345.9x RT) | 28.7 MiB | 4.20% |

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
