# Roadmap: Indonesian ASR on `spelabs-ai/tstt`

Goal: Train an Indonesian-first Conformer-CTC model (`arbo-tstt-id-tiny`, ~14 MB int8) that converts cleanly to `.tstt` and runs at 100x to 345x real-time on CPU and WebAssembly with ~26 to 29 MiB RAM.

## Phase 0: Local Engine and Converter Setup (WSL2)

1. Clone `https://github.com/spelabs-ai/tstt` into a local tool directory or WSL2 (`/root/tstt-src`).
2. Verify `make` and `make test` pass in WSL2 Ubuntu-2 (native Windows build is not yet supported by `tstt`).
3. Keep `tools/convert.py` and `tools/add_rowsums.py` ready to convert trained `.nemo` checkpoints into `.tstt`.

## Phase 1: Dataset Manifest Preparation

Reuse the curated Indonesian and English datasets from `E:\test\test-asr` and Hugging Face:
- Training mix (~100k to 150k clips, similar to Whistle-ID v6):
  - Indonesian conversational: `speechcolab/gigaspeech2` (Indonesian shards)
  - Indonesian clean read: Common Voice ID, FLEURS ID, OpenSLR / TITML / Indo ASR
  - English retention (~10 to 15%): LibriSpeech clean/other
- Convert manifests to NeMo JSONL format:
  `{"audio_filepath": "/abs/path/to/clip.wav", "duration": 4.21, "text": "contoh teks bahasa indonesia"}`
- Text normalization rules:
  - Lowercase ASCII/Indonesian letters, digits spelled out to Indonesian words, punctuation stripped to match CTC target space.
  - Drop clips shorter than 0.3 s or longer than 20.0 s (Conformer attention scales quadratically with length).
- Hold out exact validation and test splits (Common Voice 27 ID, FLEURS ID, GigaSpeech 2 dev/test, LibriSpeech EN val) with strict speaker/audio leakage checks.

## Phase 2: Indonesian + English Tokenizer (SentencePiece BPE)

1. Extract normalized transcripts from the training manifests into a plain text corpus.
2. Train a SentencePiece BPE tokenizer with `vocab_size = 1024` (same size as `stt_en_conformer_ctc_small`) covering Indonesian subwords and English code-switching terms.
3. Verify zero `<unk>` rate on Indonesian and English validation text.

## Phase 3: Transfer-Learning Training on Colab L4 or A100

1. Start from `nvidia/stt_en_conformer_ctc_small` (`L=16, d=176, H=4, ff=704, K=31, striding x4`).
2. Call NeMo `model.change_vocabulary(new_tokenizer_dir=..., new_tokenizer_type="bpe")` to replace only the CTC output projection with the 1024-token Indonesian+English vocabulary while keeping the pretrained Conformer encoder weights.
3. Do not change preprocessor settings (`80` mels, `n_fft=512`, `window_size=0.025`, `window_stride=0.01`, `per_feature`) or encoder settings (`rel_pos`, `att_context_size=[-1, -1]`, `batch_norm`, `causal_downsampling=False`).
4. Training schedule (Colab L4 or A100, bf16):
   - Stage 1 (warmup): Freeze encoder for 1 epoch or use lower encoder LR (1e-4) while adapting CTC head (1e-3).
   - Stage 2 (full fine-tune): Unfreeze all layers, SpecAugment enabled, speed perturbation `0.9x..1.1x`, cosine decay, save top-3 `.nemo` checkpoints by Indonesian validation WER.
5. Export the best checkpoint as `arbo-tstt-id-tiny.nemo`.

## Phase 4: Conversion to `.tstt` and Parity Check

1. Extract `arbo-tstt-id-tiny.nemo` (tar archive containing `model_config.yaml`, `model_weights.ckpt`, tokenizer/vocab).
2. Convert to int8 `.tstt`:
   - `python tools/convert.py extracted_nemo models/arbo-tstt-id-tiny.q8.tstt --quant q8 --fold-ln`
   - Optional for x86 AVX-VNNI fast load: `python tools/add_rowsums.py models/arbo-tstt-id-tiny.q8.tstt models/arbo-tstt-id-tiny.q8rs.tstt`
3. Run parity test: compare NeMo fp32 transcripts vs `tstt` q8 transcripts on 20 Indonesian validation clips to confirm int8 quantization loss is under 0.5% WER.

## Phase 5: Benchmark and Deployment

1. Run full before/after benchmark against `whistle-id-v6-soup50.cact` on:
   - Indonesian: Common Voice 27, FLEURS ID, GigaSpeech 2 dev/test
   - English: LibriSpeech validation
   - Metrics: WER, CER, RTF (1 thread and 4 threads), load time (ms), Peak RSS (MiB)
2. Decision gate:
   - If `arbo-tstt-id-tiny.q8.tstt` reaches competitive Indonesian WER (~20 to 25% on CV27/FLEURS) at 14 MB and >100x RT, package for CLI and `tstt` WebAssembly browser demo.
   - If 13M capacity hits an accuracy ceiling on noisy Indonesian conversational speech, repeat Phase 3 using Tier 2 base `nvidia/parakeet-tdt_ctc-110m` (`dw_striding x8`, hybrid TDT/CTC, ~117 MB int8).
