# ARBO TSTT ID

**Live Browser Demo (100% Client-Side WebAssembly, 0% Server Cost)**: https://arbo-team.github.io/arbo-tstt-id-demo/
**Pretrained Weights (Hugging Face)**: https://huggingface.co/arbo-team/arbo-tstt-id

Indonesian-first and bilingual (ID + EN) Speech-to-Text models built on NVIDIA NeMo Conformer-CTC and FastConformer, compiled to `.tstt` for the pure-C99 and WebAssembly `spelabs-ai/tstt` engine:
- **Tier 1 Tiny (ID, recommended)**: `arbo-tstt-id-tiny-v0.3.1.q8rs.tstt` (14.17 MB) / `arbo-tstt-id-tiny-v0.3.1.q8.tstt` (13.94 MB, cased + punct + digits, 50/50 soup with YODAS3 6k). Previous: `arbo-tstt-id-tiny-v0.3.q8.tstt` (13.94 MB) and `arbo-tstt-id-tiny.q8.tstt` (v0.2, 13.94 MB, lowercase, 13M params, Conformer-CTC).
- **Tier 2 Accurate Bilingual v6 (ID + EN, recommended)**: `arbo-tstt-id-en-accurate-v6.q4.tstt` (62.83 MB Q4) and `arbo-tstt-id-en-accurate-v6.q8rs.tstt` (111.78 MB Q8RS, 114M params, FastConformer CTC with digit-preserving `0-9` 1,024-token BPE, 1M GS2 + 2-round local polish + 50/50 soup).
- **Tier 2 Accurate Bilingual v5 (ID + EN)**: `arbo-tstt-id-en-accurate-v5.q4.tstt` (62.54 MB Q4) and `arbo-tstt-id-en-accurate-v5.q8rs.tstt` (111.49 MB Q8RS, 114M params, FastConformer CTC, 718.85 h training).
- **Tier 2 Accurate Bilingual v4 (ID + EN)**: `arbo-tstt-id-en-accurate-v4.q4.tstt` (62.54 MB Q4) and `arbo-tstt-id-en-accurate-v4.q8rs.tstt` (111.49 MB Q8RS, 114M params, FastConformer CTC, 443.31 h training).
- **Tier 2 Accurate Bilingual v3 (ID + EN)**: `arbo-tstt-id-en-accurate-v3.q4.tstt` (62.54 MB Q4) and `arbo-tstt-id-en-accurate-v3.q8rs.tstt` (111.49 MB Q8RS, 114M params, FastConformer CTC).

This project lives separately from `E:\test\test-asr` (Cactus Whistle `.cact`) so both runtimes can be developed and benchmarked independently.

## Benchmark Results (Measured on AMD Ryzen 5 7600, WSL2 Ubuntu-2)

### Indonesian Head-to-Head (100 FLEURS ID Clips = 1,197.84 s / 20 min audio, 4t)

Benchmark references in `id_rows.json` were cleaned on 2026-12-26 after finding 2 corrupted rows (`row[6]` and `row[40]`) containing appended `\t` pipe-separated character transcripts and mojibake (`klã¶cker` -> `klöcker`). All locally available `tstt` models were measured on the exact same cleaned suite with 4 CPU threads.

| Runtime and Model | Size (MB) | Compute (4t) | RTF / Speed | WER / CER (digits) | WER / CER (numwords) | Output |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `tstt` `arbo-tstt-id-en-accurate-v6.q8rs.tstt` (114M, ID+EN, digits 0-9, 1M GS2 + polish) | 111.78 MB | **3.33 s** | **0.0028 (359.5x RT)** | **13.53% / 4.26%** | **12.18% / 3.96%** | lowercase + digits |
| `tstt` `arbo-tstt-id-en-accurate-v6.q4.tstt` (114M, ID+EN, digits 0-9, 1M GS2 + polish) | 62.83 MB | 3.45 s | 0.0029 (347.6x RT) | 14.06% / 4.40% | 12.64% / 4.01% | lowercase + digits |
| `tstt` `arbo-tstt-id-en-accurate-v5.q8rs.tstt` (114M, ID+EN, 718.85h) | 111.49 MB | 3.78 s | 0.0032 (317.3x RT) | 17.23% / 6.86% | 13.57% / 3.82% | lowercase |
| `tstt` `arbo-tstt-id-en-accurate-v5.q4.tstt` (114M, ID+EN, 718.85h) | 62.54 MB | 3.56 s | 0.0030 (336.5x RT) | 18.66% / 7.34% | 14.76% / 4.19% | lowercase |
| `tstt` `arbo-tstt-id-en-accurate-v4.q8rs.tstt` (114M, ID+EN, v0.4.0) | 111.49 MB | **3.44 s** | **0.0029 (348.7x RT)** | **18.08% / 6.99%** | **14.60% / 4.03%** | lowercase |
| `tstt` `arbo-tstt-id-en-accurate-v4.q4.tstt` (114M, ID+EN, v0.4.0) | 62.54 MB | 3.58 s | 0.0030 (334.6x RT) | 19.82% / 7.52% | 16.10% / 4.45% | lowercase |
| `tstt` `arbo-tstt-id-en-accurate-v3.q8rs.tstt` (114M, ID+EN) | 111.49 MB | 9.55 s | 0.0080 (125.4x RT) | 19.87% / 7.27% | 15.94% / 4.19% | lowercase |
| `tstt` `arbo-tstt-id-en-accurate-v3.q4.tstt` (114M, ID+EN) | 62.54 MB | 8.45 s | 0.0071 (141.7x RT) | 20.82% / 7.69% | 16.77% / 4.58% | lowercase |
| `tstt` `arbo-tstt-id-en-accurate-v2.q8rs.tstt` (114M, ID+EN) | 111.49 MB | 9.59 s | 0.0080 (125.0x RT) | 20.23% / 7.79% | 16.36% / 4.54% | lowercase |
| `tstt` `arbo-tstt-id-en-accurate-v2.q4.tstt` (114M, ID+EN) | 62.54 MB | 8.60 s | 0.0072 (139.3x RT) | 21.24% / 8.26% | 16.98% / 4.94% | lowercase |
| `tstt` `arbo-tstt-id-en-accurate.q8rs.tstt` (v1, 114M, ID+EN) | 111.49 MB | 9.32 s | 0.0078 (128.6x RT) | 22.25% / 7.90% | 18.42% / 4.80% | lowercase |
| `tstt` `arbo-tstt-id-en-accurate.q4.tstt` (v1, 114M, ID+EN) | 62.54 MB | 7.80 s | 0.0065 (153.6x RT) | 23.31% / 8.36% | 19.45% / 5.35% | lowercase |
| `tstt` `arbo-tstt-id-tiny-v0.3.1.q8rs.tstt` (13M, 50/50 soup + YODAS3 6k) | 14.17 MB | — | 541.6x RT (291c) | **24.68% / 7.56%** | **20.99% / 6.24%** (no-dig) | cased + punct + digits |
| `tstt` `arbo-tstt-id-tiny-v0.3-gs2-40k.q8rs.tstt` (13M, 40k GS2 + CV11) | 14.17 MB | **3.40 s** | **0.0028 (352.6x RT)** | 25.58% / 7.76% | 21.44% / 6.25% (no-dig) | cased + punct + digits |
| `tstt` `arbo-tstt-id-tiny-v0.3-gs2-40k.q8.tstt` (13M, 40k GS2 + CV11) | 13.94 MB | 3.61 s | 0.0030 (331.6x RT) | 25.58% / 7.76% | 21.44% / 6.25% (no-dig) | cased + punct + digits |
| `tstt` `arbo-tstt-id-tiny-v0.2.q8.tstt` (13M, 110k GS2 + 3x FLEURS) | 13.94 MB | 3.58 s | 0.0030 (335.1x RT) | 25.05% / 9.31% | 19.38% / 5.24% (no-dig) | lowercase |

Legacy pre-fix 100-clip measurements (not yet re-run on cleaned `id_rows.json` because those weights are not present locally):
- Cactus `whistle-id-v7-soup50.cact` (55.15M, 29.35 MB): 15.586 s, 0.0130 (76.9x RT), Peak RSS 110.6 MiB, legacy WER 30.86% / CER 11.84%.
- `tstt` `arbo-tstt-id-tiny-v0.1.q8.tstt` (13M, 6 ep, 55k GS2, 13.94 MB): 3.492 s (4t), 0.0029 (343.0x RT), Peak RSS 29.9 MiB, legacy WER 61.07% / CER 22.98%.

### Full Hugging Face FLEURS ID Validation (291 Clips = 3,088.92 s, 4t)

| Model | Size (MB) | Compute (4t) | Speed | WER / CER (digits) | WER / CER (numwords) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `arbo-tstt-id-en-accurate-v6.q8rs.tstt` (digits 0-9, 1M GS2 + polish) | 111.78 MB | **8.43 s** | **366.6x RT** | **12.71% / 3.61%** | **11.75% / 3.47%** |
| `arbo-tstt-id-en-accurate-v6.q4.tstt` (digits 0-9, 1M GS2 + polish) | 62.83 MB | 8.83 s | 349.9x RT | 13.13% / 3.82% | 12.25% / 3.74% |
| `arbo-tstt-id-en-accurate-v5.q8rs.tstt` (718.85h) | 111.49 MB | 8.50 s | 363.4x RT | 15.04% / 5.28% | 12.73% / 3.48% |
| `arbo-tstt-id-en-accurate-v5.q4.tstt` (718.85h) | 62.54 MB | 9.02 s | 342.5x RT | 16.37% / 5.72% | 14.11% / 3.93% |
| `arbo-tstt-id-en-accurate-v4.q8rs.tstt` (v0.4.0) | 111.49 MB | **9.31 s** | **331.9x RT** | **16.39% / 5.72%** | **14.07% / 3.92%** |
| `arbo-tstt-id-en-accurate-v4.q4.tstt` (v0.4.0) | 62.54 MB | **8.61 s** | **358.9x RT** | 17.83% / 6.18% | 15.42% / 4.29% |
| `arbo-tstt-id-en-accurate-v3.q8rs.tstt` | 111.49 MB | 22.53 s | 137.1x RT | 17.16% / 5.98% | 14.59% / 4.05% |
| `arbo-tstt-id-en-accurate-v3.q4.tstt` | 62.54 MB | 20.82 s | 148.4x RT | 18.64% / 6.30% | 16.08% / 4.36% |
| `arbo-tstt-id-en-accurate-v2.q8rs.tstt` | 111.49 MB | 25.74 s | 120.0x RT | 17.58% / 6.39% | 15.02% / 4.39% |
| `arbo-tstt-id-en-accurate-v2.q4.tstt` | 62.54 MB | 22.66 s | 136.3x RT | 18.80% / 6.74% | 16.18% / 4.71% |
| `arbo-tstt-id-en-accurate.q8rs.tstt` (v1) | 111.49 MB | 22.84 s | 135.3x RT | 19.48% / 6.56% | 16.90% / 4.63% |
| `arbo-tstt-id-en-accurate.q4.tstt` (v1) | 62.54 MB | 19.98 s | 154.6x RT | 21.04% / 7.06% | 18.58% / 5.19% |
| `arbo-tstt-id-tiny-v0.3.1.q8rs.tstt` (50/50 soup + YODAS3 6k) | 14.17 MB | **5.70 s** | **541.6x RT** | **23.87% / 6.86%** | **22.67% / 6.35%** (no-dig) |
| `arbo-tstt-id-tiny-v0.3-gs2-40k.q8rs.tstt` | 14.17 MB | 8.76 s | 352.8x RT | 24.94% / 7.18% | 23.69% / 6.68% (no-dig) |
| `arbo-tstt-id-tiny-v0.2.q8.tstt` | 13.94 MB | 8.74 s | 353.6x RT | 24.44% / 8.22% | 21.46% / 5.92% (no-dig) |

On the digit-free subset, `v4.q8rs` scores **12.20% / 3.00%** on 86/100 FLEURS 100c clips and **13.58% / 3.54%** on 266/291 FLEURS 291c clips; `v4.q4` scores **14.12% / 3.53%** (86/100) and **15.07% / 3.91%** (266/291). (Head-to-head on `tstt v0.4.0 avx512+vnni` 4t, `v3.q8rs` scores **14.25% / 3.38%** on 86/100 and **14.46% / 3.75%** on 266/291; earlier v1-v3 tables above used `tstt v0.2.0 avx2`.)

> **Note on the `digits` vs `numwords` gap (v1/v2/v3/v4):** The bilingual 1,024-token SentencePiece tokenizer used by `arbo-tstt-id-en-accurate` v1/v2/v3/v4 does not include Arabic digit tokens `0-9` (they encode as `<unk>`). As a result, the model outputs spoken Indonesian number words (e.g., `dua ribu sepuluh`, `seribu empat ratus`), while raw FLEURS references write digits (`2010`, `1.400`). In the `digits` column, even correct spoken numbers are counted as full word/character errors, inflating WER by roughly **+3.5 to +3.9 pp on 100c** (14/100 digit clips, several duplicated) and **+2.3 to +2.6 pp on 291c** (25/291 digit clips). For real-world digit formatting without retraining, apply Indonesian ITN (number-words to digits) in the app/WASM layer. Use `numwords` or the digit-free subset for true acoustic accuracy. (Raw FLEURS references also contain minor unit mojibake such as `kmâ²` / `kmA2`.)

With capitalization and punctuation scored verbatim (`eval_report_tiny_v0.3.1.json`), `arbo-tstt-id-tiny-v0.3.1.q8rs.tstt` achieves **28.62% WER / 7.96% CER** greedy (**27.90% / 7.76%** with beam 8 + hotwords PR #20, and YODAS3 Clean 47c **56.89% / 27.42%**, brand **9/28**, `fp=0`), down from **29.63% / 8.25%** on `tiny-v0.3`.

### Bilingual & Conversational Progression (v1 -> v2 -> v3, 4t)

| Suite | v1 q8rs | v2 q8rs | v3 q8rs | v1 q4 | v2 q4 | v3 q4 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| FLEURS ID 100c (numwords) | 18.42% / 4.80% | 16.36% / 4.54% | **15.94% / 4.19%** | 19.45% / 5.35% | 16.98% / 4.94% | **16.77% / 4.58%** |
| FLEURS ID 291c (numwords) | 16.90% / 4.63% | 15.02% / 4.39% | **14.59% / 4.05%** | 18.58% / 5.19% | 16.18% / 4.71% | **16.08% / 4.36%** |
| YODAS3 Brand/UMKM (55c, excluded) | 54.22% (11/55) | 53.01% (12/55) | **51.05% (13/55)** | 56.48% (9/55) | 55.27% (11/55) | **53.92% (11/55)** |
| LibriSpeech EN (200c) | 3.83% / 1.40% | 3.77% / 1.55% | **3.74% / 1.37%** | 4.14% / 1.58% | 3.97% / 1.78% | **3.97% / 1.52%** |

#### Head-to-Head v5 vs v6 & Arena Beam+Hotwords (`tstt` commit `739780b` / PR #20, 4t)

`arbo-tstt-id-en-accurate-v6` introduces a fresh lowercase 1,024-token SentencePiece BPE tokenizer with `split_digits=True` and `required_chars="0123456789"` (digits `0-9` mapped to IDs `1014-1023`, `0.0%` unk). Trained from `nvidia/parakeet-tdt_ctc-110m` with encoder grafted from `v5_ep01.nemo`: 1 epoch on **1,079,301 clips** (1M `speechcolab/gigaspeech2` ID + 22,906 CV11 + 5x FLEURS ID + 25k Libri EN + 20k archived `espnet/yodas3` `CC-BY-4.0`, Colab A100-40GB; CTC head retained after TDT duration head collapsed to `d=4`), followed by two fast local pure-CTC polish rounds on RTX 5060 Ti (Round 1: 87,188 clips with 16,262 digit rows; Round 2: 71,435 clips including 10,195 fresh LibriSpeech `train.100` clips and 30,632 unseen GS2/CV11 clips) and a 50/50 weight soup of `r2_ep00 + r2_ep01`.

| Suite | v5 q8rs | v6 q8rs | v6 q8rs (b8+kw14) | v6 q4 |
| :--- | :--- | :--- | :--- | :--- |
| FLEURS ID 100c (digits) | 17.23% | **13.53%** | **13.42%** | 14.06% |
| FLEURS ID 100c (numwords) | 13.57% | **12.18%** | **12.13%** | 12.64% |
| FLEURS ID 100c (no-dig, 86c) | 11.49% | **9.76%** | **9.63%** | 10.33% |
| FLEURS ID 291c (digits / CER) | 15.04% / 5.28% | **12.71% / 3.61%** | **12.71% / 3.58%** | 13.13% / 3.82% |
| FLEURS ID 291c (numwords) | 12.73% | **11.75%** | **11.73%** | 12.25% |
| FLEURS ID 291c (no-dig, 266c) | 12.38% | **10.86%** | **10.88%** | 11.36% |
| YODAS3 Clean (47c) | 40.72% | **35.69%** | **34.91% / 17.87%** | 38.21% |
| Brand Recall (28 valid, strict) | 14/28 (50.0%) | **17/28 (60.7%, fp=0)** | **20/28 (71.4%, fp=0)** | **18/28 (64.3%)** |
| LibriSpeech EN (200c) | **3.71%** | 5.39% | 5.30% / 1.67% | 6.10% |

Trade-off note: `v6` improves every Indonesian metric substantially (including breaking 10% on `ID100` digit-free and beating `v5 q8rs` even with `v6 q4`!), while `EN200` is `5.39%` (vs `3.71%` on `v5`) due to the fresh tokenizer and smaller English subset (`10,195` unique `train.100` clips in Round 2). Full report: `models/bi_champ_v6/eval_report_bilingual_v6.json`.

#### Head-to-Head v4 vs v5 & Arena Beam+Hotwords (`tstt` commit `739780b` / PR #20, 4t)

Trained as a pure-CTC continuation from `v4` (`--freeze-bn`, 2 epochs, `lr 3.5e-5 -> 1.5e-6`, `bs=48x4 bf16-mixed`, Colab L4 `2.73 CU/hr`, total cost `9.86 CU`) on **574,743 clips / 718.85 h**: 500,000 `speechcolab/gigaspeech2` ID + 22,906 `evanarlian/common_voice_11_0_id_filtered` + 3x FLEURS ID (6,837) + 20,000 fresh `espnet/yodas3` shards `0001`+`0002` Whisper-v3-Turbo-relabeled (2 Malay videos / 1,445 clips dropped) + 25,000 LibriSpeech EN `train.100`. Selected final Epoch 1 (`val_wer=0.0989`, `val_loss=11.9493`). Brand recall uses strict whole-word boundary matching on the 28 valid clips.

| Suite | v4 q8rs | v5 q8rs | v5 q8rs (b8+kw14) | v4 q4 | v5 q4 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| FLEURS ID 100c (no-dig, 86c) | 12.20% / 3.00% | **11.49% / 2.86%** | **11.42% / 2.80%** | 14.12% / 3.53% | **12.64% / 3.21%** |
| FLEURS ID 100c (numwords) | 14.60% / 4.03% | **13.57% / 3.82%** | **13.47% / 3.78%** | 16.10% / 4.45% | **14.76% / 4.19%** |
| FLEURS ID 291c (no-dig, 266c) | 13.58% / 3.54% | **12.38% / 3.11%** | **12.13% / 3.05%** | 15.07% / 3.91% | **13.64% / 3.50%** |
| FLEURS ID 291c (numwords) | 14.07% / 3.92% | **12.73% / 3.48%** | **12.47% / 3.38%** | 15.42% / 4.29% | **14.11% / 3.93%** |
| YODAS3 Clean (47c) | **39.78% / 19.33%** | 40.72% / 19.41% | 40.09% / **19.25%** | 43.24% / 21.68% | **41.35% / 20.30%** |
| Brand Recall (28 valid, strict) | 14/28 (50.0%) | 14/28 (50.0%) | **18/28 (64.3%, fp=0)** | 11/28 (39.3%) | **14/28 (50.0%)** |
| LibriSpeech EN (200c) | **3.63% / 1.27%** | 3.71% / 1.30% | **3.54% / 1.26%** | **3.97% / 1.41%** | 4.28% / 1.52% |

Full report including weighted soups (`v5_soup_50_50`, `v5_soup_30_70`, `v5_soup_70_30`, `v5ep1_80_v4_20`): `models/bi_champ_v5/eval_report_bilingual_v5.json`. (On `v5ep1_80_v4_20` q8rs greedy: ID291 nw 13.07%, YOD47 39.62%, brand 16/28, EN200 3.57%.)

#### Head-to-Head v3 vs v4 & CTC Prefix Beam Search (`tstt v0.4.0 avx512+vnni`, 4t)

All rows below were measured on the exact same `tstt v0.4.0 avx512+vnni` binary (4 threads, commit `fc98f78` / PR #18).

| Suite | v3 q8rs | v4 q8rs | v3 q4 | v4 q4 |
| :--- | :--- | :--- | :--- | :--- |
| FLEURS ID 100c (no-dig, 86c) | 14.25% / 3.38% | **12.20% / 3.00%** | 15.28% / 3.87% | **14.12% / 3.53%** |
| FLEURS ID 100c (numwords) | 15.84% / 4.16% | **14.60% / 4.03%** | 16.87% / 4.68% | **16.10% / 4.45%** |
| FLEURS ID 291c (no-dig, 266c) | 14.46% / 3.75% | **13.58% / 3.54%** | 15.82% / 4.10% | **15.07% / 3.91%** |
| FLEURS ID 291c (numwords) | 14.79% / 4.05% | **14.07% / 3.92%** | 16.00% / 4.33% | **15.42% / 4.29%** |
| YODAS3 Clean (47c) | 44.81% / 21.47% | **39.78% / 19.33%** | 45.91% / 22.25% | **43.24% / 21.68%** |
| Brand Recall (28 valid) | 12/28 (42.9%) | **15/28 (53.6%)** | 10/28 (35.7%) | **13/28 (46.4%)** |
| LibriSpeech EN (200c) | 3.71% / 1.33% | **3.63% / 1.27%** | **3.91%** / 1.51% | 3.97% / **1.41%** |

Opt-in CTC prefix beam search (`--beam N`, `tstt` PR #18) on `v4`:

| Model | Beam | ID 291c (numwords) | YODAS3 Clean (47c) | Brand (28) | EN 200c |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `v4.q8rs` | 1 (greedy) | 14.07% / 3.92% (9.46 s) | **39.78%** / 19.33% (1.14 s) | 15/28 | 3.63% / 1.27% (3.43 s) |
| `v4.q8rs` | 4 | 13.71% / 3.75% (9.08 s) | 40.57% / **19.28%** (1.16 s) | 15/28 | 3.57% / 1.24% (3.58 s) |
| `v4.q8rs` | 8 | **13.65% / 3.73%** (9.07 s) | 40.41% / 19.31% (1.17 s) | 15/28 | **3.54% / 1.23%** (3.55 s) |
| `v4.q4` | 1 (greedy) | 15.42% / 4.29% (8.67 s) | 43.24% / 21.68% (1.12 s) | 13/28 | 3.97% / 1.41% (3.61 s) |
| `v4.q4` | 4 | 15.20% / 4.17% (8.99 s) | 42.45% / 21.29% (1.16 s) | **14/28** | **3.88%** / 1.41% (3.49 s) |
| `v4.q4` | 8 | **15.14% / 4.15%** (8.91 s) | **42.30% / 21.26%** (1.15 s) | **14/28** | **3.88% / 1.40%** (3.53 s) |

Full report including weighted soup sweep (`w80_20`, `w65_35`, `w50_50`) and training metadata: `models/bi_champ_v4/eval_report_bilingual_v4.json`.

#### Audited Clean YODAS3 Conversational Subset (47/55 Clips, 2026-12-27)

On 2026-12-27, auditing `yodas3_brand_eval_whisper.jsonl` (55c) revealed 8 objectively corrupted reference rows (6 clips with `cps < 3.0` such as Whisper hallucinations `"terima kasih"` / `"hai"` on foreign audio, 1 subtitle credit `"Sub indo by broth3rmax"`, and 1 gibberish row `"maknet area pokemon give back kingdom yes makna"`). On the clean 47-clip subset (`models/yodas3_clean_eval.json`, `tstt v0.4.0 avx512+vnni`, 4t; brand recall scored only on the 28 clips where `brand_kw` or alias `lpg`/`elpiji` appears in the reference):

| Model | Size | Clean YODAS3 (47c) WER / CER | Brand Recall (28 valid) | Speed (4t) |
| :--- | :--- | :--- | :--- | :--- |
| `arbo-tstt-id-en-accurate-v4.q8rs.tstt` | 111.49 MB | **39.78% / 19.33%** | **15/28 (53.6%)** | 330.1x RT |
| `arbo-tstt-id-en-accurate-v4.q4.tstt` | 62.54 MB | 43.24% / 21.68% | 13/28 (46.4%) | 331.6x RT |
| `arbo-tstt-id-en-accurate-v3.q8rs.tstt` | 111.49 MB | 44.81% / 21.47% | 12/28 (42.9%) | 158.8x RT |
| `arbo-tstt-id-en-accurate-v3.q4.tstt` | 62.54 MB | 45.91% / 22.25% | 10/28 (35.7%) | 257.7x RT |
| `arbo-tstt-id-en-accurate-v2.q8rs.tstt` | 111.49 MB | 45.28% / 21.70% | 11/28 (39.3%) | 109.4x RT |
| `arbo-tstt-id-en-accurate.q8rs.tstt` (v1) | 111.49 MB | 46.70% / 22.30% | 9/28 (32.1%) | 110.4x RT |
| `arbo-tstt-id-tiny-v0.3-gs2-40k.q8rs.tstt` | 14.17 MB | 57.55% / 30.02% | 7/28 (25.0%) | 506.8x RT |

Original raw 55-clip scores are retained in the table above for full transparency.

### English Baseline (100 EN LibriSpeech Clips = 690.67 s)

| Runtime and Model | Size | Load | Compute | RTF / Speed | Peak RSS | EN WER |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Cactus `whistle-id-v6-soup50.cact` (55.15M, ID+EN) | 29.35 MB | 299.2 ms | 9.108 s | 0.0132 (75.8x RT) | 118.1 MiB | 7.39% |
| `tstt` `tiny.q8.tstt` 1 thread (13M, EN) | 13.8 MB | 0.5 ms | 5.864 s | 0.0085 (117.8x RT) | 25.7 MiB | 4.20% |
| `tstt` `tiny.q8.tstt` 4 threads (13M, EN) | 13.8 MB | 0.4 ms | 1.997 s | 0.0029 (345.9x RT) | 28.7 MiB | 4.20% |
| `tstt` `arbo-tstt-id-en-accurate.q8rs.tstt` (v1, 114M, 4t) | 106.3 MiB | — | 5.68 s | 0.0082 (121.5x RT) | 126.5 MiB | 4.69% (1.54% CER) |
| `tstt` `arbo-tstt-id-en-accurate.q4.tstt` (v1, 114M, 4t) | 59.6 MiB | — | 5.52 s | 0.0080 (125.2x RT) | 139.0 MiB | 5.22% (1.53% CER) |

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
- `models/`: Local `.nemo` and `.tstt` artifacts (gitignored) and evaluation JSON reports.
- `data/`: NeMo JSONL manifests (gitignored).

## Attribution & License

- Engine: [spelabs-ai/tstt](https://github.com/spelabs-ai/tstt) (MIT License)
- Base pretrained weights: NVIDIA NeMo (`nvidia/stt_en_conformer_ctc_small`, `nvidia/parakeet-tdt_ctc-110m`, CC-BY-4.0)
- Training datasets: [speechcolab/gigaspeech2](https://huggingface.co/datasets/speechcolab/gigaspeech2), [google/fleurs](https://huggingface.co/datasets/google/fleurs), [evanarlian/common_voice_11_0_id_filtered](https://huggingface.co/datasets/evanarlian/common_voice_11_0_id_filtered), [boringtaskai/common_voice_13_0_id](https://huggingface.co/datasets/boringtaskai/common_voice_13_0_id), [openslr/librispeech_asr](https://huggingface.co/datasets/openslr/librispeech_asr), [espnet/yodas3](https://huggingface.co/datasets/espnet/yodas3) (CC-BY-4.0)
- Indonesian pseudo-labeling: `openai/whisper-large-v3-turbo` (MIT License)
- Modified weights & `.tstt` packaging: ARBO-TEAM (CC-BY-4.0)
