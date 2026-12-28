# Konsep Tier 0 Nano ASR & Pola Engine Ringan (`arbo_wasm` -> `arbo-tstt-id`)

Dokumen ini mencatat konsep arsitektur dan pelajaran teknis dari pembangunan engine Rust WebAssembly `arbo_wasm` (pada proyek `arboTTS` / Paradee-ID) yang relevan untuk **Tier 0 Nano** di `arbo-tstt-id`.

## 1. Konteks Saat Ini: `arbo-tstt-id` Sudah Tanpa ONNX

Berbeda dengan jalur browser lama `arboTTS` yang bergantung pada `onnxruntime-web` (~21.6 MB), `arbo-tstt-id` **sudah** menjalankan format biner ringan bebas ONNX melalui engine C99 dan WebAssembly [spelabs-ai/tstt](https://github.com/spelabs-ai/tstt) (`.tstt`).

Referensi terukur yang ada di repo saat ini (`README.md`, 4 CPU threads):

| Tier / Model | Param | Ukuran | Kecepatan (4t) | FLEURS ID 291c (digits) |
| --- | ---: | ---: | ---: | ---: |
| Tier 2 `arbo-tstt-id-en-accurate-v6.q8rs.tstt` | 114M | 111.78 MB | 366.6x RT | 12.71% WER / 3.61% CER |
| Tier 2 `arbo-tstt-id-en-accurate-v6.q4.tstt` | 114M | 62.83 MB | 349.9x RT | 13.13% WER / 3.82% CER |
| Tier 1 `arbo-tstt-id-tiny-v0.3.1.q8rs.tstt` | 13M | 14.17 MB | 541.6x RT | 23.87% WER / 6.86% CER |
| Tier 1 `arbo-tstt-id-tiny-v0.3.1.q8.tstt` | 13M | 13.94 MB | ~330–350x RT | 23.87% WER / 6.86% CER |

Artinya, konsep dari `arbo_wasm` **bukan** untuk mengganti `.tstt` di Tier 1 atau Tier 2. Nilai tambahnya ada pada dua hal:
1. Membuka peluang **Tier 0 Nano ASR** ukuran **2 MB sampai 5 MB** untuk skenario unduhan super ringan (mobile, ekstensi browser, perintah suara offline).
2. Mengadopsi pola **runtime Rust WASM zero-dependency** jika nanti ingin menyatukan pipeline TTS (`arboTTS`) dan ASR (`arbo-tstt-id`) dalam satu paket Rust/WASM yang seragam.

## 2. Pelajaran Terukur dari `arbo_wasm` (Paradee-ID)

Implementasi `arbo_wasm` pada `paradee-sam-24k/arbo_wasm/` membuktikan pendekatan format biner khusus + Rust WASM murni sangat praktis untuk model audio kecil dengan grafik statis:

- **Ukuran runtime WASM sangat kecil** (zero heavy crate, raw `extern "C"` ABI, tanpa `wasm-bindgen`/`serde`/`ort`):
  - `arbo_wasm_simd128.wasm`: `127.2 kB` raw | `59.5 kB` gz9 | **`52.1 kB` br11**
  - `arbo_wasm_relaxed.wasm`: `127.2 kB` raw | `59.5 kB` gz9 | **`52.0 kB` br11**
- **Format biner self-describing (`.pdn` v1):** magic header + versi + JSON config 16-byte aligned + direktori tensor + payload terkuantisasi (`i8` simetris per-output-channel + skala `f32`, `f16` untuk tensor kecil/depthwise, `f32` untuk bias/norm kecil).
- **Konsumsi memori & kecepatan satu thread (Node v24):**
  - Model `stage2c` INT8 (`0.871M` params, `0.904 MB` br11): `8.9 MiB` linear memory, `25.31x RT` (`RTF 0.040`).
  - Model `stage2b` INT8 (`2.235M` params, `2.292 MB` br11): `17.6 MiB` linear memory, `17.06x RT` (`RTF 0.059`).
- **Komponen reusable untuk ASR:** modul FFT Stockham mixed-radix (`src/fft.rs`) di `arbo_wasm` dapat diadaptasi untuk ekstraksi log-mel spectrogram 16 kHz (`n_fft=512`, `win=400`, `hop=160`, `80` mel bins, `per_feature` norm).

Catatan jujur: kecepatan `arbo_wasm` saat ini masih melakukan dekuantisasi `i8 -> f32` saat runtime dan memakai `sin`/`cos`/`exp` standar. Untuk ASR yang banyak didominasi matmul `Linear`/`Conv1D`, engine `tstt` C99 dengan kernel Q8/Q4 integer (`i8`/AVX-VNNI/WASM SIMD) tetap jauh lebih cepat per FLOP jika tidak memakai kernel integer dot-product khusus di Rust.

## 3. Kapan Pendekatan Ini Cocok vs Tidak Cocok untuk ASR

### Cocok dan Layak Dicoba
- **Tier 0 Nano CTC** ukuran **2M sampai 8M parameter** (target bobot **~2–5 MB** setelah Q8 atau Q4).
- Arsitektur **non-autoregressive & statis**: Conformer-CTC kecil, FastConformer-CTC kecil, QuartzNet, atau CitriNet dengan `greedy CTC` atau prefix beam sederhana.
- Target penggunaan: perintah suara lokal, input voice form/pencarian, widget web offline dengan anggaran unduhan dingin `< 5 MB`, atau integrasi bersama `arboTTS` di satu runtime Rust.

### Tidak Direkomendasikan
- **Tier 2 Accurate 114M (`v6`)**: sudah berjalan **349.9x–366.6x RT** di engine C99 `spelabs-ai/tstt`. Menulis ulang di Rust WASM tidak memberi penghematan ukuran berarti karena bobot model (62–112 MB) mendominasi total unduhan.
- **Model autoregressive besar (kelas Whisper)** dengan KV-cache dinamis dan beam search panjang: lebih praktis tetap memakai `tstt`, `onnxruntime-web`, atau WebGPU.
- **Tahap riset arsitektur yang masih sering berubah**: setiap perubahan operator menuntut pembaruan kernel manual di Rust/C.

## 4. Dua Opsi Arsitektur untuk Tier 0 Nano

### Opsi A — Tetap Pakai Engine `.tstt` C99 (Direkomendasikan Pertama)
Melatih/distilasi model **Nano Conformer-CTC atau FastConformer-CTC** yang lebih kecil dari Tier 1 (misalnya `d_model: 96–128`, `n_layers: 8–10`, `n_heads: 4`, `subsampling_factor: 4` atau `8`), tetap menggunakan tokenizer BPE `1,024` token yang mempertahankan digit `0–9` dari `v6`, lalu mengonversi lewat `tools/convert.py`.

Kelebihan:
- Tidak perlu menulis kernel ASR baru atau menjaga dua runtime.
- Memanfaatkan langsung optimasi Q8/Q4, AVX-VNNI, dan beam+hotwords yang sudah ada di `spelabs-ai/tstt`.
- Memakai ulang skrip evaluasi, `wasm_demo/`, dan `itn_id.js` yang sudah berjalan.

Risiko / hal yang perlu dicek dulu:
- Apakah `tools/convert.py` dan engine C99 `tstt` menerima dimensi `d_model`/`n_layers` bebas, serta seberapa besar overhead ukuran runtime `wasm_demo/wasm/` dibanding target budget.

### Opsi B — Paket Pure-Rust `.arbo-asr` + WASM (Hanya Jika Dibutuhkan)
Gunakan pola `arbo_wasm` (`pack_pdn.py` + crate Rust zero-dep `simd128`/`relaxed-simd` + `moduleFactory` JS) untuk model CTC kecil **2–5M parameter**, lengkap dengan frontend mel-spectrogram internal memakai Stockham FFT dan decoder CTC greedy.

Kelebihan:
- Satu stack bahasa (Rust) dan pola loader JS yang sama antara `arboTTS` dan `arbo-tstt-id`.
- Runtime WASM sangat kecil (~50–70 kB br11 sebelum tambahan FFT/mel filterbank).
- Fleksibel menambah operator khusus (misalnya `Q4` per-group atau arsitektur non-NeMo) tanpa terikat batas `convert.py`.

Kekurangan:
- Harus mengimplementasikan dan memverifikasi paritas numerik frontend mel-spectrogram 16 kHz, relative positional attention (atau konvolusi murni seperti QuartzNet/CitriNet), dan kernel integer dot-product agar kecepatan setara C99.

## 5. Rencana Validasi Bertahap (Draft)

Estimasi di bawah bersifat target awal (belum diukur untuk Tier 0 Nano ASR):

1. **Fase 0 — Audit Kompatibilitas `tstt`:**
   Periksa apakah `spelabs-ai/tstt` `tools/convert.py` menerima FastConformer/Conformer kecil (`d=96/128`, `L=8–10`) dan ukur ukuran brotli-11 `wasm_demo/wasm/` saat ini sebagai baseline.
2. **Fase 1 — Distilasi Tier 0 Nano (~3–5M params):**
   Gunakan `arbo-tstt-id-en-accurate-v6` sebagai *teacher* (CTC logit/knowledge distillation + data ID/digits) dan bekukan tokenizer BPE `1,024` token.
3. **Fase 2 — Gate Akurasi vs Ukuran:**
   Evaluasi pada suite standar repo (`FLEURS ID 100c/291c`, `YODAS3 Clean 47c`, `Brand Recall 28`, `LibriSpeech EN 200c`).
   - Target eksplorasi: ukuran **2–5 MB** (Q8/Q4), penurunan akurasi tetap layak dibanding `tiny-v0.3.1` (`23.87%` WER / `6.86%` CER pada FLEURS 291c) untuk kasus perintah suara / transkripsi ringan.
   - Bandingkan juga alternatif **Q4 pada model 13M `tiny-v0.3.1`** (`~7–8 MB` estimasi kasar) sebelum berkomitmen ke model 3–5M jika akurasi Nano turun terlalu jauh.
4. **Fase 3 — Keputusan Runtime (Opsi A vs Opsi B):**
   - Jika Opsi A (`.tstt`) lolos semua batas ukuran dan kecepatan, rilis langsung di jalur `tstt` yang ada.
   - Jika ingin menyatukan runtime web dengan `arboTTS` atau memakai arsitektur di luar batas `convert.py`, buat prototipe Opsi B di crate Rust terpisah dengan uji paritas 1:1 terhadap PyTorch CPU.

## 6. Hasil Validasi Fase 0–2 (Terukur, 2026-12-28)

Semua angka di bawah diukur menggunakan `scripts/eval_nano_suite.py` dan engine `spelabs-ai/tstt` (commit `739780b`, 4 thread & 1 thread CPU, tanpa GPU).

### 6.1 Baseline Runtime WASM (`wasm_demo/wasm/`)

| File | Raw | Gzip-9 | Brotli-11 |
| --- | ---: | ---: | ---: |
| `tstt-lib-simd128.wasm` | 127.0 kB | 52.6 kB | **45.1 kB** |
| `tstt-lib-relaxed.wasm` | 127.3 kB | 52.7 kB | **45.2 kB** |
| `tstt-lib-simd128-mt.wasm` | 139.7 kB | 56.9 kB | 48.7 kB |
| `tstt-lib-relaxed-mt.wasm` | 139.9 kB | 57.0 kB | 48.7 kB |

Runtime C99 WASM `tstt` lebih kecil sekitar **7 kB** brotli-11 dibanding `arbo_wasm_simd128.wasm` (`52.1 kB` br11). Total bersama JS glue (`tstt-wasm.js`, `worker.js`, `itn_id.js`, `sw.js`) hanya **~57.8 kB** brotli-11. Kesimpulan: **Opsi A (`.tstt` C99) menang jelas** atas Opsi B untuk Tier 0 Nano.

### 6.2 Kompatibilitas `tstt` & Hasil Eksperimen Nano (`d=128, L=10, H=4, k=9`, `4.318M` params)

Engine `src/model.c` dan `tools/convert.py` menerima `n_layers` `1..32`, `d_model` kelipatan 4 sampai 4096, dan `dw_striding` x8 tanpa modifikasi. Distilasi memakai `scripts/train_nano_distill_v1.py` (teacher `arbo-tstt-id-en-accurate-v6`, tokenizer BPE 1,024 digit-preserving `0–9`, 89,982 klip lokal, RTX 5060 Ti 0 CU, ~340–370 clips/s, 4.48 GB VRAM).

| Model | Params | Raw | Gzip-9 | ID100 dig | ID291 dig | ID291 nd | YOD47 | Brand | EN | RTx 4t | RTx 1t | RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tiny-v0.3.1.q8rs` | 13M | 14.17 MB | 12.62 MB | 24.68/7.56 | 23.87/6.86 | 22.64/6.37 | 57.95/28.31 | 7/28 | 98.30/54.03 | 586.6x | 186.9x | 28.4 MiB |
| `tiny-v0.3.1.q4` | 13M | 8.87 MB | 8.21 MB | 27.01/8.35 | 26.55/7.83 | 25.41/7.35 | 62.12/30.78 | 5/28 | 98.94/59.86 | 558.1x | 182.8x | 34.9 MiB |
| `nano-v0.1` 3 ep `q8rs` | 4.3M | 4.78 MB | 4.34 MB | 86.26/71.97 | 87.36/73.52 | 86.99/73.15 | 94.70/85.89 | 0/28 | 95.85/92.53 | 2142.1x | 782.8x | 14.7 MiB |
| `nano-v0.1` 3 ep `q4` | 4.3M | 2.70 MB | 2.45 MB | 86.68/72.08 | 87.62/73.63 | 87.19/73.32 | 95.02/86.83 | 0/28 | 95.53/91.08 | 2192.3x | 785.2x | 17.0 MiB |
| `nano-v0.1` 11 ep `q8rs` | 4.3M | 4.78 MB | 4.21 MB | 63.42/31.32 | 64.02/31.85 | 62.60/30.50 | 81.22/55.84 | 0/28 | 85.91/57.50 | **2319.0x** | **852.4x** | **14.7 MiB** |
| `nano-v0.1` 11 ep `q4` | 4.3M | **2.70 MB** | **2.37 MB** | 62.84/31.47 | 64.42/32.59 | 63.10/31.40 | 81.38/57.45 | 1/28 | 86.66/59.51 | **2363.4x** | **854.5x** | 16.9 MiB |

Laporan JSON lengkap tersimpan di `models/nano_v0.1/`.

Status jujur: target ukuran (2.37–4.78 MB), kecepatan (4x lebih cepat dari `tiny-v0.3.1`), memori (14.7 MiB RSS), degradasi Q4 kecil (+0.40 pp WER), dan paritas PyTorch ke C99 (`64.18%` vs `64.02%`) sudah **terbukti**. Akurasi 11 epoch (`64.02%` WER / `31.85%` CER) masih prototipe eksperimental (belum dirilis ke Hugging Face publik) dan masih membutuhkan training lebih lama atau dataset lebih besar jika ingin mendekati `tiny-v0.3.1` (`23.87%` WER / `6.86%` CER).

## 7. Prinsip & Batasan

- Tetap utamakan transparansi benchmark: laporkan WER/CER pada suite bersih yang sama, ukuran raw dan brotli-11, RTF 1 thread & 4 thread, serta memori puncak (RSS / WASM linear memory).
- Jaga lisensi end-to-end tetap bersih (MIT / Apache-2.0 / CC-BY-4.0) dan dokumentasikan asal dataset serta model teacher pada model card.
