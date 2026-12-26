#!/usr/bin/env python3
"""Local RTX 5060 Ti 16 GB training and .tstt conversion pipeline for arbo-tstt-id-tiny-v3.

Trains a pure Indonesian (+ Malay transfer) punctuated, cased, digit-preserving
13M Conformer-CTC model initialized from nvidia/stt_en_conformer_ctc_small (or
--init-nemo for continued fine-tuning), preserving every spelabs-ai/tstt
preprocessor and encoder invariant.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

MODEL_NAME = "arbo-tstt-id-tiny-v3"
BASE_MODEL_NAME = "nvidia/stt_en_conformer_ctc_small"
TSTT_REPO_URL = "https://github.com/spelabs-ai/tstt"
TSTT_PINNED_COMMIT = "5eed51e4e6d3b7278af74605c788ce6fa3137336"

DEFAULT_WORK_DIR = Path("/root/arbo-tiny-v3-work")
DEFAULT_OUT_DIR = Path("/root/arbo-tiny-v3-out")
DEFAULT_TSTT_REPO = Path("/root/tstt-src")
DEFAULT_TSTT_BIN = Path("/root/tstt-bench/tstt")

TARGET_SR = 16000
MIN_CLIP_SEC = 0.5
MAX_CLIP_SEC = 16.0
MIN_TEXT_CHARS = 2
DEFAULT_MAX_GS2_WITH_CACHE = 35000

REQUIRED_PREPROCESSOR_CFG = {
    "sample_rate": 16000,
    "features": 80,
    "n_fft": 512,
    "window_size": 0.025,
    "window_stride": 0.01,
    "normalize": "per_feature",
}

REQUIRED_ENCODER_CFG = {
    "n_layers": 16,
    "d_model": 176,
    "n_heads": 4,
    "conv_kernel_size": 31,
    "subsampling": "striding",
    "subsampling_factor": 4,
    "self_attention_model": "rel_pos",
    "att_context_size": [-1, -1],
    "conv_norm_type": "batch_norm",
    "causal_downsampling": False,
}

# ---------------------------------------------------------------------------
# Pure Text Normalization & Dual Evaluation Metrics (reused from bilingual v3)
# ---------------------------------------------------------------------------

_SPACE_RE = re.compile(r"\s+")
_PUNCT_DISALLOWED_RE = re.compile(r"[^A-Za-z0-9.,?!:;' \- %]+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,?!:;])")
_EVAL_ALLOWED_RE = re.compile(r"[^a-z0-9' ]+")
_EDGE_APOS_RE = re.compile(r"(?:^|\s)'+|'+(?:\s|$)")

_WHITESPACE_CTRL_TABLE = str.maketrans({"\t": " ", "\r": " ", "\n": " ", "\u00a0": " "})
_TYPO_PUNCT_TABLE = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201b": "'",
        "\u02bc": "'",
        "`": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u00ab": '"',
        "\u00bb": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2026": "...",
    }
)


def _strip_control_and_zero_width(text: str) -> str:
    s = text.translate(_WHITESPACE_CTRL_TABLE)
    return "".join(ch for ch in s if unicodedata.category(ch) not in ("Cc", "Cf"))


def _fold_diacritics_ascii(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def clean_punct_text(text: str) -> str:
    """Clean text while preserving case, digits 0-9, and punctuation . , ? ! : ; ' - %."""
    if not text:
        return ""
    s = _strip_control_and_zero_width(text)
    s = unicodedata.normalize("NFKC", s)
    s = s.translate(_TYPO_PUNCT_TABLE)
    s = _fold_diacritics_ascii(s)
    s = _PUNCT_DISALLOWED_RE.sub(" ", s)
    s = _EDGE_APOS_RE.sub(" ", s)
    s = _SPACE_RE.sub(" ", s).strip()
    s = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", s)
    if not any(ch.isalnum() for ch in s):
        return ""
    return s


def normalize_eval_text(text: str) -> str:
    """Lowercase and strip punctuation while keeping digits 0-9 for apples-to-apples eval."""
    if not text:
        return ""
    s = _strip_control_and_zero_width(text)
    s = unicodedata.normalize("NFKC", s)
    s = s.translate(_TYPO_PUNCT_TABLE)
    s = _fold_diacritics_ascii(s).lower()
    s = s.replace("-", " ")
    s = _EVAL_ALLOWED_RE.sub(" ", s)
    s = _EDGE_APOS_RE.sub(" ", s)
    return _SPACE_RE.sub(" ", s).strip()


def _levenshtein(ref: list[str], hyp: list[str]) -> int:
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    if not hyp:
        return len(ref)
    prev = list(range(len(hyp) + 1))
    for i, r_tok in enumerate(ref, start=1):
        curr = [i]
        for j, h_tok in enumerate(hyp, start=1):
            cost = 0 if r_tok == h_tok else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_wer_cer(refs: list[str], hyps: list[str]) -> dict[str, float]:
    word_edits = 0
    word_total = 0
    char_edits = 0
    char_total = 0
    for ref, hyp in zip(refs, hyps):
        r_words = ref.split()
        h_words = hyp.split()
        word_edits += _levenshtein(r_words, h_words)
        word_total += len(r_words)

        r_chars = list(ref)
        h_chars = list(hyp)
        char_edits += _levenshtein(r_chars, h_chars)
        char_total += len(r_chars)
    return {
        "wer": (word_edits / word_total) if word_total else 0.0,
        "cer": (char_edits / char_total) if char_total else 0.0,
        "word_edits": word_edits,
        "word_total": word_total,
        "char_edits": char_edits,
        "char_total": char_total,
    }


def compute_dual_wer_cer(raw_refs: list[str], raw_hyps: list[str]) -> dict[str, float]:
    """Compute both punctuated/cased and lowercase/punctuation-stripped WER/CER."""
    punct_refs = [clean_punct_text(r) for r in raw_refs]
    punct_hyps = [clean_punct_text(h) for h in raw_hyps]
    norm_refs = [normalize_eval_text(r) for r in raw_refs]
    norm_hyps = [normalize_eval_text(h) for h in raw_hyps]
    m_punct = compute_wer_cer(punct_refs, punct_hyps)
    m_norm = compute_wer_cer(norm_refs, norm_hyps)
    return {
        "wer_punct": round(m_punct["wer"], 4),
        "cer_punct": round(m_punct["cer"], 4),
        "wer_norm": round(m_norm["wer"], 4),
        "cer_norm": round(m_norm["cer"], 4),
    }


# ---------------------------------------------------------------------------
# GPU Profile Selection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GpuProfile:
    tier: str
    name: str
    vram_mib: int
    batch_size: int
    grad_accum: int
    precision: str
    num_workers: int


def select_gpu_profile(name: str, vram_mib: int, supports_bf16: bool) -> GpuProfile:
    if vram_mib <= 0:
        return GpuProfile("CPU", name, 0, 8, 1, "32-true", 2)
    precision = "bf16-mixed" if supports_bf16 else "16-mixed"
    if vram_mib >= 35000:
        return GpuProfile("A100", name, vram_mib, 64, 1, precision, 8)
    if vram_mib >= 20000:
        return GpuProfile("L4", name, vram_mib, 64, 1, precision, 6)
    if vram_mib >= 14000:
        return GpuProfile("RTX-16GB", name, vram_mib, 32, 2, precision, 4)
    return GpuProfile("Small-GPU", name, vram_mib, 16, 4, precision, 4)


def detect_gpu_profile() -> GpuProfile:
    import torch

    if not torch.cuda.is_available():
        return select_gpu_profile("cpu", 0, False)

    props = torch.cuda.get_device_properties(0)
    vram_mib = int(props.total_memory // (1024 * 1024))
    supports_bf16 = bool(torch.cuda.is_bf16_supported())
    return select_gpu_profile(props.name, vram_mib, supports_bf16)


# ---------------------------------------------------------------------------
# Manifest & Audio Helpers (idempotent caching)
# ---------------------------------------------------------------------------


def manifest_is_live(manifest_path: Path) -> bool:
    if not manifest_path.is_file() or manifest_path.stat().st_size == 0:
        return False
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            return Path(row.get("audio_filepath", "")).is_file()
    return False


def count_manifest_rows(manifest_path: Path) -> int:
    if not manifest_path.is_file():
        return 0
    with manifest_path.open("r", encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def read_manifest_rows(manifest_path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if (limit is not None and limit <= 0) or not manifest_path.is_file():
        return rows
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def _decode_audio_bytes(raw: bytes) -> tuple[Any, int]:
    import soundfile as sf

    try:
        return sf.read(io.BytesIO(raw), dtype="float32")
    except (RuntimeError, OSError, ValueError):
        # Fallback for MP3/compressed bytes when system libsndfile lacks a decoder.
        import torchaudio

        wav_tensor, sr = torchaudio.load(io.BytesIO(raw))
        return wav_tensor.transpose(0, 1).contiguous().numpy(), int(sr)


def write_pcm16_wav(audio_obj: Any, out_wav: Path) -> float | None:
    import numpy as np
    import soundfile as sf

    samples: Any = None
    sr: int | None = None

    if isinstance(audio_obj, dict):
        if audio_obj.get("array") is not None and audio_obj.get("sampling_rate"):
            samples = np.asarray(audio_obj["array"], dtype=np.float32)
            sr = int(audio_obj["sampling_rate"])
        elif audio_obj.get("bytes"):
            samples, sr = _decode_audio_bytes(bytes(audio_obj["bytes"]))
        elif audio_obj.get("path") and Path(audio_obj["path"]).is_file():
            samples, sr = sf.read(audio_obj["path"], dtype="float32")
    elif isinstance(audio_obj, (bytes, bytearray)):
        samples, sr = _decode_audio_bytes(bytes(audio_obj))
    if samples is None or sr is None:
        return None

    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim > 1:
        samples = samples.mean(axis=-1)
    if sr != TARGET_SR:
        try:
            import soxr

            samples = soxr.resample(samples, sr, TARGET_SR).astype(np.float32)
        except ImportError:
            from math import gcd
            from scipy.signal import resample_poly

            g = gcd(sr, TARGET_SR)
            samples = resample_poly(samples, TARGET_SR // g, sr // g).astype(np.float32)

    dur = float(len(samples)) / float(TARGET_SR)
    if dur < MIN_CLIP_SEC or dur > MAX_CLIP_SEC:
        return None

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), np.clip(samples, -1.0, 1.0), TARGET_SR, subtype="PCM_16")
    return round(dur, 4)


def _extract_punct_text(row: dict[str, Any]) -> str:
    for key in ("raw_transcription", "sentence", "text", "transcript", "transcription"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def _extract_audio_obj(row: dict[str, Any]) -> Any:
    for key in ("audio", "mp3", "wav"):
        val = row.get(key)
        if val is not None:
            return val
    return None


def _get_hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        return token
    tok_cache = Path("/root/.cache/huggingface/token")
    if tok_cache.is_file():
        cached = tok_cache.read_text(encoding="utf-8").strip()
        if cached:
            return cached
    return None


# ---------------------------------------------------------------------------
# Dataset Collectors (non-gated MIT / CC-BY-4.0 Parquet + optional local caches)
# ---------------------------------------------------------------------------


def collect_fleurs_parquet(
    *,
    lang_code: str,
    split: str,
    out_manifest: Path,
    audio_dir: Path,
    max_clips: int,
    hf_token: str | None,
    optional: bool = False,
    force_rebuild: bool = False,
) -> int:
    tag = f"fleurs_{lang_code}_{split}"
    if max_clips <= 0:
        return 0
    if not force_rebuild and manifest_is_live(out_manifest):
        existing = count_manifest_rows(out_manifest)
        if existing >= max_clips or (max_clips >= 5000 and existing > 0):
            print(f"[data:{tag}] Reusing existing manifest ({existing} clips): {out_manifest}", flush=True)
            return existing

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    t0 = time.time()
    filename = f"{lang_code}/{split}/0000.parquet"
    print(f"[data:{tag}] Downloading google/fleurs {filename} (refs/convert/parquet)...", flush=True)
    try:
        parquet_path = hf_hub_download(
            repo_id="google/fleurs",
            filename=filename,
            repo_type="dataset",
            revision="refs/convert/parquet",
            token=hf_token or None,
        )
        rows = pq.read_table(parquet_path).to_pylist()
    except Exception as exc:
        if optional:
            print(f"[data:{tag}] WARNING optional dataset unavailable, skipping: {exc}", flush=True)
            return 0
        raise

    audio_dir.mkdir(parents=True, exist_ok=True)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    tmp_manifest = out_manifest.with_suffix(".tmp.jsonl")
    kept = 0
    skipped_decode = 0
    with tmp_manifest.open("w", encoding="utf-8") as fh:
        for row in rows:
            if kept >= max_clips:
                break
            text = clean_punct_text(_extract_punct_text(row))
            if not text:
                continue
            wav_path = audio_dir / f"{tag}_{kept:07d}.wav"
            try:
                dur = write_pcm16_wav(_extract_audio_obj(row), wav_path)
            except Exception:
                skipped_decode += 1
                continue
            if dur is None:
                continue
            fh.write(
                json.dumps(
                    {"audio_filepath": str(wav_path.resolve()), "duration": dur, "text": text},
                    ensure_ascii=False,
                )
                + "\n"
            )
            kept += 1

    if kept == 0:
        tmp_manifest.unlink(missing_ok=True)
        if optional:
            print(f"[data:{tag}] WARNING 0 usable clips extracted (skipped_decode={skipped_decode}); skipping.", flush=True)
            return 0
        raise RuntimeError(f"0 usable clips extracted for {tag} from google/fleurs ({filename}).")

    tmp_manifest.replace(out_manifest)
    print(
        f"[data:{tag}] Saved {kept} clips (skipped_decode={skipped_decode}) -> "
        f"{out_manifest} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return kept


_CV11_SHARD_RE = re.compile(r"^data/(train|validation|test)-.*\.parquet$")


def collect_cv11_id_parquet(
    *,
    out_manifest: Path,
    audio_dir: Path,
    max_clips: int,
    hf_token: str | None,
    force_rebuild: bool = False,
) -> list[dict[str, Any]]:
    tag = "cv11_id"
    if max_clips <= 0:
        return []
    if not force_rebuild and manifest_is_live(out_manifest):
        existing = count_manifest_rows(out_manifest)
        if existing >= max_clips or (max_clips >= 25000 and existing >= 20000):
            print(f"[data:{tag}] Reusing existing manifest ({existing} clips): {out_manifest}", flush=True)
            return read_manifest_rows(out_manifest, limit=max_clips)

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    repo_id = "evanarlian/common_voice_11_0_id_filtered"
    revision = "main"
    t0 = time.time()
    api = HfApi(token=hf_token or None)
    try:
        all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=revision)
    except Exception as exc:
        print(f"[data:{tag}] WARNING list_repo_files failed for {repo_id}: {exc}", flush=True)
        return []

    parquet_files = sorted(fn for fn in all_files if _CV11_SHARD_RE.match(fn))
    if not parquet_files:
        print(f"[data:{tag}] WARNING no train/validation/test Parquet shards found in {repo_id}; skipping.", flush=True)
        return []

    print(
        f"[data:{tag}] Found {len(parquet_files)} clean shards in {repo_id} (revision={revision})",
        flush=True,
    )

    audio_dir.mkdir(parents=True, exist_ok=True)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    tmp_manifest = out_manifest.with_suffix(".tmp.jsonl")
    kept = 0
    skipped_decode = 0
    skipped_text = 0
    schema_checked = False

    with tmp_manifest.open("w", encoding="utf-8") as fh:
        for shard_idx, filename in enumerate(parquet_files):
            if kept >= max_clips:
                break
            try:
                parquet_path = hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    repo_type="dataset",
                    revision=revision,
                    token=hf_token or None,
                )
                rows = pq.read_table(parquet_path).to_pylist()
            except Exception as exc:
                print(f"[data:{tag}] WARNING failed reading shard {filename}: {exc}", flush=True)
                continue

            if not schema_checked and rows:
                cols = set(rows[0].keys())
                has_text = "sentence" in cols
                has_audio = bool(cols & {"audio", "mp3", "wav"})
                schema_checked = True
                if not has_text or not has_audio:
                    print(
                        f"[data:{tag}] WARNING unexpected schema columns {sorted(cols)} in {repo_id}; skipping.",
                        flush=True,
                    )
                    tmp_manifest.unlink(missing_ok=True)
                    return []

            print(
                f"[data:{tag}] Processing shard {shard_idx + 1}/{len(parquet_files)}: "
                f"{filename} (kept={kept}/{max_clips})",
                flush=True,
            )
            for row in rows:
                if kept >= max_clips:
                    break
                raw_sentence = row.get("sentence")
                text = clean_punct_text(raw_sentence if isinstance(raw_sentence, str) else "")
                if len(text) < MIN_TEXT_CHARS:
                    skipped_text += 1
                    continue
                audio_obj = _extract_audio_obj(row)
                if audio_obj is None:
                    skipped_decode += 1
                    continue
                wav_path = audio_dir / f"cv11_id_{kept:07d}.wav"
                try:
                    dur = write_pcm16_wav(audio_obj, wav_path)
                except Exception:
                    skipped_decode += 1
                    continue
                if dur is None:
                    continue
                fh.write(
                    json.dumps(
                        {"audio_filepath": str(wav_path.resolve()), "duration": dur, "text": text},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                kept += 1
                if kept % 5000 == 0:
                    print(f"[data:{tag}] {kept}/{max_clips} kept ({time.time() - t0:.1f}s)", flush=True)

    if kept == 0:
        tmp_manifest.unlink(missing_ok=True)
        print(
            f"[data:{tag}] WARNING 0 usable clips from {repo_id} "
            f"(skipped_decode={skipped_decode}, skipped_text={skipped_text}); skipping.",
            flush=True,
        )
        return []

    tmp_manifest.replace(out_manifest)
    print(
        f"[data:{tag}] Saved {kept} clips (skipped_decode={skipped_decode}, skipped_text={skipped_text}) "
        f"-> {out_manifest} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return read_manifest_rows(out_manifest, limit=max_clips)


def cv_dedup_key(row: dict[str, Any]) -> tuple[str, float]:
    return (normalize_eval_text(str(row.get("text", ""))), round(float(row.get("duration", 0.0)), 1))


def deduplicate_cv_rows(
    cv11_rows: Sequence[dict[str, Any]],
    cv13_rows: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    seen = {cv_dedup_key(row) for row in cv11_rows}
    unique_cv13: list[dict[str, Any]] = []
    dropped = 0
    for row in cv13_rows:
        key = cv_dedup_key(row)
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        unique_cv13.append(row)
    return unique_cv13, dropped


def bucket_sort_manifest_rows(
    rows: Sequence[dict[str, Any]],
    batch_size: int,
    seed: int,
    bucket_size: int = 256,
) -> list[dict[str, Any]]:
    items = list(rows)
    rng = random.Random(seed)
    if bucket_size <= 0 or batch_size <= 0 or len(items) <= batch_size:
        rng.shuffle(items)
        return items

    keyed = [(float(row.get("duration", 0.0)), rng.random(), row) for row in items]
    keyed.sort(key=lambda item: (item[0], item[1]))
    sorted_rows = [item[2] for item in keyed]

    batches = [sorted_rows[i : i + batch_size] for i in range(0, len(sorted_rows), batch_size)]
    if len(batches[-1]) < batch_size:
        tail = batches.pop()
        rng.shuffle(batches)
        batches.append(tail)
    else:
        rng.shuffle(batches)
    return [row for batch in batches for row in batch]


def collect_common_voice_id_parquet(
    *,
    out_manifest: Path,
    audio_dir: Path,
    max_clips: int,
    hf_token: str | None,
    force_rebuild: bool = False,
) -> int:
    tag = "cv_id"
    if max_clips <= 0:
        return 0
    if not force_rebuild and manifest_is_live(out_manifest):
        existing = count_manifest_rows(out_manifest)
        if existing >= max_clips:
            print(f"[data:{tag}] Reusing existing manifest ({existing} clips): {out_manifest}", flush=True)
            return existing

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    repo_id = "boringtaskai/common_voice_13_0_id"
    t0 = time.time()
    api = HfApi(token=hf_token or None)
    parquet_files: list[str] = []
    used_revision: str | None = None

    for rev in (None, "refs/convert/parquet"):
        try:
            all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=rev)
            matched = sorted(
                fn
                for fn in all_files
                if fn.endswith(".parquet") and ("data/train-" in fn or Path(fn).name.startswith("train"))
            )
            if matched:
                parquet_files = matched
                used_revision = rev
                break
        except Exception as exc:
            print(f"[data:{tag}] list_repo_files(revision={rev}) failed: {exc}", flush=True)

    if not parquet_files:
        print(f"[data:{tag}] WARNING no train Parquet shards found in {repo_id}; skipping.", flush=True)
        return 0

    print(
        f"[data:{tag}] Found {len(parquet_files)} shards in {repo_id} (revision={used_revision or 'main'})",
        flush=True,
    )

    audio_dir.mkdir(parents=True, exist_ok=True)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    tmp_manifest = out_manifest.with_suffix(".tmp.jsonl")
    kept = 0
    skipped_decode = 0
    skipped_text = 0
    schema_checked = False

    with tmp_manifest.open("w", encoding="utf-8") as fh:
        for shard_idx, filename in enumerate(parquet_files):
            if kept >= max_clips:
                break
            try:
                parquet_path = hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    repo_type="dataset",
                    revision=used_revision,
                    token=hf_token or None,
                )
                rows = pq.read_table(parquet_path).to_pylist()
            except Exception as exc:
                print(f"[data:{tag}] WARNING failed reading shard {filename}: {exc}", flush=True)
                continue

            if not schema_checked and rows:
                cols = set(rows[0].keys())
                has_text = bool(cols & {"sentence", "text", "transcription", "raw_transcription"})
                has_audio = bool(cols & {"audio", "mp3", "wav"})
                schema_checked = True
                if not has_text or not has_audio:
                    print(
                        f"[data:{tag}] WARNING unexpected schema columns {sorted(cols)} in {repo_id}; skipping.",
                        flush=True,
                    )
                    tmp_manifest.unlink(missing_ok=True)
                    return 0

            print(
                f"[data:{tag}] Processing shard {shard_idx + 1}/{len(parquet_files)}: "
                f"{filename} (kept={kept}/{max_clips})",
                flush=True,
            )
            for row in rows:
                if kept >= max_clips:
                    break
                text = clean_punct_text(_extract_punct_text(row))
                if len(text) < MIN_TEXT_CHARS:
                    skipped_text += 1
                    continue
                audio_obj = _extract_audio_obj(row)
                if audio_obj is None:
                    skipped_decode += 1
                    continue
                wav_path = audio_dir / f"cv_id_{kept:07d}.wav"
                try:
                    dur = write_pcm16_wav(audio_obj, wav_path)
                except Exception:
                    skipped_decode += 1
                    continue
                if dur is None:
                    continue
                fh.write(
                    json.dumps(
                        {"audio_filepath": str(wav_path.resolve()), "duration": dur, "text": text},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                kept += 1
                if kept % 5000 == 0:
                    print(f"[data:{tag}] {kept}/{max_clips} kept ({time.time() - t0:.1f}s)", flush=True)

    if kept == 0:
        tmp_manifest.unlink(missing_ok=True)
        print(
            f"[data:{tag}] WARNING 0 usable clips from {repo_id} "
            f"(skipped_decode={skipped_decode}, skipped_text={skipped_text}); skipping.",
            flush=True,
        )
        return 0

    tmp_manifest.replace(out_manifest)
    print(
        f"[data:{tag}] Saved {kept} clips (skipped_decode={skipped_decode}, skipped_text={skipped_text}) "
        f"-> {out_manifest} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return kept


def load_local_manifest_rows(
    manifest_path: Path,
    *,
    tag: str,
    limit: int | None = None,
    rebind_audio_dir: Path | None = None,
) -> list[dict[str, Any]]:
    if limit is not None and limit <= 0:
        return []
    if not manifest_path.is_file():
        raise FileNotFoundError(f"[{tag}] Manifest not found: {manifest_path}")

    kept: list[dict[str, Any]] = []
    skipped_missing = 0
    skipped_duration = 0
    skipped_text = 0

    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if limit is not None and len(kept) >= limit:
                break
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            raw_path = Path(str(row.get("audio_filepath", "")))
            audio_path = raw_path
            if not audio_path.is_file() and rebind_audio_dir is not None:
                candidate = rebind_audio_dir / raw_path.name
                if candidate.is_file():
                    audio_path = candidate
            if not audio_path.is_file():
                skipped_missing += 1
                continue

            dur = float(row.get("duration", 0.0))
            if not (MIN_CLIP_SEC <= dur <= MAX_CLIP_SEC):
                skipped_duration += 1
                continue

            text = clean_punct_text(str(row.get("text", "")))
            if len(text) < MIN_TEXT_CHARS:
                skipped_text += 1
                continue

            kept.append(
                {
                    "audio_filepath": str(audio_path.resolve()),
                    "duration": round(dur, 4),
                    "text": text,
                }
            )

    print(
        f"[data:{tag}] Loaded {len(kept)} clips from {manifest_path} "
        f"(skipped_missing={skipped_missing}, skipped_duration={skipped_duration}, skipped_text={skipped_text})",
        flush=True,
    )
    if not kept:
        raise RuntimeError(
            f"[{tag}] 0 usable local audio clips loaded from {manifest_path} "
            f"(missing={skipped_missing}, duration={skipped_duration}, text={skipped_text})."
        )
    return kept


def prepare_all_manifests(
    *,
    work_dir: Path,
    max_fleurs_train: int,
    fleurs_upsample: int,
    max_val_id: int,
    max_cv11_id: int,
    cv11_upsample: int,
    max_cv_id: int,
    cv_upsample: int,
    ms_upsample: int,
    gs2_whisper_cache: Path | None,
    max_gs2: int,
    extra_manifest: Path | None,
    extra_upsample: int,
    hf_token: str | None,
    batch_size: int,
    bucket_size: int,
    seed: int,
    force_rebuild: bool,
) -> dict[str, Any]:
    manifests_dir = work_dir / "manifests"
    audio_root = work_dir / "audio"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {}
    combined_rows: list[dict[str, Any]] = []

    fleurs_train_mp = manifests_dir / "fleurs_id_train.jsonl"
    n_fleurs_train = collect_fleurs_parquet(
        lang_code="id_id",
        split="train",
        out_manifest=fleurs_train_mp,
        audio_dir=audio_root / "fleurs_id_train",
        max_clips=max_fleurs_train,
        hf_token=hf_token,
        optional=False,
        force_rebuild=force_rebuild,
    )
    fleurs_id_rows = read_manifest_rows(fleurs_train_mp, limit=max_fleurs_train) if n_fleurs_train > 0 else []
    counts["fleurs_id_train_base"] = len(fleurs_id_rows)
    counts["fleurs_id_train_upsampled"] = len(fleurs_id_rows) * max(0, fleurs_upsample)
    for _ in range(max(0, fleurs_upsample)):
        combined_rows.extend(fleurs_id_rows)

    cv11_id_mp = manifests_dir / "cv11_id_train.jsonl"
    cv11_rows: list[dict[str, Any]] = []
    if max_cv11_id > 0 and cv11_upsample > 0:
        cv11_rows = collect_cv11_id_parquet(
            out_manifest=cv11_id_mp,
            audio_dir=audio_root / "cv11_id",
            max_clips=max_cv11_id,
            hf_token=hf_token,
            force_rebuild=force_rebuild,
        )
    counts["cv11_id_base"] = len(cv11_rows)
    counts["cv11_id_upsampled"] = len(cv11_rows) * max(0, cv11_upsample)
    for _ in range(max(0, cv11_upsample)):
        combined_rows.extend(cv11_rows)

    cv_id_mp = manifests_dir / "cv_id_train.jsonl"
    cv_rows: list[dict[str, Any]] = []
    cv_dedup_dropped = 0
    if max_cv_id > 0 and cv_upsample > 0:
        n_cv = collect_common_voice_id_parquet(
            out_manifest=cv_id_mp,
            audio_dir=audio_root / "cv_id",
            max_clips=max_cv_id,
            hf_token=hf_token,
            force_rebuild=force_rebuild,
        )
        cv_rows = read_manifest_rows(cv_id_mp, limit=max_cv_id) if n_cv > 0 else []
        if cv11_rows and cv_rows:
            cv_rows, cv_dedup_dropped = deduplicate_cv_rows(cv11_rows, cv_rows)
            print(
                f"[data:cv_dedup] Dropped {cv_dedup_dropped} CV13 clips duplicating CV11/CV13 "
                f"(kept {len(cv_rows)} unique CV13 clips)",
                flush=True,
            )
    counts["cv_dedup_dropped"] = cv_dedup_dropped
    counts["cv_id_base"] = len(cv_rows)
    counts["cv_id_upsampled"] = len(cv_rows) * max(0, cv_upsample)
    for _ in range(max(0, cv_upsample)):
        combined_rows.extend(cv_rows)

    fleurs_ms_mp = manifests_dir / "fleurs_ms_train.jsonl"
    ms_rows: list[dict[str, Any]] = []
    if ms_upsample > 0:
        n_ms = collect_fleurs_parquet(
            lang_code="ms_my",
            split="train",
            out_manifest=fleurs_ms_mp,
            audio_dir=audio_root / "fleurs_ms_train",
            max_clips=5000,
            hf_token=hf_token,
            optional=True,
            force_rebuild=force_rebuild,
        )
        ms_rows = read_manifest_rows(fleurs_ms_mp) if n_ms > 0 else []
    counts["fleurs_ms_train_base"] = len(ms_rows)
    counts["fleurs_ms_train_upsampled"] = len(ms_rows) * max(0, ms_upsample)
    for _ in range(max(0, ms_upsample)):
        combined_rows.extend(ms_rows)

    gs2_rows: list[dict[str, Any]] = []
    if gs2_whisper_cache is not None and max_gs2 > 0:
        gs2_rows = load_local_manifest_rows(
            gs2_whisper_cache,
            tag="gs2_whisper_cache",
            limit=max_gs2,
            rebind_audio_dir=audio_root / "gs2_id",
        )
        combined_rows.extend(gs2_rows)
    counts["gs2_whisper_cache"] = len(gs2_rows)

    extra_rows: list[dict[str, Any]] = []
    if extra_manifest is not None and extra_upsample > 0:
        extra_rows = load_local_manifest_rows(extra_manifest, tag="extra_manifest")
        for _ in range(extra_upsample):
            combined_rows.extend(extra_rows)
    counts["extra_manifest_base"] = len(extra_rows)
    counts["extra_manifest_upsampled"] = len(extra_rows) * max(0, extra_upsample)

    if not combined_rows:
        raise RuntimeError("No training datasets could be prepared.")

    combined_rows = bucket_sort_manifest_rows(
        combined_rows,
        batch_size=batch_size,
        seed=seed,
        bucket_size=bucket_size,
    )

    train_manifest = manifests_dir / "train_manifest.json"
    tmp_train = train_manifest.with_suffix(".tmp.json")
    with tmp_train.open("w", encoding="utf-8") as fh:
        for row in combined_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_train.replace(train_manifest)
    counts["train_total"] = len(combined_rows)

    val_id_manifest = manifests_dir / "val_id_manifest.json"
    n_val_id = collect_fleurs_parquet(
        lang_code="id_id",
        split="validation",
        out_manifest=val_id_manifest,
        audio_dir=audio_root / "fleurs_id_val",
        max_clips=max_val_id,
        hf_token=hf_token,
        optional=False,
        force_rebuild=force_rebuild,
    )
    if max_val_id < 5000 and n_val_id > max_val_id:
        val_rows = read_manifest_rows(val_id_manifest, limit=max_val_id)
        val_eval_manifest = manifests_dir / "val_id_manifest_subset.json"
        tmp_val = val_eval_manifest.with_suffix(".tmp.json")
        with tmp_val.open("w", encoding="utf-8") as fh:
            for row in val_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        tmp_val.replace(val_eval_manifest)
        val_id_manifest = val_eval_manifest
        counts["val_id"] = len(val_rows)
    else:
        counts["val_id"] = n_val_id

    print(f"[manifest] Dataset summary: {json.dumps(counts)}", flush=True)
    return {
        "train_manifest": train_manifest,
        "val_id_manifest": val_id_manifest,
        "counts": counts,
    }


# ---------------------------------------------------------------------------
# Cased SentencePiece BPE Tokenizer (NeMo Layout)
# ---------------------------------------------------------------------------


def _validate_tokenizer_dir(tok_dir: Path) -> Path:
    if not tok_dir.is_dir():
        raise FileNotFoundError(f"Tokenizer directory not found: {tok_dir}")
    missing = [name for name in ("tokenizer.model", "vocab.txt") if not (tok_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Tokenizer directory {tok_dir} is missing required files: {missing}")
    return tok_dir


def _read_vocab_txt(vocab_txt: Path) -> list[str]:
    return [line.rstrip("\r\n") for line in vocab_txt.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_bpe_tokenizer(
    train_manifest: Path,
    tok_dir: Path,
    vocab_size: int = 1024,
    *,
    force_rebuild: bool = False,
) -> Path:
    import sentencepiece as spm

    tok_dir.mkdir(parents=True, exist_ok=True)
    model_file = tok_dir / "tokenizer.model"
    vocab_file = tok_dir / "tokenizer.vocab"
    vocab_txt = tok_dir / "vocab.txt"

    if not force_rebuild and model_file.is_file() and vocab_file.is_file() and vocab_txt.is_file():
        print(f"[tokenizer] Reusing existing cased BPE tokenizer in {tok_dir}", flush=True)
        return tok_dir

    corpus_path = tok_dir / "corpus.txt"
    with train_manifest.open("r", encoding="utf-8") as fin, corpus_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            txt = clean_punct_text(str(json.loads(line).get("text", "")))
            if txt:
                fout.write(txt + "\n")

    spm.SentencePieceTrainer.train(
        input=str(corpus_path),
        model_prefix=str(tok_dir / "tokenizer"),
        vocab_size=vocab_size,
        model_type="bpe",
        character_coverage=1.0,
        pad_id=-1,
        bos_id=-1,
        eos_id=-1,
        unk_id=0,
        hard_vocab_limit=False,
        remove_extra_whitespaces=True,
        # Preserve capitalization: never use nmt_nfkc_cf.
        normalization_rule_name="nmt_nfkc",
    )

    pieces: list[str] = []
    with vocab_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            pieces.append(line.split("\t", 1)[0])
    vocab_txt.write_text("\n".join(pieces) + "\n", encoding="utf-8")
    print(f"[tokenizer] Trained cased SentencePiece BPE ({len(pieces)} pieces) -> {tok_dir}", flush=True)
    return tok_dir


def _verify_init_nemo_tokenizer(model: Any, tokenizer_dir: Path | None) -> None:
    model_tok = getattr(model, "tokenizer", None)
    model_vocab_size = getattr(model_tok, "vocab_size", None)
    dec_cfg = getattr(getattr(model, "cfg", None), "decoder", None)
    dec_vocab = list(getattr(dec_cfg, "vocabulary", None) or []) if dec_cfg is not None else []
    expected_vocab = model_vocab_size if model_vocab_size is not None else len(dec_vocab)
    if not expected_vocab:
        raise RuntimeError("Restored --init-nemo checkpoint does not contain a valid tokenizer vocabulary.")

    if tokenizer_dir is None:
        print(
            f"[tokenizer] Reusing embedded tokenizer from --init-nemo (vocab_size={expected_vocab})",
            flush=True,
        )
        return

    _validate_tokenizer_dir(tokenizer_dir)
    dir_pieces = _read_vocab_txt(tokenizer_dir / "vocab.txt")
    if len(dir_pieces) != expected_vocab:
        raise ValueError(
            f"Tokenizer vocab size mismatch between --init-nemo ({expected_vocab}) "
            f"and --tokenizer-dir ({len(dir_pieces)}): {tokenizer_dir}"
        )
    if dec_vocab and dir_pieces != dec_vocab:
        raise ValueError(
            f"Tokenizer vocabulary tokens in --tokenizer-dir do not match --init-nemo decoder vocabulary: "
            f"{tokenizer_dir}"
        )
    print(
        f"[tokenizer] Verified --tokenizer-dir matches --init-nemo (vocab_size={expected_vocab}): {tokenizer_dir}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Architecture Invariants, Checkpointing, and Training
# ---------------------------------------------------------------------------


def assert_tstt_compatible(model_cfg: Any) -> None:
    from omegaconf import OmegaConf

    cfg = OmegaConf.to_container(model_cfg, resolve=True)
    pre = cfg.get("preprocessor", {})
    enc = cfg.get("encoder", {})

    optional_defaults = {
        "frame_splicing": 1,
        "self_attention_model": "rel_pos",
        "att_context_size": [-1, -1],
        "conv_norm_type": "batch_norm",
        "causal_downsampling": False,
    }

    for key, expected in REQUIRED_PREPROCESSOR_CFG.items():
        actual = pre.get(key, optional_defaults.get(key))
        if actual is None and key in optional_defaults:
            actual = optional_defaults[key]
        if actual != expected:
            raise AssertionError(f"tstt preprocessor mismatch for '{key}': expected {expected!r}, got {actual!r}")

    for key, expected in REQUIRED_ENCODER_CFG.items():
        actual = enc.get(key, optional_defaults.get(key))
        if actual is None and key in optional_defaults:
            actual = optional_defaults[key]
        if actual != expected:
            raise AssertionError(f"tstt encoder mismatch for '{key}': expected {expected!r}, got {actual!r}")


def average_checkpoint_state_dicts(ckpt_paths: Sequence[Path]) -> dict[str, Any]:
    import torch

    if not ckpt_paths:
        raise ValueError("average_checkpoint_state_dicts requires at least one checkpoint path")

    accum: dict[str, Any] = {}
    orig_dtypes: dict[str, Any] = {}
    non_float: dict[str, Any] = {}

    for idx, ckpt_path in enumerate(ckpt_paths):
        payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        state = payload.get("state_dict", payload)
        for key, tensor in state.items():
            if not torch.is_tensor(tensor):
                if idx == 0:
                    non_float[key] = tensor
                continue
            if tensor.is_floating_point():
                if idx == 0:
                    orig_dtypes[key] = tensor.dtype
                    accum[key] = tensor.detach().to(dtype=torch.float64)
                else:
                    accum[key] += tensor.detach().to(dtype=torch.float64)
            elif idx == 0:
                non_float[key] = tensor.detach().clone()
        del payload, state

    n = float(len(ckpt_paths))
    souped: dict[str, Any] = {}
    for key, acc_tensor in accum.items():
        souped[key] = (acc_tensor / n).to(dtype=orig_dtypes[key])
    souped.update(non_float)
    return souped


def _load_ckpt_state_dict_cpu(ckpt_path: Path) -> dict[str, Any]:
    import torch

    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    return payload.get("state_dict", payload)


def _collect_recent_checkpoints(checkpoint_cb: Any, ckpt_dir: Path, k: int) -> list[Path]:
    best_k = getattr(checkpoint_cb, "best_k_models", None) or {}
    if best_k:
        ordered = sorted(best_k.items(), key=lambda kv: float(kv[1]), reverse=True)
        paths = [Path(p) for p, _ in ordered if Path(p).is_file()]
        if paths:
            return paths[:k]
    candidates = sorted(
        (p for p in ckpt_dir.glob("recent-*.ckpt") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[:k]


def _metric_to_float(metrics: Any, key: str) -> float | None:
    if not metrics or key not in metrics:
        return None
    val = metrics.get(key)
    if val is None:
        return None
    try:
        return float(val.item() if hasattr(val, "item") else val)
    except (TypeError, ValueError):
        return None


def train_nemo_conformer(
    *,
    work_dir: Path,
    train_manifest: Path,
    val_manifest: Path,
    out_dir: Path,
    gpu: GpuProfile,
    vocab_size: int,
    max_epochs: int,
    lr: float,
    min_lr: float,
    warmup_steps: int,
    val_check_interval: float,
    soup_last_k: int,
    no_soup: bool,
    bucket_size: int,
    init_nemo: Path | None,
    tokenizer_dir: Path | None,
    force_rebuild_tokenizer: bool,
) -> tuple[Path, list[str]]:
    import lightning.pytorch as pl
    import torch
    from hydra.utils import instantiate
    from lightning.pytorch.callbacks import Callback, ModelCheckpoint
    from nemo.collections.asr.models import EncDecCTCModelBPE
    from omegaconf import OmegaConf, open_dict

    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")

    metrics_history_path = work_dir / "metrics_history.jsonl"

    class EpochMetricsCallback(Callback):
        def __init__(self, history_path: Path) -> None:
            self.history_path = history_path
            self._epoch_t0 = time.time()
            self._epoch_steps = 0

        def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
            self._epoch_t0 = time.time()
            self._epoch_steps = 0
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

        def on_train_batch_end(
            self,
            trainer: pl.Trainer,
            pl_module: pl.LightningModule,
            outputs: Any,
            batch: Any,
            batch_idx: int,
        ) -> None:
            self._epoch_steps += 1

        def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
            if trainer.sanity_checking:
                return
            epoch_sec = max(1e-6, time.time() - self._epoch_t0)
            steps_per_sec = self._epoch_steps / epoch_sec
            peak_vram_mib = (
                torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
            )
            metrics = getattr(trainer, "callback_metrics", {}) or {}
            val_wer = _metric_to_float(metrics, "val_wer")
            val_loss = _metric_to_float(metrics, "val_loss")

            record = {
                "epoch": int(trainer.current_epoch),
                "epoch_sec": round(epoch_sec, 2),
                "steps": int(self._epoch_steps),
                "steps_per_sec": round(steps_per_sec, 3),
                "peak_vram_mib": round(peak_vram_mib, 1),
                "val_wer": round(val_wer, 6) if val_wer is not None else None,
                "val_loss": round(val_loss, 6) if val_loss is not None else None,
            }
            self.history_path.parent.mkdir(parents=True, exist_ok=True)
            with self.history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")

            wer_str = f"{val_wer:.4f}" if val_wer is not None else "n/a"
            loss_str = f"{val_loss:.4f}" if val_loss is not None else "n/a"
            print(
                f"[epoch {trainer.current_epoch:02d}] val_wer={wer_str} val_loss={loss_str} "
                f"| epoch_sec={epoch_sec:.1f}s | {steps_per_sec:.2f} it/s | peak_vram={peak_vram_mib:.0f} MiB",
                flush=True,
            )

    if init_nemo is not None:
        if not init_nemo.is_file():
            raise FileNotFoundError(f"--init-nemo checkpoint not found: {init_nemo}")
        print(f"[train] Restoring checkpoint from {init_nemo}...", flush=True)
        model = EncDecCTCModelBPE.restore_from(str(init_nemo), map_location="cpu")
        _verify_init_nemo_tokenizer(model, tokenizer_dir)
    else:
        if tokenizer_dir is not None:
            tok_dir = _validate_tokenizer_dir(tokenizer_dir)
            print(f"[tokenizer] Using provided tokenizer directory: {tok_dir}", flush=True)
        else:
            tok_dir = build_bpe_tokenizer(
                train_manifest,
                work_dir / f"tokenizer_bpe_{vocab_size}",
                vocab_size=vocab_size,
                force_rebuild=force_rebuild_tokenizer,
            )
        print(f"[train] Loading base model: {BASE_MODEL_NAME}", flush=True)
        model = EncDecCTCModelBPE.from_pretrained(model_name=BASE_MODEL_NAME)
        assert_tstt_compatible(model.cfg)
        model.change_vocabulary(new_tokenizer_dir=str(tok_dir), new_tokenizer_type="bpe")

    assert_tstt_compatible(model.cfg)

    with open_dict(model.cfg):
        model.cfg.spec_augment = OmegaConf.create(
            {
                "_target_": "nemo.collections.asr.modules.SpectrogramAugmentation",
                "freq_masks": 2,
                "time_masks": 5,
                "freq_width": 27,
                "time_width": 0.05,
            }
        )
        model.cfg.train_ds.manifest_filepath = str(train_manifest)
        model.cfg.train_ds.is_tarred = False
        model.cfg.train_ds.tarred_audio_filepaths = None
        if "use_lhotse" in model.cfg.train_ds:
            model.cfg.train_ds.use_lhotse = False
        model.cfg.train_ds.batch_size = gpu.batch_size
        model.cfg.train_ds.num_workers = gpu.num_workers
        model.cfg.train_ds.shuffle = bucket_size <= 0
        model.cfg.train_ds.pin_memory = gpu.tier != "CPU"
        model.cfg.train_ds.max_duration = MAX_CLIP_SEC
        model.cfg.train_ds.min_duration = MIN_CLIP_SEC

        model.cfg.validation_ds.manifest_filepath = str(val_manifest)
        model.cfg.validation_ds.is_tarred = False
        model.cfg.validation_ds.tarred_audio_filepaths = None
        if "use_lhotse" in model.cfg.validation_ds:
            model.cfg.validation_ds.use_lhotse = False
        model.cfg.validation_ds.batch_size = gpu.batch_size
        model.cfg.validation_ds.num_workers = gpu.num_workers
        model.cfg.validation_ds.shuffle = False
        model.cfg.validation_ds.pin_memory = gpu.tier != "CPU"

        model.cfg.optim = OmegaConf.create(
            {
                "name": "adamw",
                "lr": lr,
                "betas": [0.9, 0.98],
                "weight_decay": 1e-3,
                "sched": {
                    "name": "CosineAnnealing",
                    "warmup_steps": warmup_steps,
                    "warmup_ratio": None,
                    "min_lr": min_lr,
                },
            }
        )

    if hasattr(model, "spec_augmentation") and getattr(model.cfg, "spec_augment", None) is not None:
        model.spec_augmentation = instantiate(model.cfg.spec_augment)

    model.setup_training_data(model.cfg.train_ds)
    model.setup_validation_data(model.cfg.validation_ds)
    model.setup_optimization(model.cfg.optim)

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_cb = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        filename="best-{epoch:02d}-{val_wer:.4f}",
        monitor="val_wer",
        mode="min",
        save_top_k=1,
        save_last=False,
    )
    keep_recent = max(1, soup_last_k)
    recent_ckpt_cb = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        filename="recent-{epoch:02d}-{val_wer:.4f}",
        monitor="epoch",
        mode="max",
        save_top_k=keep_recent,
        save_last=True,
    )
    callbacks: list[Callback] = [best_ckpt_cb, recent_ckpt_cb, EpochMetricsCallback(metrics_history_path)]

    trainer = pl.Trainer(
        accelerator="gpu" if gpu.tier != "CPU" else "cpu",
        devices=1,
        precision=gpu.precision,
        max_epochs=max_epochs,
        accumulate_grad_batches=gpu.grad_accum,
        val_check_interval=val_check_interval,
        gradient_clip_val=1.0,
        log_every_n_steps=25,
        enable_checkpointing=True,
        default_root_dir=str(out_dir / "pl_logs"),
        callbacks=callbacks,
    )

    model.set_trainer(trainer)
    trainer.fit(model)

    # Apply checkpoints in-memory on CPU via strict load_state_dict;
    # load_from_checkpoint crashes on nemo:tokenizer.model URIs.
    model_export = model.cpu()
    used_ckpts: list[str] = []
    recent_ckpts = _collect_recent_checkpoints(recent_ckpt_cb, ckpt_dir, keep_recent)
    if not no_soup and soup_last_k > 1 and len(recent_ckpts) >= soup_last_k:
        chosen = recent_ckpts[:soup_last_k]
        used_ckpts = [p.name for p in chosen]
        print(f"[soup] Averaging last-{len(chosen)} checkpoints on CPU: {used_ckpts}", flush=True)
        souped_sd = average_checkpoint_state_dicts(chosen)
        model_export.load_state_dict(souped_sd, strict=True)
        del souped_sd
    else:
        best_path = Path(best_ckpt_cb.best_model_path) if best_ckpt_cb.best_model_path else None
        if best_path is not None and best_path.is_file():
            used_ckpts = [best_path.name]
            print(f"[train] Loading best val_wer checkpoint on CPU: {best_path}", flush=True)
            best_sd = _load_ckpt_state_dict_cpu(best_path)
            model_export.load_state_dict(best_sd, strict=True)
            del best_sd
        else:
            used_ckpts = ["in_memory_final"]
            print("[train] Exporting final in-memory weights (no best checkpoint recorded).", flush=True)

    assert_tstt_compatible(model_export.cfg)
    nemo_path = out_dir / f"{MODEL_NAME}.nemo"
    model_export.save_to(str(nemo_path))
    print(f"[train] Exported NeMo checkpoint -> {nemo_path}", flush=True)

    del model, model_export
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return nemo_path, used_ckpts


# ---------------------------------------------------------------------------
# spelabs-ai/tstt Conversion & Local Benchmark
# ---------------------------------------------------------------------------


def _ensure_pinned_tstt_repo(tstt_dir: Path, commit: str = TSTT_PINNED_COMMIT) -> str:
    if not (tstt_dir / ".git").is_dir():
        if tstt_dir.exists():
            shutil.rmtree(tstt_dir)
        tstt_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init"], cwd=str(tstt_dir), check=True)
        subprocess.run(["git", "remote", "add", "origin", TSTT_REPO_URL], cwd=str(tstt_dir), check=True)
        subprocess.run(["git", "fetch", "--depth", "1", "origin", commit], cwd=str(tstt_dir), check=True)
        subprocess.run(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=str(tstt_dir), check=True)
    else:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(tstt_dir), capture_output=True, text=True, check=False
        ).stdout.strip()
        if head != commit:
            subprocess.run(["git", "fetch", "--depth", "1", "origin", commit], cwd=str(tstt_dir), check=True)
            subprocess.run(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=str(tstt_dir), check=True)
    actual = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(tstt_dir), capture_output=True, text=True, check=True
    ).stdout.strip()
    print(f"[tstt] Using spelabs-ai/tstt at commit {actual}", flush=True)
    return actual


def convert_to_tstt(
    nemo_path: Path,
    out_dir: Path,
    tstt_repo: Path,
) -> tuple[str, Path, Path | None]:
    actual_commit = _ensure_pinned_tstt_repo(tstt_repo, TSTT_PINNED_COMMIT)

    extracted_dir = out_dir / "extracted_nemo"
    if extracted_dir.exists():
        shutil.rmtree(extracted_dir)
    extracted_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(nemo_path, "r:*") as tar:
        tar.extractall(path=extracted_dir)

    q8_path = out_dir / f"{MODEL_NAME}.q8.tstt"
    q8rs_path: Path | None = out_dir / f"{MODEL_NAME}.q8rs.tstt"

    subprocess.run(
        [
            sys.executable,
            str(tstt_repo / "tools" / "convert.py"),
            str(extracted_dir),
            str(q8_path),
            "--quant",
            "q8",
            "--fold-ln",
        ],
        check=True,
    )

    add_rowsums_py = tstt_repo / "tools" / "add_rowsums.py"
    if add_rowsums_py.is_file():
        try:
            subprocess.run(
                [sys.executable, str(add_rowsums_py), str(q8_path), str(q8rs_path)],
                check=True,
            )
        except Exception as exc:
            print(f"[tstt] WARNING add_rowsums.py failed (keeping {q8_path.name}): {exc}", flush=True)
            if q8rs_path is not None and q8rs_path.exists():
                q8rs_path.unlink(missing_ok=True)
            q8rs_path = None
    else:
        print(f"[tstt] WARNING add_rowsums.py not found; keeping {q8_path.name}.", flush=True)
        q8rs_path = None

    q8rs_msg = f"{q8rs_path.stat().st_size / 1e6:.2f} MB" if q8rs_path and q8rs_path.is_file() else "skipped"
    print(f"[tstt] Converted q8={q8_path.stat().st_size / 1e6:.2f} MB, q8rs={q8rs_msg}", flush=True)
    return actual_commit, q8_path, q8rs_path


def benchmark_tstt_manifest(
    tstt_bin: Path,
    model_path: Path,
    manifest_path: Path,
    *,
    threads: int = 4,
    chunk_size: int = 128,
    num_samples: int = 8,
) -> dict[str, Any]:
    if not manifest_path.is_file():
        return {"clips": 0, "error": f"missing manifest: {manifest_path}"}

    rows = read_manifest_rows(manifest_path)
    if not rows:
        return {"clips": 0, "error": "empty manifest"}

    raw_refs: list[str] = []
    raw_hyps: list[str] = []
    total_audio_s = 0.0
    total_compute_s = 0.0
    rtf_re = re.compile(r"audio\s+([0-9.]+)\s+s,\s+compute\s+([0-9.]+)\s+s")

    for start in range(0, len(rows), chunk_size):
        chunk = rows[start : start + chunk_size]
        wav_paths = [r["audio_filepath"] for r in chunk]
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(tstt_bin), "-m", str(model_path), "-t", str(threads), *wav_paths],
            capture_output=True,
            text=True,
            check=True,
        )
        wall_s = time.perf_counter() - t0
        out_lines = proc.stdout.splitlines()
        if len(out_lines) < len(chunk):
            out_lines.extend([""] * (len(chunk) - len(out_lines)))

        m = rtf_re.search(proc.stderr)
        if m:
            total_audio_s += float(m.group(1))
            total_compute_s += float(m.group(2))
        else:
            total_audio_s += sum(float(r.get("duration", 0.0)) for r in chunk)
            total_compute_s += wall_s

        for row, hyp_raw in zip(chunk, out_lines):
            raw_refs.append(str(row["text"]))
            raw_hyps.append(hyp_raw)

    metrics = compute_dual_wer_cer(raw_refs, raw_hyps)
    rtf = (total_compute_s / total_audio_s) if total_audio_s > 0 else 0.0
    samples = [
        {"ref": clean_punct_text(r), "hyp": clean_punct_text(h)}
        for r, h in zip(raw_refs[:num_samples], raw_hyps[:num_samples])
    ]
    return {
        "model_file": model_path.name,
        "clips": len(rows),
        "audio_sec": round(total_audio_s, 3),
        "compute_sec": round(total_compute_s, 4),
        "rtf": round(rtf, 5),
        "realtime_x": round(1.0 / rtf, 1) if rtf > 0 else 0.0,
        **metrics,
        "samples": samples,
    }


def _file_size_or_none(path: Path | None) -> int | None:
    if path is not None and path.is_file():
        return path.stat().st_size
    return None


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Local RTX 5060 Ti 16 GB training and .tstt conversion pipeline for "
            "arbo-tstt-id-tiny-v3 (13M Conformer-CTC, pure Indonesian + Malay transfer)"
        )
    )
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--tstt-repo", type=Path, default=DEFAULT_TSTT_REPO)
    p.add_argument("--tstt-bin", type=Path, default=DEFAULT_TSTT_BIN)
    p.add_argument("--tstt-threads", type=int, default=4)

    p.add_argument("--init-nemo", type=Path, default=None, help="Continue fine-tuning from an existing .nemo")
    p.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=None,
        help="Optional tokenizer dir (validated against --init-nemo if both are given)",
    )
    p.add_argument("--vocab-size", type=int, default=1024)

    p.add_argument("--max-fleurs-train", type=int, default=5000)
    p.add_argument("--fleurs-upsample", type=int, default=4)
    p.add_argument("--max-val-id", type=int, default=5000)
    p.add_argument("--max-cv11-id", type=int, default=30000)
    p.add_argument("--cv11-upsample", type=int, default=1)
    p.add_argument("--max-cv-id", type=int, default=20000)
    p.add_argument("--cv-upsample", type=int, default=1)
    p.add_argument("--ms-upsample", type=int, default=1)
    p.add_argument(
        "--gs2-whisper-cache",
        type=Path,
        default=None,
        help="Optional cached Whisper v3 Turbo punctuated JSONL ({audio_filepath, duration, text})",
    )
    p.add_argument(
        "--max-gs2",
        type=int,
        default=None,
        help="Max rows from --gs2-whisper-cache (default: 0 if cache omitted, 35000 if provided)",
    )
    p.add_argument("--extra-manifest", type=Path, default=None, help="Optional extra JSONL manifest for fine-tuning")
    p.add_argument("--extra-upsample", type=int, default=1)
    p.add_argument("--force-rebuild-manifests", action="store_true")

    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--bucket-size", type=int, default=256, help="Length-bucketed batch ordering (0 disables)")
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--precision", type=str, default=None)
    p.add_argument("--epochs", "--max-epochs", dest="epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--val-check-interval", type=float, default=1.0)
    p.add_argument("--soup-last-k", type=int, default=3)
    p.add_argument("--no-soup", action="store_true")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--prepare-only", action="store_true", help="Prepare manifests (and tokenizer) then exit")
    p.add_argument("--skip-convert", action="store_true")
    p.add_argument("--skip-bench", action="store_true")
    p.add_argument("--smoke-test", action="store_true", help="Fast 1-epoch end-to-end validation run")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.time()

    if args.max_gs2 is None:
        args.max_gs2 = DEFAULT_MAX_GS2_WITH_CACHE if args.gs2_whisper_cache is not None else 0

    if args.init_nemo is not None and not args.init_nemo.is_file():
        raise FileNotFoundError(f"--init-nemo checkpoint not found: {args.init_nemo}")
    if args.tokenizer_dir is not None:
        _validate_tokenizer_dir(args.tokenizer_dir)
    if args.gs2_whisper_cache is not None and not args.gs2_whisper_cache.is_file():
        raise FileNotFoundError(f"--gs2-whisper-cache file not found: {args.gs2_whisper_cache}")
    if args.extra_manifest is not None and not args.extra_manifest.is_file():
        raise FileNotFoundError(f"--extra-manifest file not found: {args.extra_manifest}")

    gpu = detect_gpu_profile()
    gpu = GpuProfile(
        tier=gpu.tier,
        name=gpu.name,
        vram_mib=gpu.vram_mib,
        batch_size=args.batch_size if args.batch_size is not None else gpu.batch_size,
        grad_accum=args.grad_accum if args.grad_accum is not None else gpu.grad_accum,
        precision=args.precision if args.precision is not None else gpu.precision,
        num_workers=args.num_workers if args.num_workers is not None else gpu.num_workers,
    )

    if args.smoke_test:
        args.max_fleurs_train = min(args.max_fleurs_train, 32)
        args.max_val_id = min(args.max_val_id, 32)
        args.max_cv11_id = min(args.max_cv11_id, 32)
        args.cv11_upsample = 1
        args.max_cv_id = min(args.max_cv_id, 32)
        args.fleurs_upsample = 1
        args.cv_upsample = 1
        args.ms_upsample = 0
        if args.gs2_whisper_cache is not None:
            args.max_gs2 = min(args.max_gs2, 32)
        args.epochs = 1
        args.warmup_steps = min(args.warmup_steps, 5)
        args.val_check_interval = 1.0
        args.soup_last_k = 1
        gpu = GpuProfile(
            tier=gpu.tier,
            name=gpu.name,
            vram_mib=gpu.vram_mib,
            batch_size=min(gpu.batch_size, 16),
            grad_accum=1,
            precision=gpu.precision,
            num_workers=min(gpu.num_workers, 2),
        )

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[init] {MODEL_NAME} | GPU={gpu.name} ({gpu.tier}, {gpu.vram_mib} MiB) | "
        f"batch={gpu.batch_size} grad_accum={gpu.grad_accum} (eff={gpu.batch_size * gpu.grad_accum}) "
        f"precision={gpu.precision} workers={gpu.num_workers} smoke={args.smoke_test}",
        flush=True,
    )

    prep = prepare_all_manifests(
        work_dir=args.work_dir,
        max_fleurs_train=args.max_fleurs_train,
        fleurs_upsample=args.fleurs_upsample,
        max_val_id=args.max_val_id,
        max_cv11_id=args.max_cv11_id,
        cv11_upsample=args.cv11_upsample,
        max_cv_id=args.max_cv_id,
        cv_upsample=args.cv_upsample,
        ms_upsample=args.ms_upsample,
        gs2_whisper_cache=args.gs2_whisper_cache,
        max_gs2=args.max_gs2,
        extra_manifest=args.extra_manifest,
        extra_upsample=args.extra_upsample,
        hf_token=_get_hf_token(),
        batch_size=gpu.batch_size,
        bucket_size=args.bucket_size,
        seed=args.seed,
        force_rebuild=args.force_rebuild_manifests,
    )

    if args.prepare_only:
        if args.init_nemo is None and args.tokenizer_dir is None:
            build_bpe_tokenizer(
                prep["train_manifest"],
                args.work_dir / f"tokenizer_bpe_{args.vocab_size}",
                vocab_size=args.vocab_size,
                force_rebuild=args.force_rebuild_manifests,
            )
        print(
            f"[done] prepare-only complete | work_dir={args.work_dir} | counts={json.dumps(prep['counts'])}",
            flush=True,
        )
        return 0

    nemo_path, used_ckpts = train_nemo_conformer(
        work_dir=args.work_dir,
        train_manifest=prep["train_manifest"],
        val_manifest=prep["val_id_manifest"],
        out_dir=args.out_dir,
        gpu=gpu,
        vocab_size=args.vocab_size,
        max_epochs=args.epochs,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        val_check_interval=args.val_check_interval,
        soup_last_k=args.soup_last_k,
        no_soup=args.no_soup,
        bucket_size=args.bucket_size,
        init_nemo=args.init_nemo,
        tokenizer_dir=args.tokenizer_dir,
        force_rebuild_tokenizer=args.force_rebuild_manifests,
    )

    tstt_commit = TSTT_PINNED_COMMIT
    q8_path: Path | None = None
    q8rs_path: Path | None = None
    if not args.skip_convert:
        tstt_commit, q8_path, q8rs_path = convert_to_tstt(nemo_path, args.out_dir, args.tstt_repo)

    bench_model = q8rs_path if (q8rs_path is not None and q8rs_path.is_file()) else q8_path
    if args.skip_bench:
        eval_id: dict[str, Any] = {"clips": 0, "skipped": True}
    elif bench_model is None or not bench_model.is_file():
        eval_id = {"clips": 0, "error": "no .tstt artifact available (conversion skipped or failed)"}
    elif not args.tstt_bin.is_file():
        eval_id = {"clips": 0, "error": f"tstt binary not found: {args.tstt_bin}"}
    else:
        print(f"[eval] Benchmarking {bench_model.name} on {prep['val_id_manifest']}...", flush=True)
        eval_id = benchmark_tstt_manifest(
            args.tstt_bin,
            bench_model,
            prep["val_id_manifest"],
            threads=args.tstt_threads,
            num_samples=8,
        )

    report = {
        "model": MODEL_NAME,
        "base_model": BASE_MODEL_NAME,
        "init_nemo": str(args.init_nemo) if args.init_nemo else None,
        "tstt_commit": tstt_commit if not args.skip_convert else None,
        "vocab_size": args.vocab_size,
        "used_checkpoints": used_ckpts,
        "soup_enabled": (not args.no_soup and args.soup_last_k > 1),
        "soup_last_k": args.soup_last_k,
        "bucket_size": args.bucket_size,
        "epochs": args.epochs,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "warmup_steps": args.warmup_steps,
        "smoke_test": args.smoke_test,
        "gpu": asdict(gpu),
        "dataset_counts": prep["counts"],
        "artifacts": {
            "nemo_path": str(nemo_path),
            "nemo_bytes": _file_size_or_none(nemo_path),
            "q8_tstt_path": str(q8_path) if q8_path else None,
            "q8_tstt_bytes": _file_size_or_none(q8_path),
            "q8rs_tstt_path": str(q8rs_path) if q8rs_path else None,
            "q8rs_tstt_bytes": _file_size_or_none(q8rs_path),
        },
        "eval_fleurs_id": eval_id,
        "elapsed_sec": round(time.time() - t_start, 1),
    }

    report_path = args.out_dir / "eval_report_tiny_v3.json"
    tmp_report = report_path.with_suffix(".tmp.json")
    tmp_report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_report.replace(report_path)
    print(f"[eval] Wrote report -> {report_path}", flush=True)

    summary_metrics = (
        f"wer_punct={eval_id['wer_punct']:.4f} cer_punct={eval_id['cer_punct']:.4f} "
        f"wer_norm={eval_id['wer_norm']:.4f} cer_norm={eval_id['cer_norm']:.4f} "
        f"rtf={eval_id['rtf']:.5f} ({eval_id['realtime_x']:.1f}x)"
        if "wer_punct" in eval_id
        else f"eval={eval_id.get('error', 'skipped')}"
    )
    print(
        f"[summary] nemo={nemo_path} q8={q8_path} q8rs={q8rs_path} report={report_path} | "
        f"{summary_metrics} | elapsed={report['elapsed_sec']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
