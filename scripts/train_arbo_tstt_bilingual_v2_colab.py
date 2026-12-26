#!/usr/bin/env python3
"""Colab L4/A100 Tier 2 Bilingual v2 training pipeline for arbo-tstt-id-en-v2.

Downloads GigaSpeech 2 Indonesian tarballs, FLEURS ID Parquet, and LibriSpeech EN
Parquet via direct hf_hub_download + pyarrow + soundfile (no datasets.load_dataset
audio decoding), pseudo-labels and quality-filters GS2 ID clips with
faster-whisper-large-v3-turbo (with local and Google Drive caching), trains a fresh
1,024-token bilingual SentencePiece BPE tokenizer and nvidia/parakeet-tdt_ctc-110m
with strong SpecAugment and duration-bucketed batching, averages the top-3
val_wer checkpoints into a model soup, exports CTC-only .q8rs.tstt and .q4.tstt,
benchmarks both quantized models on FLEURS ID and LibriSpeech EN, and syncs all
artifacts to Google Drive via rclone with 403-quota retry backoff.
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
from typing import Any, Callable, Sequence

_ID_UNITS = (
    "nol",
    "satu",
    "dua",
    "tiga",
    "empat",
    "lima",
    "enam",
    "tujuh",
    "delapan",
    "sembilan",
)

_ID_THOUSANDS_RE = re.compile(r"(?<!\d)(\d{1,3}(?:\.\d{3})+)(?!\.\d)(?!\d)")
_INT_TOKEN_RE = re.compile(r"\d+")
_ID_ALLOWED_RE = re.compile(r"[^a-z'\s]+")
_EN_ALLOWED_RE = re.compile(r"[^a-z'\s]+")
_SPACE_RE = re.compile(r"\s+")
_EDGE_APOS_RE = re.compile(r"(?:^|\s)'+|'+(?:\s|$)")

MIN_CLIP_SEC = 0.6
MAX_CLIP_SEC = 20.0
MAX_WHISPER_CHARS_PER_SEC = 35.0
MIN_WHISPER_CHARS = 2
MIN_REPETITION_RUN = 4
TARGET_SR = 16000
MAX_ID_INT = 999_999_999

MODEL_NAME = "arbo-tstt-id-en-v2"
BASE_MODEL_NAME = "nvidia/parakeet-tdt_ctc-110m"
TSTT_REPO_URL = "https://github.com/spelabs-ai/tstt"
WHISPER_CACHE_FILENAME = "gs2_id_whisper_v3_turbo.jsonl"
DEFAULT_WHISPER_MODEL = "turbo"
DEFAULT_WORK_DIR = Path("/content/arbo-bilingual-v2-work")
DEFAULT_OUT_DIR = Path("/content/arbo-bilingual-v2-out")
DEFAULT_GDRIVE_DEST = "gdrive:arbo-tstt-id-en-v2/"
DEFAULT_EN_SPLITS = ("clean/train.100", "clean/train.360", "other/train.500")

REQUIRED_PREPROCESSOR_CFG = {
    "sample_rate": 16000,
    "features": 80,
    "n_fft": 512,
    "window_size": 0.025,
    "window_stride": 0.01,
    "normalize": "per_feature",
    "frame_splicing": 1,
}

REQUIRED_ENCODER_CFG = {
    "subsampling": "dw_striding",
    "subsampling_factor": 8,
    "self_attention_model": "rel_pos",
    "att_context_size": [-1, -1],
    "conv_norm_type": "batch_norm",
    "causal_downsampling": False,
}

_RCLONE_QUOTA_MARKERS = (
    "403",
    "userratelimitexceeded",
    "ratelimitexceeded",
    "quota",
    "too many requests",
    "429",
)


def int_to_id_words(n: int) -> str:
    if n < 0 or n > MAX_ID_INT:
        raise ValueError(f"Integer out of supported range 0..{MAX_ID_INT}: {n}")
    if n < 10:
        return _ID_UNITS[n]
    if n == 10:
        return "sepuluh"
    if n == 11:
        return "sebelas"
    if n < 20:
        return f"{_ID_UNITS[n - 10]} belas"
    if n < 100:
        tens, rem = divmod(n, 10)
        base = f"{_ID_UNITS[tens]} puluh"
        return f"{base} {_ID_UNITS[rem]}" if rem else base
    if n < 200:
        rem = n - 100
        return f"seratus {int_to_id_words(rem)}" if rem else "seratus"
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        base = f"{_ID_UNITS[hundreds]} ratus"
        return f"{base} {int_to_id_words(rem)}" if rem else base
    if n < 2000:
        rem = n - 1000
        return f"seribu {int_to_id_words(rem)}" if rem else "seribu"
    if n < 1_000_000:
        thousands, rem = divmod(n, 1000)
        base = f"{int_to_id_words(thousands)} ribu"
        return f"{base} {int_to_id_words(rem)}" if rem else base
    millions, rem = divmod(n, 1_000_000)
    base = f"{int_to_id_words(millions)} juta"
    return f"{base} {int_to_id_words(rem)}" if rem else base


def _spell_digits_id(digits: str) -> str:
    return " ".join(_ID_UNITS[int(ch)] for ch in digits)


def _replace_id_thousands(match: re.Match[str]) -> str:
    digits = match.group(1).replace(".", "")
    if len(digits) > 9 or (len(digits) > 1 and digits.startswith("0")):
        return f" {_spell_digits_id(digits)} "
    return f" {int_to_id_words(int(digits))} "


def _replace_id_int(match: re.Match[str]) -> str:
    digits = match.group(0)
    if len(digits) > 9 or (len(digits) > 1 and digits.startswith("0")):
        return f" {_spell_digits_id(digits)} "
    return f" {int_to_id_words(int(digits))} "


def _fold_diacritics_ascii(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def normalize_id_text(text: str) -> str:
    """Normalize Indonesian text to lowercase ASCII-friendly [a-z' ] with expanded numbers."""
    if not text:
        return ""
    s = _fold_diacritics_ascii(unicodedata.normalize("NFKC", text)).lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    s = s.replace("\u2013", " ").replace("\u2014", " ").replace("-", " ")
    s = _ID_THOUSANDS_RE.sub(_replace_id_thousands, s)
    s = _INT_TOKEN_RE.sub(_replace_id_int, s)
    s = _ID_ALLOWED_RE.sub(" ", s)
    s = _EDGE_APOS_RE.sub(" ", s)
    s = _SPACE_RE.sub(" ", s).strip()
    return s


def normalize_en_text(text: str) -> str:
    """Normalize English transcript to lowercase [a-z' ] matching the bilingual BPE alphabet."""
    if not text:
        return ""
    s = _fold_diacritics_ascii(unicodedata.normalize("NFKC", text)).lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    s = s.replace("\u2013", " ").replace("\u2014", " ").replace("-", " ")
    s = _EN_ALLOWED_RE.sub(" ", s)
    s = _EDGE_APOS_RE.sub(" ", s)
    s = _SPACE_RE.sub(" ", s).strip()
    return s


def has_repetition_loop(text: str, min_repeat: int = MIN_REPETITION_RUN) -> bool:
    """Detect Whisper hallucination loops where a 1- or 2-word span repeats consecutively."""
    words = text.split()
    if len(words) < min_repeat:
        return False

    run = 1
    for idx in range(1, len(words)):
        if words[idx] == words[idx - 1]:
            run += 1
            if run >= min_repeat:
                return True
        else:
            run = 1

    if len(words) >= 2 * min_repeat:
        for start in range(len(words) - 2 * min_repeat + 1):
            pair = (words[start], words[start + 1])
            repeats = 1
            pos = start + 2
            while pos + 1 < len(words) and (words[pos], words[pos + 1]) == pair:
                repeats += 1
                if repeats >= min_repeat:
                    return True
                pos += 2
    return False


def filter_whisper_transcript(text: str, duration: float) -> tuple[str | None, str | None]:
    """Return (normalized_text, None) if valid, else (None, drop_reason)."""
    if duration < MIN_CLIP_SEC or duration > MAX_CLIP_SEC:
        return None, "duration"
    norm = normalize_id_text(text)
    if len(norm) < MIN_WHISPER_CHARS:
        return None, "empty_or_short"
    if (len(norm) / duration) > MAX_WHISPER_CHARS_PER_SEC:
        return None, "chars_per_sec"
    if has_repetition_loop(norm, min_repeat=MIN_REPETITION_RUN):
        return None, "repetition"
    return norm, None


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


@dataclass(frozen=True)
class GpuProfile:
    tier: str
    name: str
    vram_mib: int
    batch_size: int
    grad_accum: int
    precision: str
    num_workers: int


@dataclass
class WhisperFilterStats:
    total: int = 0
    kept: int = 0
    dropped_duration: int = 0
    dropped_empty_or_short: int = 0
    dropped_chars_per_sec: int = 0
    dropped_repetition: int = 0
    dropped_error: int = 0
    elapsed_sec: float = 0.0
    source: str = "whisper_v3_turbo"


@dataclass(frozen=True)
class ExportArtifacts:
    tstt_bin: Path | None
    q8_path: Path
    q8rs_path: Path
    q4_path: Path | None


def detect_gpu_profile() -> GpuProfile:
    import torch

    if not torch.cuda.is_available():
        return GpuProfile("CPU", "cpu", 0, 8, 1, "32-true", 2)

    props = torch.cuda.get_device_properties(0)
    vram_mib = int(props.total_memory // (1024 * 1024))
    name = props.name
    supports_bf16 = props.major >= 8

    if vram_mib >= 35000:
        return GpuProfile(
            "A100",
            name,
            vram_mib,
            64,
            1,
            "bf16-mixed" if supports_bf16 else "16-mixed",
            8,
        )
    if vram_mib >= 20000:
        return GpuProfile(
            "L4",
            name,
            vram_mib,
            16,
            4,
            "bf16-mixed" if supports_bf16 else "16-mixed",
            6,
        )
    return GpuProfile("T4", name, vram_mib, 8, 4, "16-mixed", 4)


def rclone_remote_ready(dest: str) -> bool:
    if not dest or shutil.which("rclone") is None:
        return False
    remote = dest.split(":", 1)[0] + ":"
    res = subprocess.run(["rclone", "listremotes"], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return False
    return remote in {line.strip() for line in res.stdout.splitlines() if line.strip()}


def _is_rclone_quota_error(stderr: str) -> bool:
    low = stderr.lower()
    return any(marker in low for marker in _RCLONE_QUOTA_MARKERS)


def _join_rclone_dest(dest: str, filename: str) -> str:
    return f"{dest.rstrip('/')}/{filename}"


def rclone_sync(
    local_path: Path,
    dest: str,
    *,
    max_retries: int = 4,
    quota_wait_sec: int = 65,
    timeout_sec: int = 900,
) -> bool:
    """Copy local_path to rclone dest with 65s/exponential backoff on Drive 403 quota errors."""
    if not local_path.exists() or not rclone_remote_ready(dest):
        return False

    cmd = [
        "rclone",
        "copy",
        str(local_path),
        dest,
        "--retries",
        "3",
        "--low-level-retries",
        "5",
        "--tpslimit",
        "4",
    ]
    for attempt in range(max_retries + 1):
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            stderr = f"rclone copy timed out after {timeout_sec}s"
            returncode = -1
        else:
            stderr = res.stderr.strip()
            returncode = res.returncode

        if returncode == 0:
            print(f"[rclone] Synced {local_path.name} -> {dest}", flush=True)
            return True

        if attempt >= max_retries:
            print(
                f"[rclone] ERROR sync failed for {local_path.name} after {max_retries + 1} attempts: "
                f"{stderr[:280]}",
                flush=True,
            )
            return False

        if _is_rclone_quota_error(stderr):
            wait_s = max(quota_wait_sec, quota_wait_sec * (attempt + 1))
            reason = "Google Drive 403/quota"
        else:
            wait_s = min(120, 15 * (2**attempt))
            reason = "transient error"

        print(
            f"[rclone] Attempt {attempt + 1}/{max_retries + 1} failed for {local_path.name} "
            f"({reason}); retrying in {wait_s}s: {stderr[:180]}",
            flush=True,
        )
        time.sleep(wait_s)

    return False


def rclone_fetch_file(remote_dest: str, filename: str, local_path: Path) -> bool:
    """Download a single cached file from rclone remote if present."""
    if not remote_dest or not rclone_remote_ready(remote_dest):
        return False

    remote_file = _join_rclone_dest(remote_dest, filename)
    probe = subprocess.run(
        ["rclone", "lsf", remote_file],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if probe.returncode != 0 or not probe.stdout.strip():
        return False

    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = local_path.with_suffix(local_path.suffix + ".dl")
    cmd = [
        "rclone",
        "copyto",
        remote_file,
        str(tmp_path),
        "--retries",
        "3",
        "--low-level-retries",
        "5",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=600)
    if res.returncode == 0 and tmp_path.is_file() and tmp_path.stat().st_size > 0:
        tmp_path.replace(local_path)
        print(f"[rclone] Fetched cached {filename} <- {remote_file}", flush=True)
        return True

    tmp_path.unlink(missing_ok=True)
    return False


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
    if not manifest_path.is_file():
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
            samples, sr = sf.read(io.BytesIO(audio_obj["bytes"]), dtype="float32")
        elif audio_obj.get("path") and Path(audio_obj["path"]).is_file():
            samples, sr = sf.read(audio_obj["path"], dtype="float32")
    elif isinstance(audio_obj, (bytes, bytearray)):
        samples, sr = sf.read(io.BytesIO(audio_obj), dtype="float32")
    if samples is None or sr is None:
        return None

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


def _extract_text(row: dict[str, Any]) -> str:
    for key in ("transcription", "text", "sentence", "transcript", "raw_transcription"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def collect_gigaspeech2_tar(
    out_manifest: Path,
    audio_dir: Path,
    max_clips: int,
    hf_token: str | None,
) -> int:
    if max_clips <= 0:
        return 0
    if manifest_is_live(out_manifest):
        existing = count_manifest_rows(out_manifest)
        if existing >= max_clips:
            print(f"[data:gs2_id] Reusing existing manifest ({existing} clips): {out_manifest}", flush=True)
            return existing

    import soundfile as sf
    from huggingface_hub import hf_hub_download

    t0 = time.time()
    print("[data:gs2_id] Downloading data/id/train_refined.tsv via hf_hub_download...", flush=True)
    tsv_path = hf_hub_download(
        repo_id="speechcolab/gigaspeech2",
        filename="data/id/train_refined.tsv",
        repo_type="dataset",
        token=hf_token or None,
    )

    transcripts: dict[str, str] = {}
    with open(tsv_path, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                norm = normalize_id_text(parts[1])
                if norm:
                    transcripts[parts[0].strip()] = norm
    print(f"[data:gs2_id] Loaded {len(transcripts)} refined ID transcripts ({time.time() - t0:.1f}s)", flush=True)

    audio_dir.mkdir(parents=True, exist_ok=True)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    tmp_manifest = out_manifest.with_suffix(".tmp.jsonl")
    kept = 0
    with tmp_manifest.open("w", encoding="utf-8") as fh:
        for shard in range(64):
            if kept >= max_clips:
                break
            shard_name = f"data/id/train/{shard}.tar.gz"
            try:
                tar_path = hf_hub_download(
                    repo_id="speechcolab/gigaspeech2",
                    filename=shard_name,
                    repo_type="dataset",
                    token=hf_token or None,
                )
            except Exception as exc:
                print(f"[data:gs2_id] Stopping at shard {shard}: {exc}", flush=True)
                break
            print(f"[data:gs2_id] Extracting {shard_name} (kept={kept}/{max_clips})...", flush=True)
            with tarfile.open(tar_path, "r:gz") as tf:
                for member in tf:
                    if kept >= max_clips:
                        break
                    if not member.isfile() or not member.name.endswith(".wav"):
                        continue
                    stem = Path(member.name).stem
                    text = transcripts.get(stem)
                    if not text:
                        continue
                    extracted = tf.extractfile(member)
                    if extracted is None:
                        continue
                    raw = extracted.read()
                    wav_path = audio_dir / f"gs2_{kept:07d}.wav"
                    try:
                        info = sf.info(io.BytesIO(raw))
                        if info.samplerate == TARGET_SR and info.channels == 1 and info.subtype == "PCM_16":
                            dur = float(info.frames) / float(info.samplerate)
                            if not (MIN_CLIP_SEC <= dur <= MAX_CLIP_SEC):
                                continue
                            wav_path.write_bytes(raw)
                            dur = round(dur, 4)
                        else:
                            dur = write_pcm16_wav({"bytes": raw}, wav_path)
                            if dur is None:
                                continue
                    except (RuntimeError, OSError, ValueError):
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
                        print(f"[data:gs2_id] {kept}/{max_clips} kept ({time.time() - t0:.1f}s)", flush=True)

    if kept == 0:
        tmp_manifest.unlink(missing_ok=True)
        raise RuntimeError("0 usable GS2 ID clips extracted from speechcolab/gigaspeech2.")
    tmp_manifest.replace(out_manifest)
    print(f"[data:gs2_id] Saved {kept} clips -> {out_manifest} ({time.time() - t0:.1f}s)", flush=True)
    return kept


def collect_fleurs_id_parquet(
    *,
    split: str,
    out_manifest: Path,
    audio_dir: Path,
    max_clips: int,
    hf_token: str | None,
) -> int:
    tag = f"fleurs_id_{split}"
    if max_clips <= 0:
        return 0
    if manifest_is_live(out_manifest):
        existing = count_manifest_rows(out_manifest)
        print(f"[data:{tag}] Reusing existing manifest ({existing} clips): {out_manifest}", flush=True)
        return existing

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    t0 = time.time()
    filename = f"id_id/{split}/0000.parquet"
    print(f"[data:{tag}] Downloading google/fleurs {filename} (refs/convert/parquet)...", flush=True)
    parquet_path = hf_hub_download(
        repo_id="google/fleurs",
        filename=filename,
        repo_type="dataset",
        revision="refs/convert/parquet",
        token=hf_token or None,
    )
    rows = pq.read_table(parquet_path).to_pylist()

    audio_dir.mkdir(parents=True, exist_ok=True)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    tmp_manifest = out_manifest.with_suffix(".tmp.jsonl")
    kept = 0
    with tmp_manifest.open("w", encoding="utf-8") as fh:
        for row in rows:
            if kept >= max_clips:
                break
            text = normalize_id_text(_extract_text(row))
            if not text:
                continue
            wav_path = audio_dir / f"{tag}_{kept:07d}.wav"
            try:
                dur = write_pcm16_wav(row.get("audio"), wav_path)
            except (RuntimeError, OSError, ValueError):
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
        raise RuntimeError(f"0 usable clips extracted for {tag} from google/fleurs ({filename}).")

    tmp_manifest.replace(out_manifest)
    print(f"[data:{tag}] Saved {kept} clips -> {out_manifest} ({time.time() - t0:.1f}s)", flush=True)
    return kept


def _match_librispeech_parquet_files(repo_files: list[str], split_prefix: str) -> list[str]:
    prefix_slash = f"{split_prefix}/"
    prefix_dash = f"{split_prefix}-"
    exact = f"{split_prefix}.parquet"
    matched = [
        fn
        for fn in repo_files
        if fn.endswith(".parquet")
        and (fn.startswith(prefix_slash) or fn.startswith(prefix_dash) or fn == exact)
    ]
    return sorted(matched)


def collect_librispeech_en_parquet(
    *,
    split_prefixes: Sequence[str],
    tag: str,
    out_manifest: Path,
    audio_dir: Path,
    max_clips: int,
    hf_token: str | None,
) -> int:
    """Download LibriSpeech EN Parquet shards across split_prefixes via hf_hub_download + pyarrow + soundfile."""
    if max_clips <= 0:
        return 0
    if manifest_is_live(out_manifest):
        existing = count_manifest_rows(out_manifest)
        if existing >= max_clips:
            print(f"[data:{tag}] Reusing existing manifest ({existing} clips): {out_manifest}", flush=True)
            return existing

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    t0 = time.time()
    api = HfApi(token=hf_token or None)
    repo_id = "openslr/librispeech_asr"

    parquet_files: list[str] = []
    used_revision: str | None = None
    for rev in (None, "refs/convert/parquet"):
        try:
            all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=rev)
            matched: list[str] = []
            for prefix in split_prefixes:
                matched.extend(_match_librispeech_parquet_files(all_files, prefix.strip()))
            if matched:
                parquet_files = matched
                used_revision = rev
                break
        except Exception as exc:
            print(f"[data:{tag}] list_repo_files(revision={rev}) failed: {exc}", flush=True)

    if not parquet_files:
        raise RuntimeError(
            f"No Parquet files matching {list(split_prefixes)} found in {repo_id} "
            "(checked default branch and refs/convert/parquet)."
        )

    print(
        f"[data:{tag}] Found {len(parquet_files)} Parquet shards across {list(split_prefixes)} "
        f"(revision={used_revision or 'main'})",
        flush=True,
    )

    audio_dir.mkdir(parents=True, exist_ok=True)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    tmp_manifest = out_manifest.with_suffix(".tmp.jsonl")
    kept = 0

    with tmp_manifest.open("w", encoding="utf-8") as fh:
        for shard_idx, filename in enumerate(parquet_files):
            if kept >= max_clips:
                break
            print(
                f"[data:{tag}] Downloading shard {shard_idx + 1}/{len(parquet_files)}: "
                f"{filename} (kept={kept}/{max_clips})",
                flush=True,
            )
            parquet_path = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="dataset",
                revision=used_revision,
                token=hf_token or None,
            )
            rows = pq.read_table(parquet_path).to_pylist()
            for row in rows:
                if kept >= max_clips:
                    break
                text = normalize_en_text(str(row.get("text") or ""))
                if not text:
                    continue
                wav_path = audio_dir / f"{tag}_{kept:07d}.wav"
                try:
                    dur = write_pcm16_wav(row.get("audio"), wav_path)
                except (RuntimeError, OSError, ValueError):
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
        raise RuntimeError(f"0 usable clips extracted for {tag} from {repo_id} ({list(split_prefixes)}).")

    tmp_manifest.replace(out_manifest)
    print(f"[data:{tag}] Saved {kept} clips -> {out_manifest} ({time.time() - t0:.1f}s)", flush=True)
    return kept


def _rebind_cached_whisper_manifest(cache_path: Path, gs2_audio_dir: Path) -> int:
    """Rebind cached audio_filepath entries to gs2_audio_dir when reused across work_dir paths."""
    if not cache_path.is_file() or cache_path.stat().st_size == 0:
        return 0
    rows = read_manifest_rows(cache_path)
    if not rows:
        return 0
    rebound: list[dict[str, Any]] = []
    changed = False
    for row in rows:
        orig_path = Path(str(row.get("audio_filepath", "")))
        if orig_path.is_file():
            rebound.append(row)
            continue
        candidate = gs2_audio_dir / orig_path.name
        if candidate.is_file():
            updated = dict(row)
            updated["audio_filepath"] = str(candidate.resolve())
            rebound.append(updated)
            changed = True
    if not rebound:
        return 0
    if changed or len(rebound) != len(rows):
        tmp_path = cache_path.with_suffix(".rebound.jsonl")
        with tmp_path.open("w", encoding="utf-8") as fh:
            for row in rebound:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        tmp_path.replace(cache_path)
    return len(rebound)


def pseudo_label_gs2_with_whisper(
    *,
    raw_gs2_manifest: Path,
    gs2_audio_dir: Path,
    out_manifest: Path,
    whisper_model_name: str,
    whisper_batch_size: int,
    gdrive_dest: str,
) -> tuple[Path, WhisperFilterStats]:
    """Pseudo-label GS2 ID clips with faster-whisper-large-v3-turbo and filter noisy transcripts."""
    if _rebind_cached_whisper_manifest(out_manifest, gs2_audio_dir) > 0:
        kept = count_manifest_rows(out_manifest)
        print(f"[whisper] Reusing local cached pseudo-labeled manifest ({kept} clips): {out_manifest}", flush=True)
        return out_manifest, WhisperFilterStats(total=kept, kept=kept, source="cache_local")

    if gdrive_dest and rclone_fetch_file(gdrive_dest, out_manifest.name, out_manifest):
        kept = _rebind_cached_whisper_manifest(out_manifest, gs2_audio_dir)
        if kept > 0:
            print(f"[whisper] Reusing Google Drive cached manifest ({kept} clips): {out_manifest}", flush=True)
            return out_manifest, WhisperFilterStats(total=kept, kept=kept, source="cache_gdrive")
        print("[whisper] Downloaded Drive cache did not match local GS2 wavs; regenerating.", flush=True)
        out_manifest.unlink(missing_ok=True)

    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import soundfile as sf
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    raw_rows = read_manifest_rows(raw_gs2_manifest)
    if not raw_rows:
        raise RuntimeError(f"Raw GS2 manifest is empty: {raw_gs2_manifest}")
    raw_rows.sort(key=lambda r: float(r.get("duration", 0.0)))

    hf_model_id = (
        "openai/whisper-large-v3-turbo"
        if whisper_model_name in ("turbo", "large-v3-turbo")
        else whisper_model_name
    )
    t0 = time.time()
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    dtype = torch.float16 if use_cuda else torch.float32
    bs = max(1, whisper_batch_size)
    print(
        f"[whisper] Loading {hf_model_id} (transformers, device={device}, dtype={dtype}, "
        f"batch_size={bs}) for {len(raw_rows)} GS2 clips...",
        flush=True,
    )

    processor = AutoProcessor.from_pretrained(hf_model_id)
    whisper_model = AutoModelForSpeechSeq2Seq.from_pretrained(
        hf_model_id,
        dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    ).to(device)
    whisper_model.eval()

    stats = WhisperFilterStats(total=len(raw_rows), source=hf_model_id)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    tmp_manifest = out_manifest.with_suffix(".tmp.jsonl")

    def _read_wav(path: str) -> np.ndarray | None:
        try:
            audio, sr = sf.read(path, dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            return audio if sr == TARGET_SR and audio.size > 0 else None
        except (OSError, RuntimeError, ValueError):
            return None

    err_logged = 0
    try:
        with tmp_manifest.open("w", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=8) as pool:
            for start in range(0, len(raw_rows), bs):
                batch = raw_rows[start : start + bs]
                valid_items: list[tuple[dict[str, Any], float]] = []
                for row in batch:
                    dur = float(row.get("duration", 0.0))
                    if dur < MIN_CLIP_SEC or dur > MAX_CLIP_SEC:
                        stats.dropped_duration += 1
                    else:
                        valid_items.append((row, dur))

                if valid_items:
                    audios_raw = list(pool.map(_read_wav, [str(r["audio_filepath"]) for r, _ in valid_items]))
                    ready = [(r, d, a) for (r, d), a in zip(valid_items, audios_raw) if a is not None]
                    stats.dropped_error += len(valid_items) - len(ready)
                    if ready:
                        try:
                            feats = processor(
                                [a for _, _, a in ready],
                                sampling_rate=TARGET_SR,
                                return_tensors="pt",
                            )
                            in_feats = feats.input_features.to(device=device, dtype=dtype)
                            with torch.inference_mode():
                                pred_ids = whisper_model.generate(
                                    in_feats,
                                    language="indonesian",
                                    task="transcribe",
                                    max_new_tokens=128,
                                    num_beams=1,
                                    do_sample=False,
                                )
                            hyps = processor.batch_decode(pred_ids, skip_special_tokens=True)
                        except Exception as exc:
                            if err_logged < 5:
                                print(f"[whisper] Batch error at {start}: {exc}", flush=True)
                                err_logged += 1
                            stats.dropped_error += len(ready)
                            hyps = []

                        for (row, dur, _), raw_hyp in zip(ready, hyps):
                            norm_text, drop_reason = filter_whisper_transcript(raw_hyp, dur)
                            if drop_reason == "duration":
                                stats.dropped_duration += 1
                            elif drop_reason == "empty_or_short":
                                stats.dropped_empty_or_short += 1
                            elif drop_reason == "chars_per_sec":
                                stats.dropped_chars_per_sec += 1
                            elif drop_reason == "repetition":
                                stats.dropped_repetition += 1
                            else:
                                fh.write(
                                    json.dumps(
                                        {"audio_filepath": str(row["audio_filepath"]), "duration": dur, "text": norm_text},
                                        ensure_ascii=False,
                                    )
                                    + "\n"
                                )
                                stats.kept += 1

                done = min(start + len(batch), len(raw_rows))
                if done >= bs and done < bs * 2 and stats.kept == 0:
                    raise RuntimeError("Whisper pseudo-labeling failed on the first batch (0 kept); aborting early.")
                if done % 2000 < len(batch) or done == len(raw_rows):
                    elapsed = max(1e-3, time.time() - t0)
                    rate = done / elapsed
                    dropped = done - stats.kept
                    print(
                        f"[whisper] {done}/{len(raw_rows)} | kept={stats.kept} dropped={dropped} "
                        f"| {rate:.1f} clips/s | elapsed={elapsed:.1f}s",
                        flush=True,
                    )
    finally:
        del processor
        del whisper_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    stats.elapsed_sec = round(time.time() - t0, 1)
    if stats.kept == 0:
        tmp_manifest.unlink(missing_ok=True)
        raise RuntimeError("Whisper pseudo-labeling produced 0 valid clips after quality filtering.")

    tmp_manifest.replace(out_manifest)
    total_dropped = stats.total - stats.kept
    print(
        f"[whisper] Finished in {stats.elapsed_sec:.1f}s | kept={stats.kept}/{stats.total} "
        f"| dropped={total_dropped} (duration={stats.dropped_duration}, "
        f"empty_or_short={stats.dropped_empty_or_short}, "
        f"chars_per_sec={stats.dropped_chars_per_sec}, "
        f"repetition={stats.dropped_repetition}, error={stats.dropped_error}) "
        f"-> {out_manifest}",
        flush=True,
    )

    if gdrive_dest:
        rclone_sync(out_manifest, gdrive_dest)

    return out_manifest, stats


def build_bucketed_manifest(
    rows: list[dict[str, Any]],
    out_manifest: Path,
    *,
    bucket_size: int = 256,
    seed: int = 42,
) -> int:
    """Sort rows by duration, partition into fixed-size buckets, and shuffle bucket order."""
    valid_rows = [
        r
        for r in rows
        if r.get("audio_filepath")
        and r.get("text")
        and MIN_CLIP_SEC <= float(r.get("duration", 0.0)) <= MAX_CLIP_SEC
    ]
    valid_rows.sort(key=lambda r: float(r["duration"]))

    buckets: list[list[dict[str, Any]]] = [
        valid_rows[i : i + bucket_size] for i in range(0, len(valid_rows), bucket_size)
    ]
    rng = random.Random(seed)
    for bucket in buckets:
        rng.shuffle(bucket)
    rng.shuffle(buckets)

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    tmp_manifest = out_manifest.with_suffix(".tmp.json")
    total = 0
    with tmp_manifest.open("w", encoding="utf-8") as fh:
        for bucket in buckets:
            for row in bucket:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                total += 1
    tmp_manifest.replace(out_manifest)
    print(
        f"[manifest] Wrote {total} duration-bucketed rows ({len(buckets)} buckets of {bucket_size}) "
        f"-> {out_manifest}",
        flush=True,
    )
    return total


def prepare_bilingual_v2_manifests(
    *,
    work_dir: Path,
    max_gs2: int,
    fleurs_upsample: int,
    max_en: int,
    en_splits: Sequence[str],
    max_val_en: int,
    bucket_size: int,
    whisper_relabel: bool,
    whisper_model: str,
    whisper_batch_size: int,
    gdrive_dest: str,
    hf_token: str | None,
    seed: int,
) -> dict[str, Any]:
    manifests_dir = work_dir / "manifests"
    audio_dir = work_dir / "audio"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    raw_gs2_manifest = manifests_dir / "gs2_id_raw.jsonl"
    gs2_audio_dir = audio_dir / "gs2_id"
    collect_gigaspeech2_tar(
        out_manifest=raw_gs2_manifest,
        audio_dir=gs2_audio_dir,
        max_clips=max_gs2,
        hf_token=hf_token,
    )

    whisper_manifest = manifests_dir / WHISPER_CACHE_FILENAME
    if whisper_relabel:
        gs2_active_manifest, whisper_stats = pseudo_label_gs2_with_whisper(
            raw_gs2_manifest=raw_gs2_manifest,
            gs2_audio_dir=gs2_audio_dir,
            out_manifest=whisper_manifest,
            whisper_model_name=whisper_model,
            whisper_batch_size=whisper_batch_size,
            gdrive_dest=gdrive_dest,
        )
    else:
        gs2_active_manifest = raw_gs2_manifest
        raw_count = count_manifest_rows(raw_gs2_manifest)
        whisper_stats = WhisperFilterStats(total=raw_count, kept=raw_count, source="disabled_raw_gs2")
        print(f"[whisper] Disabled (--no-whisper-relabel); using raw GS2 ({raw_count} clips).", flush=True)

    fleurs_train_manifest = manifests_dir / "fleurs_id_train.jsonl"
    val_id_manifest = manifests_dir / "val_id_manifest.json"
    collect_fleurs_id_parquet(
        split="train",
        out_manifest=fleurs_train_manifest,
        audio_dir=audio_dir / "fleurs_id_train",
        max_clips=5000,
        hf_token=hf_token,
    )
    collect_fleurs_id_parquet(
        split="validation",
        out_manifest=val_id_manifest,
        audio_dir=audio_dir / "fleurs_id_val",
        max_clips=5000,
        hf_token=hf_token,
    )

    en_train_manifest = manifests_dir / "librispeech_en_train.jsonl"
    val_en_manifest = manifests_dir / "val_en_manifest.json"
    collect_librispeech_en_parquet(
        split_prefixes=en_splits,
        tag="librispeech_en_train",
        out_manifest=en_train_manifest,
        audio_dir=audio_dir / "librispeech_en_train",
        max_clips=max_en,
        hf_token=hf_token,
    )
    collect_librispeech_en_parquet(
        split_prefixes=("clean/validation",),
        tag="librispeech_en_val",
        out_manifest=val_en_manifest,
        audio_dir=audio_dir / "librispeech_en_val",
        max_clips=max_val_en,
        hf_token=hf_token,
    )

    gs2_rows = read_manifest_rows(gs2_active_manifest, limit=max_gs2)
    fleurs_rows = read_manifest_rows(fleurs_train_manifest)
    en_rows = read_manifest_rows(en_train_manifest, limit=max_en)

    combined_train = list(gs2_rows)
    for _ in range(max(0, fleurs_upsample)):
        combined_train.extend(fleurs_rows)
    combined_train.extend(en_rows)

    train_bilingual_manifest = manifests_dir / "train_bilingual_v2_manifest.json"
    train_total = build_bucketed_manifest(
        combined_train,
        train_bilingual_manifest,
        bucket_size=bucket_size,
        seed=seed,
    )

    val_id_rows = read_manifest_rows(val_id_manifest)
    val_en_rows = read_manifest_rows(val_en_manifest)
    val_bilingual_manifest = manifests_dir / "val_bilingual_v2_manifest.json"
    tmp_val = val_bilingual_manifest.with_suffix(".tmp.json")
    with tmp_val.open("w", encoding="utf-8") as fh:
        for row in val_id_rows + val_en_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_val.replace(val_bilingual_manifest)

    counts = {
        "gs2_id_clean": len(gs2_rows),
        "fleurs_id_train_base": len(fleurs_rows),
        "fleurs_id_train_upsampled": len(fleurs_rows) * max(0, fleurs_upsample),
        "librispeech_en_train": len(en_rows),
        "train_bilingual_total": train_total,
        "val_id": len(val_id_rows),
        "val_en": len(val_en_rows),
        "val_bilingual_total": len(val_id_rows) + len(val_en_rows),
    }
    print(f"[manifest] Bilingual v2 dataset summary: {json.dumps(counts)}", flush=True)
    return {
        "gs2_whisper_manifest": whisper_manifest if whisper_relabel else None,
        "train_manifest": train_bilingual_manifest,
        "val_bilingual_manifest": val_bilingual_manifest,
        "val_id_manifest": val_id_manifest,
        "val_en_manifest": val_en_manifest,
        "counts": counts,
        "whisper_stats": asdict(whisper_stats),
    }


def build_bpe_tokenizer(train_manifest: Path, tok_dir: Path, vocab_size: int = 1024) -> Path:
    import sentencepiece as spm

    tok_dir.mkdir(parents=True, exist_ok=True)
    model_file = tok_dir / "tokenizer.model"
    vocab_file = tok_dir / "tokenizer.vocab"
    vocab_txt = tok_dir / "vocab.txt"

    if model_file.is_file() and vocab_file.is_file() and vocab_txt.is_file():
        print(f"[tokenizer] Reusing existing BPE tokenizer in {tok_dir}", flush=True)
        return tok_dir

    corpus_path = tok_dir / "corpus.txt"
    with train_manifest.open("r", encoding="utf-8") as fin, corpus_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            txt = json.loads(line)["text"].strip()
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
        normalization_rule_name="nmt_nfkc_cf",
    )

    pieces: list[str] = []
    with vocab_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            pieces.append(line.split("\t", 1)[0])
    vocab_txt.write_text("\n".join(pieces) + "\n", encoding="utf-8")
    print(f"[tokenizer] Trained fresh SentencePiece BPE ({len(pieces)} pieces) -> {tok_dir}", flush=True)
    return tok_dir


def assert_tstt_ctc_compatible(model_cfg: Any) -> None:
    from omegaconf import OmegaConf

    cfg = OmegaConf.to_container(model_cfg, resolve=True)
    pre = cfg.get("preprocessor") or {}
    enc = cfg.get("encoder") or {}

    optional_defaults: dict[str, Any] = {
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
            raise AssertionError(
                f"tstt preprocessor mismatch for '{key}': expected {expected!r}, got {actual!r}"
            )

    for key, expected in REQUIRED_ENCODER_CFG.items():
        actual = enc.get(key, optional_defaults.get(key))
        if actual is None and key in optional_defaults:
            actual = optional_defaults[key]
        if actual != expected:
            raise AssertionError(
                f"tstt encoder mismatch for '{key}': expected {expected!r}, got {actual!r}"
            )

    aux_ctc = cfg.get("aux_ctc")
    if not isinstance(aux_ctc, dict):
        raise AssertionError("tstt CTC export requires 'aux_ctc' in hybrid model config")
    aux_ctc_vocab = list((aux_ctc.get("decoder") or {}).get("vocabulary") or [])
    if not aux_ctc_vocab:
        raise AssertionError("tstt CTC export requires non-empty aux_ctc.decoder.vocabulary")


def average_checkpoint_state_dicts(ckpt_paths: Sequence[Path]) -> dict[str, Any]:
    """Uniformly average floating-point tensors across Lightning .ckpt state_dicts."""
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


def _collect_top_k_checkpoints(checkpoint_cb: Any, ckpt_dir: Path, top_k: int = 3) -> list[Path]:
    best_k = getattr(checkpoint_cb, "best_k_models", None) or {}
    if best_k:
        ordered = sorted(best_k.items(), key=lambda kv: float(kv[1]))
        paths = [Path(p) for p, _ in ordered if Path(p).is_file()]
        if paths:
            return paths[:top_k]

    candidates = sorted(
        (p for p in ckpt_dir.glob("*.ckpt") if p.name != "last.ckpt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[:top_k]
    last_ckpt = ckpt_dir / "last.ckpt"
    return [last_ckpt] if last_ckpt.is_file() else []


def train_and_soup_bilingual_v2(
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
    ctc_loss_weight: float,
    val_check_interval: float,
    gdrive_dest: str,
    init_nemo: Path | None = None,
) -> tuple[Path, list[str]]:
    import lightning.pytorch as pl
    import torch
    from lightning.pytorch.callbacks import Callback, ModelCheckpoint
    from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel
    from omegaconf import OmegaConf, open_dict

    class RcloneSyncCallback(Callback):
        def __init__(self, dest: str) -> None:
            self.dest = dest
            self._last_synced_best = ""

        def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
            if not self.dest or trainer.sanity_checking:
                return
            ckpt_cb = trainer.checkpoint_callback
            best_path = getattr(ckpt_cb, "best_model_path", "") if ckpt_cb is not None else ""
            if best_path and best_path != self._last_synced_best:
                best_file = Path(best_path)
                if best_file.is_file() and rclone_sync(best_file, self.dest):
                    self._last_synced_best = best_path

    if init_nemo is not None and init_nemo.is_file():
        print(f"[train] Restoring weights + tokenizer from {init_nemo}...", flush=True)
        model = EncDecHybridRNNTCTCBPEModel.restore_from(str(init_nemo), map_location="cpu")
    else:
        tok_dir = build_bpe_tokenizer(
            train_manifest,
            work_dir / f"tokenizer_bilingual_v2_bpe_{vocab_size}",
            vocab_size=vocab_size,
        )
        print(f"[train] Loading base model {BASE_MODEL_NAME}...", flush=True)
        model = EncDecHybridRNNTCTCBPEModel.from_pretrained(model_name=BASE_MODEL_NAME)
        model.change_vocabulary(new_tokenizer_dir=str(tok_dir), new_tokenizer_type="bpe")
    assert_tstt_ctc_compatible(model.cfg)

    with open_dict(model.cfg):
        if getattr(model.cfg, "aux_ctc", None) is not None:
            model.cfg.aux_ctc.ctc_loss_weight = float(ctc_loss_weight)

        if "spec_augment" in model.cfg and model.cfg.spec_augment is not None:
            model.cfg.spec_augment.freq_masks = 2
            model.cfg.spec_augment.freq_width = 27
            model.cfg.spec_augment.time_masks = 10
            model.cfg.spec_augment.time_width = 0.05
        else:
            model.cfg.spec_augment = OmegaConf.create(
                {
                    "_target_": "nemo.collections.asr.modules.SpectrogramAugmentation",
                    "freq_masks": 2,
                    "freq_width": 27,
                    "time_masks": 10,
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
        # Duration-bucketed manifest relies on contiguous reads to minimize zero-padding.
        model.cfg.train_ds.shuffle = False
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

    # Re-instantiate live SpecAugment module because NeMo constructs it inside from_pretrained.
    if hasattr(model, "spec_augmentation") and getattr(model.cfg, "spec_augment", None) is not None:
        from hydra.utils import instantiate

        model.spec_augmentation = instantiate(model.cfg.spec_augment)

    # NeMo caches ctc_loss_weight on the model instance at init time.
    if hasattr(model, "ctc_loss_weight"):
        model.ctc_loss_weight = float(ctc_loss_weight)

    print(
        f"[train] Fresh BPE vocab={vocab_size} | SpecAugment(freq=2x27, time=10x0.05) "
        f"| ctc_loss_weight={ctc_loss_weight} | lr={lr} -> {min_lr} | warmup={warmup_steps} "
        f"| epochs={max_epochs}",
        flush=True,
    )

    model.setup_training_data(model.cfg.train_ds)
    model.setup_validation_data(model.cfg.validation_ds)
    model.setup_optimization(model.cfg.optim)

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_cb = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        filename=f"{MODEL_NAME}-{{epoch:02d}}-{{val_loss:.4f}}",
        monitor="epoch",
        mode="max",
        save_top_k=3,
        save_last=True,
    )
    callbacks: list[Callback] = [checkpoint_cb]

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

    top_ckpts = _collect_top_k_checkpoints(checkpoint_cb, ckpt_dir, top_k=3)
    soup_names = [p.name for p in top_ckpts]
    model_soup = model.cpu()
    if top_ckpts:
        print(f"[soup] Averaging top-{len(top_ckpts)} checkpoints into in-memory model: {soup_names}", flush=True)
        souped_sd = average_checkpoint_state_dicts(top_ckpts)
        model_soup.load_state_dict(souped_sd, strict=True)
        del souped_sd
    else:
        print("[soup] WARNING no saved checkpoints found; exporting final in-memory model.", flush=True)

    assert_tstt_ctc_compatible(model_soup.cfg)
    nemo_soup_path = out_dir / f"{MODEL_NAME}-soup.nemo"
    model_soup.save_to(str(nemo_soup_path))
    print(f"[soup] Saved souped NeMo model -> {nemo_soup_path}", flush=True)

    del model, model_soup
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return nemo_soup_path, soup_names


def _locate_tstt_binary(tstt_dir: Path) -> Path | None:
    for candidate in (tstt_dir / "tstt", tstt_dir / "build" / "tstt"):
        if candidate.is_file():
            return candidate
    return None


def convert_to_tstt_ctc(
    nemo_path: Path,
    out_dir: Path,
    tstt_dir: Path,
) -> ExportArtifacts:
    if not (tstt_dir / "Makefile").is_file():
        subprocess.run(["git", "clone", "--depth", "1", TSTT_REPO_URL, str(tstt_dir)], check=True)

    extracted_dir = out_dir / "extracted_nemo"
    if extracted_dir.exists():
        shutil.rmtree(extracted_dir)
    extracted_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(nemo_path, "r:*") as tar:
        tar.extractall(path=extracted_dir)

    q8_path = out_dir / f"{MODEL_NAME}.q8.tstt"
    q8rs_path = out_dir / f"{MODEL_NAME}.q8rs.tstt"
    q4_path: Path | None = out_dir / f"{MODEL_NAME}.q4.tstt"

    subprocess.run(
        [
            sys.executable,
            str(tstt_dir / "tools" / "convert.py"),
            str(extracted_dir),
            str(q8_path),
            "--quant",
            "q8",
            "--fold-ln",
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(tstt_dir / "tools" / "add_rowsums.py"),
            str(q8_path),
            str(q8rs_path),
        ],
        check=True,
    )

    try:
        subprocess.run(
            [
                sys.executable,
                str(tstt_dir / "tools" / "convert.py"),
                str(extracted_dir),
                str(q4_path),
                "--quant",
                "q4",
                "--fold-ln",
            ],
            check=True,
        )
    except Exception as exc:
        print(f"[tstt] WARNING q4 conversion failed (continuing with q8rs): {exc}", flush=True)
        if q4_path is not None and q4_path.exists():
            q4_path.unlink(missing_ok=True)
        q4_path = None

    q4_summary = f", q4={q4_path.stat().st_size / 1e6:.2f} MB" if q4_path and q4_path.is_file() else ", q4=skipped"
    print(
        f"[tstt] Converted CTC-only q8={q8_path.stat().st_size / 1e6:.2f} MB, "
        f"q8rs={q8rs_path.stat().st_size / 1e6:.2f} MB{q4_summary}",
        flush=True,
    )

    tstt_bin = _locate_tstt_binary(tstt_dir)
    if tstt_bin is None:
        try:
            subprocess.run(["make", "-j"], cwd=str(tstt_dir), check=True)
            tstt_bin = _locate_tstt_binary(tstt_dir)
        except Exception as exc:
            print(f"[tstt] WARNING failed to build tstt CLI binary: {exc}", flush=True)
            tstt_bin = None
    if tstt_bin is None:
        print(f"[tstt] WARNING tstt binary not found under {tstt_dir} or {tstt_dir / 'build'}", flush=True)

    return ExportArtifacts(tstt_bin=tstt_bin, q8_path=q8_path, q8rs_path=q8rs_path, q4_path=q4_path)


def benchmark_tstt_manifest(
    tstt_bin: Path,
    model_path: Path,
    manifest_path: Path,
    normalizer: Callable[[str], str],
    threads: int = 4,
    chunk_size: int = 128,
) -> dict[str, Any]:
    if not manifest_path.is_file():
        return {"clips": 0, "error": f"missing manifest: {manifest_path}"}

    rows = read_manifest_rows(manifest_path)
    if not rows:
        return {"clips": 0, "error": "empty manifest"}

    refs: list[str] = []
    hyps: list[str] = []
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
            refs.append(normalizer(row["text"]))
            hyps.append(normalizer(hyp_raw))

    metrics = compute_wer_cer(refs, hyps)
    rtf = (total_compute_s / total_audio_s) if total_audio_s > 0 else 0.0
    samples = [{"ref": r, "hyp": h} for r, h in zip(refs[:5], hyps[:5])]
    return {
        "clips": len(rows),
        "audio_sec": round(total_audio_s, 3),
        "compute_sec": round(total_compute_s, 4),
        "rtf": round(rtf, 5),
        "realtime_x": round(1.0 / rtf, 1) if rtf > 0 else 0.0,
        "wer": round(metrics["wer"], 4),
        "cer": round(metrics["cer"], 4),
        "samples": samples,
    }


def evaluate_quantized_model(
    *,
    tstt_bin: Path | None,
    model_path: Path | None,
    val_id_manifest: Path,
    val_en_manifest: Path,
    threads: int,
    label: str,
) -> dict[str, Any]:
    if tstt_bin is None or not tstt_bin.is_file():
        return {
            "fleurs_id": {"clips": 0, "error": "tstt binary unavailable"},
            "librispeech_en": {"clips": 0, "error": "tstt binary unavailable"},
        }
    if model_path is None or not model_path.is_file():
        return {
            "fleurs_id": {"clips": 0, "error": f"{label} model unavailable"},
            "librispeech_en": {"clips": 0, "error": f"{label} model unavailable"},
        }

    try:
        eval_id = benchmark_tstt_manifest(
            tstt_bin,
            model_path,
            val_id_manifest,
            normalize_id_text,
            threads=threads,
        )
    except Exception as exc:
        print(f"[eval:{label}] WARNING FLEURS ID benchmark failed: {exc}", flush=True)
        eval_id = {"clips": 0, "error": str(exc)}

    try:
        eval_en = benchmark_tstt_manifest(
            tstt_bin,
            model_path,
            val_en_manifest,
            normalize_en_text,
            threads=threads,
        )
    except Exception as exc:
        print(f"[eval:{label}] WARNING LibriSpeech EN benchmark failed: {exc}", flush=True)
        eval_en = {"clips": 0, "error": str(exc)}

    return {"fleurs_id": eval_id, "librispeech_en": eval_en}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Tier 2 Bilingual v2 training on Colab L4/A100 with Whisper Large v3 Turbo "
            "pseudo-labeling, fresh 1024-BPE tokenizer, top-3 checkpoint soup, CTC-only "
            ".q8rs.tstt / .q4.tstt export, and dual FLEURS ID + LibriSpeech EN evaluation"
        )
    )
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--tstt-dir", type=Path, default=Path("/content/tstt"))
    p.add_argument("--init-nemo", type=Path, default=None, help="Optional .nemo checkpoint to continue fine-tuning from.")
    p.add_argument(
        "--whisper-relabel",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pseudo-label GS2 ID clips with faster-whisper-large-v3-turbo (default: True)",
    )
    p.add_argument("--whisper-model", type=str, default=DEFAULT_WHISPER_MODEL)
    p.add_argument("--whisper-batch-size", type=int, default=32)
    p.add_argument("--max-gs2", type=int, default=200000)
    p.add_argument("--max-en", type=int, default=35000)
    p.add_argument(
        "--en-splits",
        type=str,
        default=",".join(DEFAULT_EN_SPLITS),
        help="Comma-separated LibriSpeech EN Parquet split prefixes to fill --max-en",
    )
    p.add_argument("--fleurs-upsample", type=int, default=4)
    p.add_argument("--max-val-en", type=int, default=200)
    p.add_argument("--vocab-size", type=int, default=1024)
    p.add_argument("--bucket-size", type=int, default=256)
    p.add_argument("--epochs", "--max-epochs", dest="epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=1500)
    p.add_argument("--ctc-loss-weight", type=float, default=0.5)
    p.add_argument("--val-check-interval", type=float, default=1.0)
    p.add_argument("--tstt-threads", type=int, default=4)
    p.add_argument("--gdrive-dest", type=str, default=DEFAULT_GDRIVE_DEST)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast 1-epoch end-to-end dry run (64 GS2 + 32 EN clips, soup, CTC-only .tstt)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.time()

    if args.smoke_test:
        args.max_gs2 = min(args.max_gs2, 64)
        args.fleurs_upsample = 1
        args.max_en = min(args.max_en, 32)
        args.max_val_en = min(args.max_val_en, 20)
        args.bucket_size = min(args.bucket_size, 16)
        args.whisper_batch_size = min(args.whisper_batch_size, 8)
        args.epochs = 1
        args.warmup_steps = 5
        args.val_check_interval = 1.0

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        tok_cache = Path("/root/.cache/huggingface/token")
        if tok_cache.is_file():
            hf_token = tok_cache.read_text(encoding="utf-8").strip()

    gpu = detect_gpu_profile()
    en_splits = tuple(s.strip() for s in args.en_splits.split(",") if s.strip())
    print(
        f"[init] {MODEL_NAME} | GPU={gpu.name} ({gpu.tier}, {gpu.vram_mib} MiB) | "
        f"batch={gpu.batch_size} grad_accum={gpu.grad_accum} (eff={gpu.batch_size * gpu.grad_accum}) "
        f"precision={gpu.precision} whisper_relabel={args.whisper_relabel} smoke={args.smoke_test}",
        flush=True,
    )

    prep = prepare_bilingual_v2_manifests(
        work_dir=args.work_dir,
        max_gs2=args.max_gs2,
        fleurs_upsample=args.fleurs_upsample,
        max_en=args.max_en,
        en_splits=en_splits,
        max_val_en=args.max_val_en,
        bucket_size=args.bucket_size,
        whisper_relabel=args.whisper_relabel,
        whisper_model=args.whisper_model,
        whisper_batch_size=args.whisper_batch_size,
        gdrive_dest=args.gdrive_dest,
        hf_token=hf_token or None,
        seed=args.seed,
    )

    nemo_soup_path, soup_ckpts = train_and_soup_bilingual_v2(
        work_dir=args.work_dir,
        train_manifest=prep["train_manifest"],
        val_manifest=prep["val_bilingual_manifest"],
        out_dir=args.out_dir,
        gpu=gpu,
        vocab_size=args.vocab_size,
        max_epochs=args.epochs,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        ctc_loss_weight=args.ctc_loss_weight,
        val_check_interval=args.val_check_interval,
        gdrive_dest=args.gdrive_dest,
        init_nemo=args.init_nemo,
    )

    exports = convert_to_tstt_ctc(nemo_soup_path, args.out_dir, args.tstt_dir)

    eval_q8rs = evaluate_quantized_model(
        tstt_bin=exports.tstt_bin,
        model_path=exports.q8rs_path,
        val_id_manifest=prep["val_id_manifest"],
        val_en_manifest=prep["val_en_manifest"],
        threads=args.tstt_threads,
        label="q8rs",
    )
    eval_q4 = evaluate_quantized_model(
        tstt_bin=exports.tstt_bin,
        model_path=exports.q4_path,
        val_id_manifest=prep["val_id_manifest"],
        val_en_manifest=prep["val_en_manifest"],
        threads=args.tstt_threads,
        label="q4",
    )

    report = {
        "model": MODEL_NAME,
        "base_model": BASE_MODEL_NAME,
        "whisper_relabel": args.whisper_relabel,
        "whisper_model": args.whisper_model if args.whisper_relabel else None,
        "whisper_stats": prep["whisper_stats"],
        "soup_checkpoints": soup_ckpts,
        "ctc_loss_weight": args.ctc_loss_weight,
        "epochs": args.epochs,
        "lr": args.lr,
        "warmup_steps": args.warmup_steps,
        "smoke_test": args.smoke_test,
        "gpu": asdict(gpu),
        "dataset_counts": prep["counts"],
        "artifacts": {
            "nemo_soup_bytes": nemo_soup_path.stat().st_size,
            "q8_tstt_bytes": exports.q8_path.stat().st_size,
            "q8rs_tstt_bytes": exports.q8rs_path.stat().st_size,
            "q4_tstt_bytes": exports.q4_path.stat().st_size
            if exports.q4_path is not None and exports.q4_path.is_file()
            else None,
        },
        "eval_q8rs": eval_q8rs,
        "eval_q4": eval_q4,
        "elapsed_sec": round(time.time() - t_start, 1),
    }

    report_path = args.out_dir / "eval_report_v2.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[eval] Wrote report -> {report_path}", flush=True)
    print(json.dumps({"eval_q8rs": eval_q8rs, "eval_q4": eval_q4}, indent=2), flush=True)

    artifacts_to_sync: list[Path] = [exports.q8rs_path]
    if exports.q4_path is not None and exports.q4_path.is_file():
        artifacts_to_sync.append(exports.q4_path)
    artifacts_to_sync.append(report_path)
    if prep["gs2_whisper_manifest"] is not None and Path(prep["gs2_whisper_manifest"]).is_file():
        artifacts_to_sync.append(Path(prep["gs2_whisper_manifest"]))
    artifacts_to_sync.append(nemo_soup_path)

    for artifact in artifacts_to_sync:
        rclone_sync(artifact, args.gdrive_dest)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
