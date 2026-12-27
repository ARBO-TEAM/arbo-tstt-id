#!/usr/bin/env python3
"""Colab autonomous continuation training (pure CTC) for arbo-tstt-id-en-accurate-v2.

Resumes from the 114M bilingual ID+EN FastConformer Hybrid TDT/CTC checkpoint
(preserving its exact 1024-BPE vocabulary, encoder, and ctc_decoder weights),
trains pure CTC loss on unseen GigaSpeech 2 ID clips + Common Voice 13 ID +
FLEURS ID/MS + LibriSpeech EN, averages the top-2 lowest val_wer checkpoints
on CPU, exports CTC-only .q8.tstt / .q8rs.tstt / .q4.tstt + .nemo, benchmarks
baseline vs after on FLEURS ID and LibriSpeech EN, and syncs artifacts via rclone.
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
import types
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

TARGET_SR = 16000
MIN_CLIP_SEC = 0.5
MAX_CLIP_SEC = 16.0
MAX_ID_INT = 999_999_999
MIN_TEXT_CHARS = 1

MODEL_NAME = "arbo-tstt-id-en-accurate-v2"
TSTT_REPO_URL = "https://github.com/spelabs-ai/tstt"
DEFAULT_WORK_DIR = Path("/content/arbo-bi-acc-v2-work")
DEFAULT_OUT_DIR = Path("/content/arbo-bi-acc-v2-out")
DEFAULT_TSTT_DIR = Path("/content/tstt")
DEFAULT_GDRIVE_DEST = "gdrive:arbo-tstt-id-en-accurate-v2/"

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
_CKPT_WER_RE = re.compile(r"val_wer=([0-9]+(?:\.[0-9]+)?)")

_RCLONE_QUOTA_MARKERS = (
    "403",
    "userratelimitexceeded",
    "ratelimitexceeded",
    "quota",
    "too many requests",
    "429",
)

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


def normalize_id_text(text: str) -> str:
    """Normalize Indonesian transcript to lowercase [a-z' ] with expanded number words."""
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", text).lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    s = _ID_THOUSANDS_RE.sub(_replace_id_thousands, s)
    s = _INT_TOKEN_RE.sub(_replace_id_int, s)
    s = _ID_ALLOWED_RE.sub(" ", s)
    s = _EDGE_APOS_RE.sub(" ", s)
    s = _SPACE_RE.sub(" ", s).strip()
    return s


def normalize_en_text(text: str) -> str:
    """Normalize English transcript to lowercase [a-z' ] matching the baseline BPE alphabet."""
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", text).lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    s = _EN_ALLOWED_RE.sub(" ", s)
    s = _EDGE_APOS_RE.sub(" ", s)
    s = _SPACE_RE.sub(" ", s).strip()
    return s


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


def detect_gpu_profile() -> GpuProfile:
    import torch

    if not torch.cuda.is_available():
        return GpuProfile("CPU", "cpu", 0, 4, 1, "32-true", 0)

    props = torch.cuda.get_device_properties(0)
    vram_mib = int(props.total_memory // (1024 * 1024))
    name = props.name

    if vram_mib >= 35000:
        return GpuProfile("A100", name, vram_mib, 48, 2, "bf16-mixed", 8)
    if vram_mib >= 20000:
        return GpuProfile("L4/G4", name, vram_mib, 32, 2, "bf16-mixed", 6)
    if vram_mib >= 14000:
        # Lightning 2.x uses "16-mixed" for FP16 mixed precision.
        return GpuProfile("T4", name, vram_mib, 16, 4, "16-mixed", 4)
    return GpuProfile("CPU", name, vram_mib, 4, 1, "32-true", 0)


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


def rclone_sync(
    local_path: Path,
    dest: str,
    *,
    max_retries: int = 4,
    quota_wait_sec: int = 65,
    timeout_sec: int = 900,
) -> bool:
    """Copy local_path to rclone dest with exponential/quota backoff on Drive 403 errors."""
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
        # Fallback for MP3/compressed bytes (e.g., Common Voice) when libsndfile lacks MP3 support.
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


def _extract_id_text(row: dict[str, Any]) -> str:
    # Matches baseline train_arbo_tstt_id_accurate_colab.py field precedence.
    for key in ("transcription", "text", "sentence", "transcript", "raw_transcription"):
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


def collect_gigaspeech2_tar(
    out_manifest: Path,
    audio_dir: Path,
    max_clips: int,
    hf_token: str | None,
    *,
    offset: int = 0,
) -> int:
    """Download GS2 ID tar shards, skip first `offset` matched clips, keep next `max_clips`."""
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
                cleaned = normalize_id_text(parts[1])
                if cleaned:
                    transcripts[parts[0].strip()] = cleaned
    print(
        f"[data:gs2_id] Loaded {len(transcripts)} refined ID transcripts "
        f"(offset={offset}, target={max_clips}, {time.time() - t0:.1f}s)",
        flush=True,
    )

    audio_dir.mkdir(parents=True, exist_ok=True)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    tmp_manifest = out_manifest.with_suffix(".tmp.jsonl")
    matched = 0
    skipped_offset = 0
    kept = 0
    skip_target = max(0, offset)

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
            print(
                f"[data:gs2_id] Scanning {shard_name} "
                f"(skipped={skipped_offset}/{skip_target}, kept={kept}/{max_clips})...",
                flush=True,
            )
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
                    matched += 1
                    if skipped_offset < skip_target:
                        skipped_offset += 1
                        continue
                    extracted = tf.extractfile(member)
                    if extracted is None:
                        continue
                    raw = extracted.read()
                    wav_path = audio_dir / f"gs2_off{skip_target}_{kept:07d}.wav"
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
        print(
            f"[data:gs2_id] WARNING 0 clips remaining after offset={skip_target} "
            f"(matched={matched}); continuing without GS2 clips.",
            flush=True,
        )
        return 0

    if kept < max_clips:
        print(
            f"[data:gs2_id] INFO fewer clips remained after offset={skip_target}: "
            f"kept {kept}/{max_clips} (matched={matched}).",
            flush=True,
        )

    tmp_manifest.replace(out_manifest)
    print(
        f"[data:gs2_id] Saved {kept} clips (skipped_offset={skipped_offset}) "
        f"-> {out_manifest} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return kept


def collect_fleurs_parquet(
    *,
    lang_code: str,
    split: str,
    out_manifest: Path,
    audio_dir: Path,
    max_clips: int,
    hf_token: str | None,
    optional: bool = False,
) -> int:
    tag = f"fleurs_{lang_code}_{split}"
    if max_clips <= 0:
        return 0
    if manifest_is_live(out_manifest):
        existing = count_manifest_rows(out_manifest)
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
            text = normalize_id_text(_extract_id_text(row))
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
            print(
                f"[data:{tag}] WARNING 0 usable clips extracted (skipped_decode={skipped_decode}); skipping.",
                flush=True,
            )
            return 0
        raise RuntimeError(f"0 usable clips extracted for {tag} from google/fleurs ({filename}).")

    tmp_manifest.replace(out_manifest)
    print(
        f"[data:{tag}] Saved {kept} clips (skipped_decode={skipped_decode}) -> "
        f"{out_manifest} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return kept


def collect_common_voice_id_parquet(
    *,
    out_manifest: Path,
    audio_dir: Path,
    max_clips: int,
    hf_token: str | None,
) -> int:
    """Download boringtaskai/common_voice_13_0_id Parquet shards, skipping cleanly on error."""
    tag = "cv_id"
    if max_clips <= 0:
        return 0
    if manifest_is_live(out_manifest):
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
                text = normalize_id_text(_extract_id_text(row))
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


def _match_librispeech_parquet_files(repo_files: list[str], split_prefix: str) -> list[str]:
    prefix_slash = f"{split_prefix}/"
    prefix_dash = f"{split_prefix}-"
    exact = f"{split_prefix}.parquet"
    return sorted(
        fn
        for fn in repo_files
        if fn.endswith(".parquet")
        and (fn.startswith(prefix_slash) or fn.startswith(prefix_dash) or fn == exact)
    )


def collect_librispeech_en_parquet(
    *,
    split_prefix: str,
    tag: str,
    out_manifest: Path,
    audio_dir: Path,
    max_clips: int,
    hf_token: str | None,
) -> int:
    """Download LibriSpeech EN Parquet shards directly via hf_hub_download + pyarrow + soundfile."""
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
            parquet_files = _match_librispeech_parquet_files(all_files, split_prefix)
            if parquet_files:
                used_revision = rev
                break
        except Exception as exc:
            print(f"[data:{tag}] list_repo_files(revision={rev}) failed: {exc}", flush=True)

    if not parquet_files:
        raise RuntimeError(
            f"No Parquet files matching '{split_prefix}' found in {repo_id} "
            "(checked default branch and refs/convert/parquet)."
        )

    print(
        f"[data:{tag}] Found {len(parquet_files)} Parquet shards for '{split_prefix}' "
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
        raise RuntimeError(f"0 usable clips extracted for {tag} from {repo_id} ({split_prefix}).")

    tmp_manifest.replace(out_manifest)
    print(f"[data:{tag}] Saved {kept} clips -> {out_manifest} ({time.time() - t0:.1f}s)", flush=True)
    return kept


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


def prepare_manifests(
    *,
    work_dir: Path,
    max_gs2: int,
    gs2_offset: int,
    max_cv_id: int,
    cv_upsample: int,
    fleurs_upsample: int,
    ms_upsample: int,
    max_en: int,
    max_val_en: int,
    bucket_size: int,
    hf_token: str | None,
    seed: int,
) -> dict[str, Any]:
    manifests_dir = work_dir / "manifests"
    audio_dir = work_dir / "audio"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    gs2_manifest = manifests_dir / f"gs2_id_off{max(0, gs2_offset)}.jsonl"
    gs2_count = collect_gigaspeech2_tar(
        out_manifest=gs2_manifest,
        audio_dir=audio_dir / "gs2_id",
        max_clips=max_gs2,
        hf_token=hf_token,
        offset=gs2_offset,
    )

    cv_id_manifest = manifests_dir / "cv_id_train.jsonl"
    cv_id_count = 0
    if max_cv_id > 0 and cv_upsample > 0:
        try:
            cv_id_count = collect_common_voice_id_parquet(
                out_manifest=cv_id_manifest,
                audio_dir=audio_dir / "cv_id",
                max_clips=max_cv_id,
                hf_token=hf_token,
            )
        except Exception as exc:
            print(f"[data:cv_id] WARNING optional CV13 ID failed, skipping: {exc}", flush=True)
            cv_id_count = 0

    fleurs_train_manifest = manifests_dir / "fleurs_id_train.jsonl"
    val_id_manifest = manifests_dir / "val_id_manifest.json"
    collect_fleurs_parquet(
        lang_code="id_id",
        split="train",
        out_manifest=fleurs_train_manifest,
        audio_dir=audio_dir / "fleurs_id_train",
        max_clips=5000,
        hf_token=hf_token,
        optional=False,
    )
    collect_fleurs_parquet(
        lang_code="id_id",
        split="validation",
        out_manifest=val_id_manifest,
        audio_dir=audio_dir / "fleurs_id_val",
        max_clips=5000,
        hf_token=hf_token,
        optional=False,
    )

    fleurs_ms_manifest = manifests_dir / "fleurs_ms_train.jsonl"
    fleurs_ms_count = 0
    if ms_upsample > 0:
        try:
            fleurs_ms_count = collect_fleurs_parquet(
                lang_code="ms_my",
                split="train",
                out_manifest=fleurs_ms_manifest,
                audio_dir=audio_dir / "fleurs_ms_train",
                max_clips=5000,
                hf_token=hf_token,
                optional=True,
            )
        except Exception as exc:
            print(f"[data:fleurs_ms_my_train] WARNING optional dataset failed, skipping: {exc}", flush=True)
            fleurs_ms_count = 0

    en_train_manifest = manifests_dir / "librispeech_en_train.jsonl"
    val_en_manifest = manifests_dir / "val_en_manifest.json"
    collect_librispeech_en_parquet(
        split_prefix="clean/train.100",
        tag="librispeech_en_train",
        out_manifest=en_train_manifest,
        audio_dir=audio_dir / "librispeech_en_train",
        max_clips=max_en,
        hf_token=hf_token,
    )
    collect_librispeech_en_parquet(
        split_prefix="clean/validation",
        tag="librispeech_en_val",
        out_manifest=val_en_manifest,
        audio_dir=audio_dir / "librispeech_en_val",
        max_clips=max_val_en,
        hf_token=hf_token,
    )

    gs2_rows = read_manifest_rows(gs2_manifest, limit=max_gs2) if gs2_count > 0 else []
    cv_rows = read_manifest_rows(cv_id_manifest, limit=max_cv_id) if cv_id_count > 0 else []
    fleurs_id_rows = read_manifest_rows(fleurs_train_manifest)
    fleurs_ms_rows = read_manifest_rows(fleurs_ms_manifest) if fleurs_ms_count > 0 else []
    en_rows = read_manifest_rows(en_train_manifest, limit=max_en)

    combined_train = list(gs2_rows)
    for _ in range(max(0, cv_upsample)):
        combined_train.extend(cv_rows)
    for _ in range(max(0, fleurs_upsample)):
        combined_train.extend(fleurs_id_rows)
    for _ in range(max(0, ms_upsample)):
        combined_train.extend(fleurs_ms_rows)
    combined_train.extend(en_rows)

    if not combined_train:
        raise RuntimeError("No training clips collected across GS2 ID, CV13 ID, FLEURS, and LibriSpeech EN.")

    train_manifest = manifests_dir / "train_bi_acc_v2_manifest.json"
    train_total = build_bucketed_manifest(
        combined_train,
        train_manifest,
        bucket_size=bucket_size,
        seed=seed,
    )

    val_id_rows = read_manifest_rows(val_id_manifest)
    val_en_rows = read_manifest_rows(val_en_manifest)
    val_combined_manifest = manifests_dir / "val_combined_manifest.json"
    tmp_val = val_combined_manifest.with_suffix(".tmp.json")
    with tmp_val.open("w", encoding="utf-8") as fh:
        for row in val_id_rows + val_en_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_val.replace(val_combined_manifest)

    counts = {
        "gs2_offset": max(0, gs2_offset),
        "gs2_id": len(gs2_rows),
        "cv_id_base": len(cv_rows),
        "cv_id_upsampled": len(cv_rows) * max(0, cv_upsample),
        "fleurs_id_train_base": len(fleurs_id_rows),
        "fleurs_id_train_upsampled": len(fleurs_id_rows) * max(0, fleurs_upsample),
        "fleurs_ms_train_base": len(fleurs_ms_rows),
        "fleurs_ms_train_upsampled": len(fleurs_ms_rows) * max(0, ms_upsample),
        "librispeech_en_train": len(en_rows),
        "train_total": train_total,
        "val_id": len(val_id_rows),
        "val_en": len(val_en_rows),
        "val_combined_total": len(val_id_rows) + len(val_en_rows),
    }
    print(f"[manifest] Dataset summary: {json.dumps(counts)}", flush=True)
    return {
        "train_manifest": train_manifest,
        "val_combined_manifest": val_combined_manifest,
        "val_id_manifest": val_id_manifest,
        "val_en_manifest": val_en_manifest,
        "counts": counts,
    }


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
    """Uniformly average floating-point tensors across Lightning .ckpt state_dicts on CPU."""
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
    souped: dict[str, Any] = {
        key: (acc_tensor / n).to(dtype=orig_dtypes[key]) for key, acc_tensor in accum.items()
    }
    souped.update(non_float)
    return souped


def _parse_val_wer_from_name(path: Path) -> float | None:
    match = _CKPT_WER_RE.search(path.name)
    return float(match.group(1)) if match else None


def select_top_k_val_wer_checkpoints(
    checkpoint_cb: Any,
    ckpt_dir: Path,
    top_k: int = 2,
) -> list[tuple[Path, float | None]]:
    """Select up to top_k checkpoints with the lowest val_wer."""
    scored: list[tuple[Path, float]] = []
    seen: set[Path] = set()

    best_k = getattr(checkpoint_cb, "best_k_models", None) or {}
    for p_str, score in best_k.items():
        path = Path(p_str)
        if not path.is_file():
            continue
        try:
            score_f = float(score.item() if hasattr(score, "item") else score)
        except (TypeError, ValueError):
            parsed = _parse_val_wer_from_name(path)
            if parsed is None:
                continue
            score_f = parsed
        scored.append((path, score_f))
        seen.add(path.resolve())

    if not scored:
        for path in ckpt_dir.glob("*.ckpt"):
            if path.name == "last.ckpt" or path.resolve() in seen:
                continue
            parsed = _parse_val_wer_from_name(path)
            if parsed is not None:
                scored.append((path, parsed))

    if scored:
        scored.sort(key=lambda item: item[1])
        return [(p, round(s, 4)) for p, s in scored[:top_k]]

    last_ckpt = ckpt_dir / "last.ckpt"
    if last_ckpt.is_file():
        return [(last_ckpt, None)]
    return []


def attach_pure_ctc_overrides(model: Any) -> None:
    """Bind pure-CTC training_step, validation_step, and on_validation_epoch_end."""
    import torch

    model._val_outputs = []
    model._epoch_history = []
    model._epoch_t0 = time.time()
    model._epoch_steps = 0

    def _pure_ctc_training_step(self: Any, batch: Any, batch_idx: int) -> dict[str, Any] | None:
        del batch_idx
        signal, signal_len, transcript, transcript_len = batch
        if signal.numel() == 0 or transcript.numel() == 0:
            return None
        encoded, encoded_len = self.forward(input_signal=signal, input_signal_length=signal_len)
        log_probs = self.ctc_decoder(encoder_output=encoded)
        loss = self.ctc_loss(
            log_probs=log_probs,
            targets=transcript,
            input_lengths=encoded_len,
            target_lengths=transcript_len,
        )
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=False)
        self.log("ctc_loss", loss, on_step=False, on_epoch=True, sync_dist=False)
        opt = getattr(self, "_optimizer", None)
        if opt is not None and getattr(opt, "param_groups", None):
            self.log(
                "learning_rate",
                float(opt.param_groups[0]["lr"]),
                on_step=True,
                on_epoch=False,
                sync_dist=False,
            )
        return {"loss": loss}

    def _pure_ctc_validation_step(self: Any, batch: Any, batch_idx: int, dataloader_idx: int = 0) -> dict[str, Any] | None:
        del batch_idx, dataloader_idx
        signal, signal_len, transcript, transcript_len = batch
        if signal.numel() == 0 or transcript.numel() == 0:
            return None
        encoded, encoded_len = self.forward(input_signal=signal, input_signal_length=signal_len)
        log_probs = self.ctc_decoder(encoder_output=encoded)
        loss = self.ctc_loss(
            log_probs=log_probs,
            targets=transcript,
            input_lengths=encoded_len,
            target_lengths=transcript_len,
        )
        self.ctc_wer.update(
            predictions=log_probs,
            targets=transcript,
            targets_lengths=transcript_len,
            predictions_lengths=encoded_len,
        )
        _, wer_num, wer_denom = self.ctc_wer.compute()
        self.ctc_wer.reset()
        out = {
            "val_loss": loss.detach().float(),
            "val_wer_num": wer_num.detach().float(),
            "val_wer_denom": wer_denom.detach().float(),
        }
        self._val_outputs.append(out)
        return out

    def _pure_ctc_on_validation_epoch_end(self: Any) -> None:
        outputs = getattr(self, "_val_outputs", [])
        if not outputs:
            val_loss = torch.tensor(0.0, device=self.device, dtype=torch.float32)
            val_wer = torch.tensor(1.0, device=self.device, dtype=torch.float32)
        else:
            val_loss = torch.stack([o["val_loss"].float().to(self.device) for o in outputs]).mean()
            total_num = torch.stack([o["val_wer_num"].float().to(self.device) for o in outputs]).sum()
            total_den = torch.stack([o["val_wer_denom"].float().to(self.device) for o in outputs]).sum()
            val_wer = total_num / torch.clamp(total_den, min=1.0)

        self.log("val_wer", val_wer, prog_bar=True, sync_dist=False)
        self.log("val_loss", val_loss, prog_bar=True, sync_dist=False)

        now = time.time()
        epoch_t0 = float(getattr(self, "_epoch_t0", now))
        epoch_steps = int(getattr(self, "_epoch_steps", 0))
        epoch_sec = max(0.0, now - epoch_t0)
        it_per_s = (epoch_steps / epoch_sec) if epoch_sec > 0 and epoch_steps > 0 else 0.0
        peak_vram = (
            float(torch.cuda.max_memory_allocated() / (1024 * 1024))
            if torch.cuda.is_available()
            else 0.0
        )

        is_sanity = bool(self.trainer is not None and getattr(self.trainer, "sanity_checking", False))
        epoch_idx = int(getattr(self, "current_epoch", 0))
        wer_f = float(val_wer.detach().item())
        loss_f = float(val_loss.detach().item())

        if is_sanity:
            print(
                f"[sanity] val_wer={wer_f:.4f} val_loss={loss_f:.4f} | peak_vram={peak_vram:.0f} MiB",
                flush=True,
            )
        else:
            print(
                f"[epoch {epoch_idx:02d}] val_wer={wer_f:.4f} val_loss={loss_f:.4f} | "
                f"epoch_sec={epoch_sec:.1f} | it/s={it_per_s:.2f} | peak_vram={peak_vram:.0f} MiB",
                flush=True,
            )
            self._epoch_history.append(
                {
                    "epoch": epoch_idx,
                    "val_wer": round(wer_f, 4),
                    "val_loss": round(loss_f, 4),
                    "epoch_sec": round(epoch_sec, 1),
                    "steps": epoch_steps,
                    "it_per_s": round(it_per_s, 2),
                    "peak_vram_mib": round(peak_vram, 1),
                }
            )

        if hasattr(self, "ctc_wer"):
            self.ctc_wer.reset()
        self._val_outputs = []

    model.training_step = types.MethodType(_pure_ctc_training_step, model)
    model.validation_step = types.MethodType(_pure_ctc_validation_step, model)
    model.on_validation_epoch_end = types.MethodType(_pure_ctc_on_validation_epoch_end, model)


def train_and_soup_pure_ctc(
    *,
    resume_ckpt: Path,
    train_manifest: Path,
    val_manifest: Path,
    out_dir: Path,
    gpu: GpuProfile,
    epochs: int,
    lr: float,
    min_lr: float,
    warmup_steps: int,
) -> tuple[Path, list[dict[str, Any]], list[dict[str, Any]]]:
    import lightning.pytorch as pl
    import torch
    from hydra.utils import instantiate
    from lightning.pytorch.callbacks import Callback, ModelCheckpoint
    from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel
    from omegaconf import OmegaConf, open_dict

    if not resume_ckpt.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_ckpt}")

    class EpochTimingCallback(Callback):
        def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
            del trainer
            pl_module._epoch_t0 = time.time()
            pl_module._epoch_steps = 0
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
            del trainer, outputs, batch, batch_idx
            pl_module._epoch_steps = int(getattr(pl_module, "_epoch_steps", 0)) + 1

    torch.set_float32_matmul_precision("high")
    print(f"[train] Loading resume checkpoint (preserving vocab & weights): {resume_ckpt}", flush=True)
    model = EncDecHybridRNNTCTCBPEModel.load_from_checkpoint(str(resume_ckpt), map_location="cpu")
    assert_tstt_ctc_compatible(model.cfg)

    with open_dict(model.cfg):
        if getattr(model.cfg, "aux_ctc", None) is not None:
            model.cfg.aux_ctc.ctc_loss_weight = 1.0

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

    # Re-instantiate live SpecAugment because NeMo constructs it during model init.
    model.spec_augmentation = instantiate(model.cfg.spec_augment)
    if hasattr(model, "ctc_loss_weight"):
        model.ctc_loss_weight = 1.0

    attach_pure_ctc_overrides(model)
    model.setup_training_data(model.cfg.train_ds)
    model.setup_validation_data(model.cfg.validation_ds)
    model.setup_optimization(model.cfg.optim)

    print(
        f"[train] Pure-CTC mode | SpecAugment(freq=2x27, time=5x0.05) | "
        f"lr={lr} -> {min_lr} | warmup={warmup_steps} | epochs={epochs}",
        flush=True,
    )

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_cb = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        filename=f"{MODEL_NAME}-{{epoch:02d}}-{{val_wer:.4f}}",
        monitor="val_wer",
        mode="min",
        save_top_k=3,
        save_last=True,
    )

    trainer = pl.Trainer(
        accelerator="gpu" if gpu.tier != "CPU" else "cpu",
        devices=1,
        precision=gpu.precision,
        max_epochs=epochs,
        accumulate_grad_batches=gpu.grad_accum,
        val_check_interval=1.0,
        gradient_clip_val=1.0,
        log_every_n_steps=25,
        enable_checkpointing=True,
        default_root_dir=str(out_dir / "pl_logs"),
        callbacks=[checkpoint_cb, EpochTimingCallback()],
    )

    model.set_trainer(trainer)
    trainer.fit(model)

    epoch_history = list(getattr(model, "_epoch_history", []))
    top_ckpts = select_top_k_val_wer_checkpoints(checkpoint_cb, ckpt_dir, top_k=2)
    soup_info = [{"path": p.name, "val_wer": score} for p, score in top_ckpts]

    # Apply soup weights directly in-memory on CPU to avoid nemo:tokenizer.model reload crashes.
    model_soup = model.cpu()
    if top_ckpts:
        ckpt_paths = [p for p, _ in top_ckpts]
        print(f"[soup] Averaging top-{len(ckpt_paths)} checkpoints on CPU: {soup_info}", flush=True)
        souped_sd = average_checkpoint_state_dicts(ckpt_paths)
        model_soup.load_state_dict(souped_sd, strict=True)
        del souped_sd
    else:
        print("[soup] WARNING no saved checkpoints found; exporting final in-memory model.", flush=True)

    assert_tstt_ctc_compatible(model_soup.cfg)
    nemo_path = out_dir / f"{MODEL_NAME}.nemo"
    model_soup.save_to(str(nemo_path))
    print(f"[soup] Saved souped NeMo model -> {nemo_path}", flush=True)

    del model, model_soup
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return nemo_path, soup_info, epoch_history


def _locate_tstt_binary(tstt_dir: Path) -> Path | None:
    for candidate in (tstt_dir / "tstt", tstt_dir / "build" / "tstt"):
        if candidate.is_file():
            return candidate
    return None


def convert_to_tstt_ctc(
    nemo_path: Path,
    out_dir: Path,
    tstt_dir: Path,
) -> tuple[Path | None, Path, Path | None, Path | None]:
    if not (tstt_dir / "Makefile").is_file():
        tstt_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", TSTT_REPO_URL, str(tstt_dir)], check=True)

    extracted_dir = out_dir / "extracted_nemo"
    if extracted_dir.exists():
        shutil.rmtree(extracted_dir)
    extracted_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(nemo_path, "r:*") as tar:
        tar.extractall(path=extracted_dir)

    q8_path = out_dir / f"{MODEL_NAME}.q8.tstt"
    q8rs_path: Path | None = out_dir / f"{MODEL_NAME}.q8rs.tstt"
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

    add_rowsums_py = tstt_dir / "tools" / "add_rowsums.py"
    if add_rowsums_py.is_file():
        try:
            subprocess.run(
                [sys.executable, str(add_rowsums_py), str(q8_path), str(q8rs_path)],
                check=True,
            )
        except Exception as exc:
            print(f"[tstt] WARNING add_rowsums.py failed (continuing with q8): {exc}", flush=True)
            if q8rs_path is not None and q8rs_path.exists():
                q8rs_path.unlink(missing_ok=True)
            q8rs_path = None
    else:
        print("[tstt] WARNING add_rowsums.py not found; continuing with q8.", flush=True)
        q8rs_path = None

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
        print(f"[tstt] WARNING q4 conversion failed (continuing with q8/q8rs): {exc}", flush=True)
        if q4_path is not None and q4_path.exists():
            q4_path.unlink(missing_ok=True)
        q4_path = None

    q8rs_summary = f"q8rs={q8rs_path.stat().st_size / 1e6:.2f} MB" if q8rs_path and q8rs_path.is_file() else "q8rs=skipped"
    q4_summary = f"q4={q4_path.stat().st_size / 1e6:.2f} MB" if q4_path and q4_path.is_file() else "q4=skipped"
    print(
        f"[tstt] Converted CTC-only q8={q8_path.stat().st_size / 1e6:.2f} MB, "
        f"{q8rs_summary}, {q4_summary}",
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

    return tstt_bin, q8_path, q8rs_path, q4_path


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


def evaluate_model_pair(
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

    print(f"[eval:{label}] Benchmarking {model_path.name} (threads={threads})...", flush=True)
    try:
        eval_id = benchmark_tstt_manifest(
            tstt_bin, model_path, val_id_manifest, normalize_id_text, threads=threads
        )
    except Exception as exc:
        print(f"[eval:{label}] WARNING FLEURS ID benchmark failed: {exc}", flush=True)
        eval_id = {"clips": 0, "error": str(exc)}

    try:
        eval_en = benchmark_tstt_manifest(
            tstt_bin, model_path, val_en_manifest, normalize_en_text, threads=threads
        )
    except Exception as exc:
        print(f"[eval:{label}] WARNING LibriSpeech EN benchmark failed: {exc}", flush=True)
        eval_en = {"clips": 0, "error": str(exc)}

    return {"model_file": model_path.name, "fleurs_id": eval_id, "librispeech_en": eval_en}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Autonomous pure-CTC continuation training for arbo-tstt-id-en-accurate-v2 "
            "on Colab with unseen GS2 ID + CV13 ID + FLEURS ID/MS + LibriSpeech EN, "
            "top-2 val_wer CPU soup, CTC-only .tstt export, and before/after evaluation."
        )
    )
    p.add_argument("--resume-ckpt", type=Path, required=True)
    p.add_argument("--baseline-tstt", type=Path, default=None)
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--tstt-dir", type=Path, default=DEFAULT_TSTT_DIR)
    p.add_argument("--max-gs2", type=int, default=60000)
    p.add_argument("--gs2-offset", type=int, default=120000)
    p.add_argument("--max-cv-id", type=int, default=10000)
    p.add_argument("--cv-upsample", type=int, default=2)
    p.add_argument("--fleurs-upsample", type=int, default=4)
    p.add_argument("--ms-upsample", type=int, default=1)
    p.add_argument("--max-en", type=int, default=25000)
    p.add_argument("--max-val-en", type=int, default=200)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--min-lr", type=float, default=5e-6)
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--bucket-size", type=int, default=256)
    p.add_argument("--tstt-threads", type=int, default=4)
    p.add_argument("--gdrive-dest", type=str, default=DEFAULT_GDRIVE_DEST)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast 1-epoch verification on tiny data subsets (sets gs2-offset=0).",
    )
    return p.parse_args(argv)


def _file_size_or_none(path: Path | None) -> int | None:
    if path is not None and path.is_file():
        return path.stat().st_size
    return None


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.time()

    if args.smoke_test:
        args.gs2_offset = 0
        args.max_gs2 = min(args.max_gs2, 128)
        args.max_cv_id = min(args.max_cv_id, 32)
        args.cv_upsample = 1
        args.fleurs_upsample = 1
        args.ms_upsample = 1
        args.max_en = min(args.max_en, 40)
        args.max_val_en = min(args.max_val_en, 20)
        args.bucket_size = min(args.bucket_size, 32)
        args.epochs = 1
        args.warmup_steps = 5

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        tok_cache = Path("/root/.cache/huggingface/token")
        if tok_cache.is_file():
            hf_token = tok_cache.read_text(encoding="utf-8").strip()

    gpu = detect_gpu_profile()
    print(
        f"[init] {MODEL_NAME} | GPU={gpu.name} ({gpu.tier}, {gpu.vram_mib} MiB) | "
        f"batch={gpu.batch_size} grad_accum={gpu.grad_accum} (eff={gpu.batch_size * gpu.grad_accum}) "
        f"precision={gpu.precision} workers={gpu.num_workers} smoke={args.smoke_test}",
        flush=True,
    )

    prep = prepare_manifests(
        work_dir=args.work_dir,
        max_gs2=args.max_gs2,
        gs2_offset=args.gs2_offset,
        max_cv_id=args.max_cv_id,
        cv_upsample=args.cv_upsample,
        fleurs_upsample=args.fleurs_upsample,
        ms_upsample=args.ms_upsample,
        max_en=args.max_en,
        max_val_en=args.max_val_en,
        bucket_size=args.bucket_size,
        hf_token=hf_token or None,
        seed=args.seed,
    )

    nemo_path, soup_info, epoch_history = train_and_soup_pure_ctc(
        resume_ckpt=args.resume_ckpt,
        train_manifest=prep["train_manifest"],
        val_manifest=prep["val_combined_manifest"],
        out_dir=args.out_dir,
        gpu=gpu,
        epochs=args.epochs,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
    )

    tstt_bin, q8_path, q8rs_path, q4_path = convert_to_tstt_ctc(nemo_path, args.out_dir, args.tstt_dir)

    eval_results: dict[str, Any] = {}
    if args.baseline_tstt is not None and args.baseline_tstt.is_file():
        eval_results["baseline"] = evaluate_model_pair(
            tstt_bin=tstt_bin,
            model_path=args.baseline_tstt,
            val_id_manifest=prep["val_id_manifest"],
            val_en_manifest=prep["val_en_manifest"],
            threads=args.tstt_threads,
            label="baseline",
        )
    else:
        print(f"[eval] No baseline .tstt file found at {args.baseline_tstt}; skipping BEFORE eval.", flush=True)

    eval_q8_candidate = q8rs_path if (q8rs_path is not None and q8rs_path.is_file()) else q8_path
    eval_results["after_q8rs"] = evaluate_model_pair(
        tstt_bin=tstt_bin,
        model_path=eval_q8_candidate,
        val_id_manifest=prep["val_id_manifest"],
        val_en_manifest=prep["val_en_manifest"],
        threads=args.tstt_threads,
        label="after_q8rs",
    )
    if q4_path is not None and q4_path.is_file():
        eval_results["after_q4"] = evaluate_model_pair(
            tstt_bin=tstt_bin,
            model_path=q4_path,
            val_id_manifest=prep["val_id_manifest"],
            val_en_manifest=prep["val_en_manifest"],
            threads=args.tstt_threads,
            label="after_q4",
        )

    config_dict = {
        k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
    }
    report = {
        "model": MODEL_NAME,
        "config": config_dict,
        "gpu": asdict(gpu),
        "dataset_counts": prep["counts"],
        "epoch_history": epoch_history,
        "soup_checkpoints": soup_info,
        "artifacts": {
            "nemo_bytes": _file_size_or_none(nemo_path),
            "q8_tstt_bytes": _file_size_or_none(q8_path),
            "q8rs_tstt_bytes": _file_size_or_none(q8rs_path),
            "q4_tstt_bytes": _file_size_or_none(q4_path),
        },
        "eval": eval_results,
        "elapsed_sec": round(time.time() - t_start, 1),
    }

    report_path = args.out_dir / "eval_report_bi_acc_v2.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[eval] Wrote report -> {report_path}", flush=True)
    print(json.dumps(eval_results, indent=2, ensure_ascii=False), flush=True)

    if rclone_remote_ready(args.gdrive_dest):
        for artifact in (report_path, nemo_path, q8_path, q8rs_path, q4_path):
            if artifact is not None and artifact.is_file():
                rclone_sync(artifact, args.gdrive_dest)
    else:
        print(f"[rclone] Remote not configured for '{args.gdrive_dest}'; skipping upload.", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
