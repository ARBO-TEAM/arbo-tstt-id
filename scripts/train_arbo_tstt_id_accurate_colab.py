#!/usr/bin/env python3
"""Colab L4/A100 training and .tstt conversion pipeline for arbo-tstt-id-accurate.

Trains Tier 2 Indonesian-first FastConformer Hybrid TDT/CTC (114M) initialized
from nvidia/parakeet-tdt_ctc-110m, enforces every spelabs-ai/tstt --tdt
preprocessor/encoder/hybrid invariant, exports .nemo, converts to
.q8.tstt / .q8rs.tstt / .q4.tstt, and benchmarks WER/CER/RTF on FLEURS ID.
"""

from __future__ import annotations

import argparse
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
from typing import Any, Callable, Iterable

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
_EN_ALLOWED_RE = re.compile(r"[^a-z0-9'\s]+")
_SPACE_RE = re.compile(r"\s+")
_EDGE_APOS_RE = re.compile(r"(?:^|\s)'+|'+(?:\s|$)")

MIN_CLIP_SEC = 0.5
MAX_CLIP_SEC = 16.0
TARGET_SR = 16000
MAX_ID_INT = 999_999_999

MODEL_NAME = "arbo-tstt-id-accurate"
BASE_MODEL_NAME = "nvidia/parakeet-tdt_ctc-110m"
TSTT_REPO_URL = "https://github.com/spelabs-ai/tstt"
DEFAULT_GDRIVE_DEST = "gdrive:arbo-tstt-id-accurate/"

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
    """Expand an integer in 0..999,999,999 into standard Indonesian words."""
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
    """Normalize Indonesian transcript to lowercase [a-z' ] with expanded numbers."""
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
    """Normalize English transcript to lowercase [a-z0-9' ] with collapsed spaces."""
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
            32,
            2,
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


def rclone_sync_path(local_path: Path, dest: str) -> bool:
    if not local_path.exists() or not rclone_remote_ready(dest):
        return False
    cmd = ["rclone", "copy", str(local_path), dest, "--retries", "3", "--low-level-retries", "5"]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=300)
    if res.returncode == 0:
        print(f"[rclone] Synced {local_path.name} -> {dest}", flush=True)
        return True
    print(f"[rclone] WARNING sync failed for {local_path.name}: {res.stderr.strip()[:240]}", flush=True)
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


def _row_is_indonesian(row: dict[str, Any]) -> bool:
    for key in ("language", "lang", "locale", "language_code"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            low = val.strip().lower()
            return low in {"id", "id_id", "id-id", "ind", "indonesian"}
    return True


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
        print(f"[data:gs2_id] Reusing existing manifest ({existing} clips): {out_manifest}", flush=True)
        return existing

    import soundfile as sf
    from huggingface_hub import hf_hub_download

    t0 = time.time()
    print("[data:gs2_id] Downloading data/id/train_refined.tsv via hf_hub_download...", flush=True)
    try:
        tsv_path = hf_hub_download(
            repo_id="speechcolab/gigaspeech2",
            filename="data/id/train_refined.tsv",
            repo_type="dataset",
            token=hf_token or None,
        )
    except Exception as exc:
        print(f"[data:gs2_id] WARNING tsv download failed: {exc}", flush=True)
        return 0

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
    tmp_manifest = out_manifest.with_suffix(".tmp.jsonl")
    kept = 0
    with tmp_manifest.open("w", encoding="utf-8") as fh:
        for shard in range(36):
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
        return 0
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
        print(f"[data:{tag}] WARNING parquet download/read failed: {exc}", flush=True)
        return 0

    audio_dir.mkdir(parents=True, exist_ok=True)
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
            entry = {
                "audio_filepath": str(wav_path.resolve()),
                "duration": dur,
                "text": text,
            }
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            kept += 1

    if kept == 0:
        tmp_manifest.unlink(missing_ok=True)
        print(f"[data:{tag}] WARNING 0 usable clips in {filename}.", flush=True)
        return 0

    tmp_manifest.replace(out_manifest)
    print(f"[data:{tag}] Saved {kept} clips -> {out_manifest} ({time.time() - t0:.1f}s)", flush=True)
    return kept


def collect_streaming_dataset(
    *,
    tag: str,
    dataset_name: str,
    config_name: str | None,
    splits: Iterable[str],
    out_manifest: Path,
    audio_dir: Path,
    normalizer: Callable[[str], str],
    max_clips: int,
    hf_token: str | None,
    row_filter: Callable[[dict[str, Any]], bool] | None = None,
    revision: str | None = None,
    data_files: str | None = None,
) -> int:
    if max_clips <= 0:
        return 0
    if manifest_is_live(out_manifest):
        existing = count_manifest_rows(out_manifest)
        print(f"[data:{tag}] Reusing existing manifest ({existing} clips): {out_manifest}", flush=True)
        return existing

    from datasets import Audio, load_dataset

    ds = None
    last_err: Exception | None = None
    for split in splits:
        try:
            load_args: dict[str, Any] = {
                "path": dataset_name,
                "split": split,
                "streaming": True,
                "token": hf_token or None,
            }
            if config_name is not None:
                load_args["name"] = config_name
            if revision is not None:
                load_args["revision"] = revision
            if data_files is not None:
                load_args["data_files"] = data_files
            ds = load_dataset(**load_args)
            ds = ds.cast_column("audio", Audio(sampling_rate=TARGET_SR))
            print(f"[data:{tag}] Streaming {dataset_name} ({config_name or 'default'} / {split})", flush=True)
            break
        except Exception as exc:
            last_err = exc
            ds = None

    if ds is None:
        print(f"[data:{tag}] WARNING unavailable ({dataset_name}): {last_err}", flush=True)
        return 0

    audio_dir.mkdir(parents=True, exist_ok=True)
    tmp_manifest = out_manifest.with_suffix(".tmp.jsonl")
    kept = 0
    seen = 0
    t0 = time.time()

    with tmp_manifest.open("w", encoding="utf-8") as fh:
        for row in ds:
            seen += 1
            if row_filter is not None and not row_filter(row):
                continue
            text = normalizer(_extract_text(row))
            if not text:
                continue
            wav_path = audio_dir / f"{tag}_{kept:07d}.wav"
            dur = write_pcm16_wav(row.get("audio"), wav_path)
            if dur is None:
                continue
            entry = {
                "audio_filepath": str(wav_path.resolve()),
                "duration": dur,
                "text": text,
            }
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            kept += 1
            if kept % 2500 == 0:
                print(f"[data:{tag}] {kept}/{max_clips} kept (seen={seen}, {time.time() - t0:.1f}s)", flush=True)
            if kept >= max_clips:
                break

    if kept == 0:
        tmp_manifest.unlink(missing_ok=True)
        print(f"[data:{tag}] WARNING 0 usable clips after scanning {seen} rows.", flush=True)
        return 0

    tmp_manifest.replace(out_manifest)
    print(f"[data:{tag}] Saved {kept} clips -> {out_manifest} ({time.time() - t0:.1f}s)", flush=True)
    return kept


def prepare_all_manifests(
    work_dir: Path,
    *,
    max_gs2: int,
    max_lemas: int,
    max_en: int,
    max_fleurs_train: int,
    fleurs_upsample: int = 4,
    max_val_en: int,
    hf_token: str | None,
    seed: int,
) -> dict[str, Any]:
    manifest_dir = work_dir / "manifests"
    audio_root = work_dir / "audio"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {}
    train_parts: list[tuple[Path, int]] = []

    gs2_mp = manifest_dir / "gs2_id.jsonl"
    n_gs2 = collect_gigaspeech2_tar(
        out_manifest=gs2_mp,
        audio_dir=audio_root / "gs2_id",
        max_clips=max_gs2,
        hf_token=hf_token,
    )
    counts["gs2_id"] = n_gs2
    if n_gs2 > 0:
        train_parts.append((gs2_mp, 1))

    fleurs_train_mp = manifest_dir / "fleurs_id_train.jsonl"
    n_fleurs_train = collect_fleurs_id_parquet(
        split="train",
        out_manifest=fleurs_train_mp,
        audio_dir=audio_root / "fleurs_id_train",
        max_clips=max_fleurs_train,
        hf_token=hf_token,
    )
    upsample_factor = max(1, fleurs_upsample)
    counts["fleurs_id_train"] = n_fleurs_train
    counts["fleurs_id_train_upsampled"] = n_fleurs_train * upsample_factor
    if n_fleurs_train > 0:
        train_parts.append((fleurs_train_mp, upsample_factor))

    train_sources = [
        ("lemas_id", "LEMAS-Project/LEMAS-Dataset-train", None, ("train",), normalize_id_text, max_lemas, _row_is_indonesian, None, "data/id*.parquet"),
        ("librispeech_en", "openslr/librispeech_asr", "clean", ("train.100",), normalize_en_text, max_en, None, None, None),
    ]

    for tag, ds_name, cfg, splits, norm_fn, limit, flt, rev, dfiles in train_sources:
        mp = manifest_dir / f"{tag}.jsonl"
        n = collect_streaming_dataset(
            tag=tag,
            dataset_name=ds_name,
            config_name=cfg,
            splits=splits,
            out_manifest=mp,
            audio_dir=audio_root / tag,
            normalizer=norm_fn,
            max_clips=limit,
            hf_token=hf_token,
            row_filter=flt,
            revision=rev,
            data_files=dfiles,
        )
        counts[tag] = n
        if n > 0:
            train_parts.append((mp, 1))

    if not train_parts:
        raise RuntimeError("No training datasets could be prepared. Verify HF_TOKEN and network access.")

    train_manifest = manifest_dir / "train_manifest.json"
    combined_rows: list[str] = []
    for mp, repeat in train_parts:
        with mp.open("r", encoding="utf-8") as fh:
            lines = [line for line in fh if line.strip()]
        for _ in range(repeat):
            combined_rows.extend(lines)
    rng = random.Random(seed)
    rng.shuffle(combined_rows)
    with train_manifest.open("w", encoding="utf-8") as fh:
        fh.writelines(combined_rows)
    counts["train_total"] = len(combined_rows)

    val_id_manifest = manifest_dir / "val_id_manifest.json"
    counts["val_id"] = collect_fleurs_id_parquet(
        split="validation",
        out_manifest=val_id_manifest,
        audio_dir=audio_root / "fleurs_id_val",
        max_clips=5000,
        hf_token=hf_token,
    )

    if counts["val_id"] == 0 and n_gs2 > 1000:
        with gs2_mp.open("r", encoding="utf-8") as fh:
            gs2_lines = [line for line in fh if line.strip()]
        val_lines = gs2_lines[-500:]
        train_gs2_lines = gs2_lines[:-500]
        gs2_mp.write_text("".join(train_gs2_lines), encoding="utf-8")
        val_id_manifest.write_text("".join(val_lines), encoding="utf-8")
        counts["val_id"] = len(val_lines)
        counts["gs2_id"] = len(train_gs2_lines)
        combined_rows = []
        for mp, repeat in train_parts:
            with mp.open("r", encoding="utf-8") as fh:
                lines = [line for line in fh if line.strip()]
            for _ in range(repeat):
                combined_rows.extend(lines)
        rng = random.Random(seed)
        rng.shuffle(combined_rows)
        with train_manifest.open("w", encoding="utf-8") as fh:
            fh.writelines(combined_rows)
        counts["train_total"] = len(combined_rows)
        print(f"[data:val_id] Held out {counts['val_id']} GS2 ID clips for val_id_manifest.json", flush=True)

    val_en_manifest = manifest_dir / "val_en_manifest.json"
    counts["val_en"] = collect_streaming_dataset(
        tag="librispeech_en_val",
        dataset_name="openslr/librispeech_asr",
        config_name="clean",
        splits=("validation",),
        out_manifest=val_en_manifest,
        audio_dir=audio_root / "librispeech_en_val",
        normalizer=normalize_en_text,
        max_clips=max_val_en,
        hf_token=hf_token,
    )

    return {
        "train_manifest": train_manifest,
        "val_id_manifest": val_id_manifest,
        "val_en_manifest": val_en_manifest,
        "counts": counts,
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

    model_prefix = str(tok_dir / "tokenizer")
    spm.SentencePieceTrainer.train(
        input=str(corpus_path),
        model_prefix=model_prefix,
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
    print(f"[tokenizer] Trained SentencePiece BPE ({len(pieces)} pieces) -> {tok_dir}", flush=True)
    return tok_dir


def assert_tstt_tdt_compatible(model_cfg: Any) -> None:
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

    if "aux_ctc" not in cfg or not isinstance(cfg["aux_ctc"], dict):
        raise AssertionError("tstt --tdt requires 'aux_ctc' in model config")
    if "joint" not in cfg or not isinstance(cfg["joint"], dict):
        raise AssertionError("tstt --tdt requires 'joint' in model config")

    joint_vocab = list(cfg["joint"].get("vocabulary") or [])
    aux_ctc_vocab = list((cfg["aux_ctc"].get("decoder") or {}).get("vocabulary") or [])
    if not joint_vocab or joint_vocab != aux_ctc_vocab:
        raise AssertionError(
            f"tstt --tdt vocabulary mismatch between joint ({len(joint_vocab)}) "
            f"and aux_ctc.decoder ({len(aux_ctc_vocab)})"
        )

    decoder_cfg = cfg.get("decoder") or {}
    blank_as_pad = decoder_cfg.get("blank_as_pad", True)
    if blank_as_pad is not True:
        raise AssertionError(f"tstt --tdt requires decoder.blank_as_pad=True, got {blank_as_pad!r}")

    prednet_cfg = decoder_cfg.get("prednet") or {}
    pred_rnn_layers = prednet_cfg.get("pred_rnn_layers", 1)
    if pred_rnn_layers != 1:
        raise AssertionError(
            f"tstt --tdt requires decoder.prednet.pred_rnn_layers=1, got {pred_rnn_layers!r}"
        )

    jointnet_cfg = cfg["joint"].get("jointnet") or {}
    joint_act = jointnet_cfg.get("activation")
    if joint_act != "relu":
        raise AssertionError(f"tstt --tdt requires joint.jointnet.activation='relu', got {joint_act!r}")

    decoding_cfg = cfg.get("decoding") or {}
    decoding_type = decoding_cfg.get("model_type")
    if decoding_type != "tdt":
        raise AssertionError(f"tstt --tdt requires decoding.model_type='tdt', got {decoding_type!r}")


def train_nemo_parakeet_tdt(
    *,
    train_manifest: Path,
    val_manifest: Path,
    tok_dir: Path,
    out_dir: Path,
    gpu: GpuProfile,
    max_epochs: int,
    lr: float,
    warmup_steps: int,
    val_check_interval: float,
    gdrive_dest: str,
) -> Path:
    import lightning.pytorch as pl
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
            if not best_path or best_path == self._last_synced_best:
                return
            best_file = Path(best_path)
            if best_file.is_file() and rclone_sync_path(best_file, self.dest):
                self._last_synced_best = best_path

    print(f"[train] Loading base model: {BASE_MODEL_NAME}", flush=True)
    model = EncDecHybridRNNTCTCBPEModel.from_pretrained(model_name=BASE_MODEL_NAME)
    assert_tstt_tdt_compatible(model.cfg)

    model.change_vocabulary(new_tokenizer_dir=str(tok_dir), new_tokenizer_type="bpe")
    assert_tstt_tdt_compatible(model.cfg)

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
        model.cfg.train_ds.shuffle = True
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
                    "min_lr": 1e-6,
                },
            }
        )

    model.setup_training_data(model.cfg.train_ds)
    model.setup_validation_data(model.cfg.validation_ds)
    model.setup_optimization(model.cfg.optim)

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
    callbacks: list[Callback] = [checkpoint_cb]
    if gdrive_dest:
        callbacks.append(RcloneSyncCallback(gdrive_dest))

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

    best_ckpt = checkpoint_cb.best_model_path
    if best_ckpt and Path(best_ckpt).is_file():
        print(f"[train] Restoring best checkpoint: {best_ckpt}", flush=True)
        model = EncDecHybridRNNTCTCBPEModel.load_from_checkpoint(best_ckpt)

    assert_tstt_tdt_compatible(model.cfg)
    nemo_path = out_dir / f"{MODEL_NAME}.nemo"
    model.save_to(str(nemo_path))
    print(f"[train] Exported NeMo checkpoint -> {nemo_path}", flush=True)
    return nemo_path


def _locate_tstt_binary(tstt_dir: Path) -> Path | None:
    for candidate in (tstt_dir / "tstt", tstt_dir / "build" / "tstt"):
        if candidate.is_file():
            return candidate
    return None


def convert_to_tstt_tdt(
    nemo_path: Path,
    out_dir: Path,
    tstt_dir: Path,
) -> tuple[Path | None, Path, Path, Path | None]:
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
            "--tdt",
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
                "--tdt",
            ],
            check=True,
        )
    except Exception as exc:
        print(f"[tstt] WARNING q4 conversion failed (continuing with q8 + q8rs): {exc}", flush=True)
        if q4_path is not None and q4_path.exists():
            q4_path.unlink(missing_ok=True)
        q4_path = None

    q4_summary = f", q4={q4_path.stat().st_size / 1e6:.2f} MB" if q4_path and q4_path.is_file() else ", q4=skipped"
    print(
        f"[tstt] Converted q8={q8_path.stat().st_size / 1e6:.2f} MB, "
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

    return tstt_bin, q8_path, q8rs_path, q4_path


def benchmark_tstt_manifest(
    tstt_bin: Path,
    model_path: Path,
    manifest_path: Path,
    normalizer: Callable[[str], str],
    chunk_size: int = 128,
) -> dict[str, Any]:
    if not manifest_path.is_file():
        return {"clips": 0, "error": f"missing manifest: {manifest_path}"}

    rows: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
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
            [str(tstt_bin), "-m", str(model_path), *wav_paths],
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train Tier 2 arbo-tstt-id-accurate (Parakeet TDT/CTC 110M) on Colab and convert to .tstt"
    )
    p.add_argument("--work-dir", type=Path, default=Path("/content/arbo-accurate-work"))
    p.add_argument("--out-dir", type=Path, default=Path("/content/arbo-accurate-out"))
    p.add_argument("--tstt-dir", type=Path, default=Path("/content/tstt"))
    p.add_argument("--max-gs2", type=int, default=200000)
    p.add_argument("--max-lemas", type=int, default=25000)
    p.add_argument("--max-en", type=int, default=10000)
    p.add_argument("--max-fleurs-train", type=int, default=5000)
    p.add_argument("--fleurs-upsample", type=int, default=4)
    p.add_argument("--max-val-en", type=int, default=200)
    p.add_argument("--vocab-size", type=int, default=1024)
    p.add_argument("--max-epochs", "--epochs", dest="max_epochs", type=int, default=12)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--warmup-steps", type=int, default=2000)
    p.add_argument("--val-check-interval", type=float, default=1.0)
    p.add_argument("--gdrive-dest", type=str, default=DEFAULT_GDRIVE_DEST)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast 1-epoch end-to-end verification (200 GS2 + 100 FLEURS clips, .nemo export, convert.py --tdt)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.time()

    if args.smoke_test:
        args.max_gs2 = min(args.max_gs2, 200)
        args.max_fleurs_train = min(args.max_fleurs_train, 100)
        args.fleurs_upsample = 1
        args.max_lemas = min(args.max_lemas, 40)
        args.max_en = min(args.max_en, 40)
        args.max_val_en = min(args.max_val_en, 20)
        args.max_epochs = 1
        args.warmup_steps = 10
        args.val_check_interval = 1.0

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        tok_cache = Path("/root/.cache/huggingface/token")
        if tok_cache.is_file():
            hf_token = tok_cache.read_text(encoding="utf-8").strip()

    gpu = detect_gpu_profile()
    print(
        f"[init] GPU={gpu.name} ({gpu.tier}, {gpu.vram_mib} MiB) | "
        f"batch={gpu.batch_size} grad_accum={gpu.grad_accum} (eff={gpu.batch_size * gpu.grad_accum}) "
        f"precision={gpu.precision} smoke={args.smoke_test}",
        flush=True,
    )

    prep = prepare_all_manifests(
        args.work_dir,
        max_gs2=args.max_gs2,
        max_lemas=args.max_lemas,
        max_en=args.max_en,
        max_fleurs_train=args.max_fleurs_train,
        fleurs_upsample=args.fleurs_upsample,
        max_val_en=args.max_val_en,
        hf_token=hf_token or None,
        seed=args.seed,
    )

    tok_dir = build_bpe_tokenizer(
        prep["train_manifest"],
        args.work_dir / "tokenizer_bpe_1024",
        vocab_size=args.vocab_size,
    )

    val_for_training = (
        prep["val_id_manifest"] if prep["counts"]["val_id"] > 0 else prep["val_en_manifest"]
    )

    nemo_path = train_nemo_parakeet_tdt(
        train_manifest=prep["train_manifest"],
        val_manifest=val_for_training,
        tok_dir=tok_dir,
        out_dir=args.out_dir,
        gpu=gpu,
        max_epochs=args.max_epochs,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        val_check_interval=args.val_check_interval,
        gdrive_dest=args.gdrive_dest,
    )

    tstt_bin, q8_path, q8rs_path, q4_path = convert_to_tstt_tdt(nemo_path, args.out_dir, args.tstt_dir)

    artifacts_to_sync: list[Path] = [nemo_path, q8_path, q8rs_path]
    if q4_path is not None and q4_path.is_file():
        artifacts_to_sync.append(q4_path)
    for artifact in artifacts_to_sync:
        rclone_sync_path(artifact, args.gdrive_dest)

    if tstt_bin is not None and tstt_bin.is_file():
        try:
            eval_id = benchmark_tstt_manifest(tstt_bin, q8_path, prep["val_id_manifest"], normalize_id_text)
        except Exception as exc:
            print(f"[eval] WARNING FLEURS ID benchmark failed: {exc}", flush=True)
            eval_id = {"clips": 0, "error": str(exc)}
        try:
            eval_en = benchmark_tstt_manifest(tstt_bin, q8_path, prep["val_en_manifest"], normalize_en_text)
        except Exception as exc:
            print(f"[eval] WARNING LibriSpeech EN benchmark failed: {exc}", flush=True)
            eval_en = {"clips": 0, "error": str(exc)}
    else:
        print("[eval] Skipping in-Colab tstt CLI benchmark because tstt binary is unavailable.", flush=True)
        eval_id = {"clips": 0, "error": "tstt binary unavailable"}
        eval_en = {"clips": 0, "error": "tstt binary unavailable"}

    report = {
        "model": MODEL_NAME,
        "base_model": BASE_MODEL_NAME,
        "smoke_test": args.smoke_test,
        "gpu": asdict(gpu),
        "dataset_counts": prep["counts"],
        "artifacts": {
            "nemo_bytes": nemo_path.stat().st_size,
            "q8_tstt_bytes": q8_path.stat().st_size,
            "q8rs_tstt_bytes": q8rs_path.stat().st_size,
            "q4_tstt_bytes": q4_path.stat().st_size if q4_path is not None and q4_path.is_file() else None,
        },
        "eval_fleurs_id": eval_id,
        "eval_librispeech_en": eval_en,
        "elapsed_sec": round(time.time() - t_start, 1),
    }

    report_path = args.out_dir / "eval_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[eval] Wrote report -> {report_path}", flush=True)
    print(json.dumps({"eval_fleurs_id": eval_id, "eval_librispeech_en": eval_en}, indent=2), flush=True)

    rclone_sync_path(report_path, args.gdrive_dest)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
