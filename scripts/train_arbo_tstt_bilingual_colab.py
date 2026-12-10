#!/usr/bin/env python3
"""Colab L4/A100 bilingual (ID+EN) resume training and CTC-only .tstt export pipeline.

Resumes from the Epoch 4 Indonesian Tier 2 FastConformer Hybrid TDT/CTC checkpoint,
adds LibriSpeech English via direct Parquet (pyarrow + soundfile, zero torchcodec),
trains with duration-bucketed batching and cosine LR decay, exports CTC-only
.q8.tstt / .q8rs.tstt / .q4.tstt + .nemo, syncs to Google Drive via rclone,
and benchmarks on both FLEURS ID and LibriSpeech EN.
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
from typing import Any, Callable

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

MIN_CLIP_SEC = 0.5
MAX_CLIP_SEC = 16.0
TARGET_SR = 16000
MAX_ID_INT = 999_999_999

MODEL_NAME = "arbo-tstt-id-en-accurate"
TSTT_REPO_URL = "https://github.com/spelabs-ai/tstt"
DEFAULT_RESUME_CKPT = Path(
    "/content/arbo-acc-out/checkpoints/arbo-tstt-id-accurate-epoch=04-val_wer=0.8192.ckpt"
)
DEFAULT_ID_WORK_DIR = Path("/content/arbo-acc-work")
DEFAULT_WORK_DIR = Path("/content/arbo-bilingual-work")
DEFAULT_OUT_DIR = Path("/content/arbo-bilingual-out")
DEFAULT_GDRIVE_DEST = "gdrive:arbo-tstt-id-en-accurate/"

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
    """Normalize English transcript to lowercase [a-z' ] matching the ID BPE alphabet."""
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
    res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=600)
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


def prepare_bilingual_manifests(
    *,
    id_work_dir: Path,
    work_dir: Path,
    max_gs2: int,
    fleurs_upsample: int,
    max_en: int,
    max_val_en: int,
    bucket_size: int,
    hf_token: str | None,
    seed: int,
) -> dict[str, Any]:
    id_manifests_dir = id_work_dir / "manifests"
    id_audio_dir = id_work_dir / "audio"
    id_manifests_dir.mkdir(parents=True, exist_ok=True)
    gs2_manifest = id_manifests_dir / "gs2_id.jsonl"
    fleurs_train_manifest = id_manifests_dir / "fleurs_id_train.jsonl"
    val_id_manifest = id_manifests_dir / "val_id_manifest.json"

    if not manifest_is_live(gs2_manifest) or not manifest_is_live(val_id_manifest):
        import sys as _sys
        _script_dir = str(Path(__file__).resolve().parent)
        if _script_dir not in _sys.path:
            _sys.path.insert(0, _script_dir)
        from train_arbo_tstt_id_accurate_colab import collect_fleurs_id_parquet, collect_gigaspeech2_tar

        if not manifest_is_live(gs2_manifest):
            collect_gigaspeech2_tar(
                out_manifest=gs2_manifest,
                audio_dir=id_audio_dir / "gs2_id",
                max_clips=max_gs2,
                hf_token=hf_token,
            )
        if not manifest_is_live(fleurs_train_manifest):
            collect_fleurs_id_parquet(
                split="train",
                out_manifest=fleurs_train_manifest,
                audio_dir=id_audio_dir / "fleurs_id_train",
                max_clips=5000,
                hf_token=hf_token,
            )
        if not manifest_is_live(val_id_manifest):
            collect_fleurs_id_parquet(
                split="validation",
                out_manifest=val_id_manifest,
                audio_dir=id_audio_dir / "fleurs_id_val",
                max_clips=5000,
                hf_token=hf_token,
            )

    for required in (gs2_manifest, val_id_manifest):
        if not manifest_is_live(required):
            raise FileNotFoundError(
                f"Existing Indonesian manifest missing or audio files unavailable: {required}"
            )

    manifests_dir = work_dir / "manifests"
    audio_dir = work_dir / "audio"
    manifests_dir.mkdir(parents=True, exist_ok=True)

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

    gs2_rows = read_manifest_rows(gs2_manifest, limit=max_gs2)
    fleurs_rows = read_manifest_rows(fleurs_train_manifest) if manifest_is_live(fleurs_train_manifest) else []
    en_rows = read_manifest_rows(en_train_manifest, limit=max_en)

    combined_train = list(gs2_rows)
    for _ in range(max(0, fleurs_upsample)):
        combined_train.extend(fleurs_rows)
    combined_train.extend(en_rows)

    train_bilingual_manifest = manifests_dir / "train_bilingual_manifest.json"
    train_total = build_bucketed_manifest(
        combined_train,
        train_bilingual_manifest,
        bucket_size=bucket_size,
        seed=seed,
    )

    val_id_rows = read_manifest_rows(val_id_manifest)
    val_en_rows = read_manifest_rows(val_en_manifest)
    val_bilingual_manifest = manifests_dir / "val_bilingual_manifest.json"
    tmp_val = val_bilingual_manifest.with_suffix(".tmp.json")
    with tmp_val.open("w", encoding="utf-8") as fh:
        for row in val_id_rows + val_en_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_val.replace(val_bilingual_manifest)

    counts = {
        "gs2_id": len(gs2_rows),
        "fleurs_id_train_base": len(fleurs_rows),
        "fleurs_id_train_upsampled": len(fleurs_rows) * max(0, fleurs_upsample),
        "librispeech_en_train": len(en_rows),
        "train_bilingual_total": train_total,
        "val_id": len(val_id_rows),
        "val_en": len(val_en_rows),
        "val_bilingual_total": len(val_id_rows) + len(val_en_rows),
    }
    print(f"[manifest] Bilingual dataset summary: {json.dumps(counts)}", flush=True)
    return {
        "train_manifest": train_bilingual_manifest,
        "val_bilingual_manifest": val_bilingual_manifest,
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


def train_bilingual_resume(
    *,
    resume_ckpt: Path | None,
    work_dir: Path,
    train_manifest: Path,
    val_manifest: Path,
    out_dir: Path,
    gpu: GpuProfile,
    max_epochs: int,
    lr: float,
    min_lr: float,
    warmup_steps: int,
    ctc_loss_weight: float,
    val_check_interval: float,
    gdrive_dest: str,
) -> Path:
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import Callback, ModelCheckpoint
    from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel
    from omegaconf import OmegaConf, open_dict

    class RcloneSyncCallback(Callback):
        def __init__(self, dest: str, ckpt_dir: Path) -> None:
            self.dest = dest
            self.ckpt_dir = ckpt_dir
            self._last_synced_best = ""

        def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
            if not self.dest or trainer.sanity_checking:
                return
            ckpt_cb = trainer.checkpoint_callback
            best_path = getattr(ckpt_cb, "best_model_path", "") if ckpt_cb is not None else ""
            if best_path and best_path != self._last_synced_best:
                best_file = Path(best_path)
                if best_file.is_file() and rclone_sync_path(best_file, self.dest):
                    self._last_synced_best = best_path

    if resume_ckpt is not None and str(resume_ckpt).strip() and resume_ckpt.is_file():
        print(f"[train] Loading resume checkpoint: {resume_ckpt}", flush=True)
        model = EncDecHybridRNNTCTCBPEModel.load_from_checkpoint(str(resume_ckpt), map_location="cpu")
    else:
        import sys as _sys
        _script_dir = str(Path(__file__).resolve().parent)
        if _script_dir not in _sys.path:
            _sys.path.insert(0, _script_dir)
        from train_arbo_tstt_id_accurate_colab import build_bpe_tokenizer

        tok_dir = work_dir / "tokenizer_bilingual_bpe_1024"
        build_bpe_tokenizer(train_manifest, tok_dir, vocab_size=1024)
        print("[train] Loading base model nvidia/parakeet-tdt_ctc-110m for bilingual ID+EN training...", flush=True)
        model = EncDecHybridRNNTCTCBPEModel.from_pretrained(model_name="nvidia/parakeet-tdt_ctc-110m")
        model.change_vocabulary(new_tokenizer_dir=str(tok_dir), new_tokenizer_type="bpe")
    assert_tstt_ctc_compatible(model.cfg)

    with open_dict(model.cfg):
        if getattr(model.cfg, "aux_ctc", None) is not None:
            model.cfg.aux_ctc.ctc_loss_weight = float(ctc_loss_weight)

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

    # NeMo caches ctc_loss_weight on the model instance at init time.
    if hasattr(model, "ctc_loss_weight"):
        model.ctc_loss_weight = float(ctc_loss_weight)
    print(
        f"[train] Preserved existing BPE vocab | ctc_loss_weight={ctc_loss_weight} "
        f"| lr={lr} -> {min_lr} | epochs={max_epochs}",
        flush=True,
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
        callbacks.append(RcloneSyncCallback(gdrive_dest, ckpt_dir))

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

    # Export the final cosine-annealed model rather than an earlier TDT-val_wer checkpoint.
    assert_tstt_ctc_compatible(model.cfg)
    nemo_path = out_dir / f"{MODEL_NAME}.nemo"
    model.save_to(str(nemo_path))
    print(f"[train] Exported final cosine-annealed NeMo model -> {nemo_path}", flush=True)
    return nemo_path


def _locate_tstt_binary(tstt_dir: Path) -> Path | None:
    for candidate in (tstt_dir / "tstt", tstt_dir / "build" / "tstt"):
        if candidate.is_file():
            return candidate
    return None


def convert_to_tstt_ctc(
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
        print(f"[tstt] WARNING q4 conversion failed (continuing with q8 + q8rs): {exc}", flush=True)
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Resume arbo-tstt-id-accurate on Colab L4/A100 with LibriSpeech EN, "
            "duration-bucketed batching, CTC-only .tstt export, and dual ID+EN benchmark"
        )
    )
    p.add_argument("--resume-ckpt", type=Path, default=DEFAULT_RESUME_CKPT)
    p.add_argument("--id-work-dir", type=Path, default=DEFAULT_ID_WORK_DIR)
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--tstt-dir", type=Path, default=Path("/content/tstt"))
    p.add_argument("--max-gs2", type=int, default=120000)
    p.add_argument("--fleurs-upsample", type=int, default=4)
    p.add_argument("--max-en", type=int, default=25000)
    p.add_argument("--max-val-en", type=int, default=200)
    p.add_argument("--bucket-size", type=int, default=256)
    p.add_argument("--max-epochs", "--epochs", dest="max_epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--ctc-loss-weight", type=float, default=0.5)
    p.add_argument("--val-check-interval", type=float, default=1.0)
    p.add_argument("--tstt-threads", type=int, default=4)
    p.add_argument("--gdrive-dest", type=str, default=DEFAULT_GDRIVE_DEST)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast 1-epoch verification (200 GS2 + 40 EN clips, .nemo export, CTC-only .tstt)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.time()

    if args.smoke_test:
        args.max_gs2 = min(args.max_gs2, 200)
        args.fleurs_upsample = 1
        args.max_en = min(args.max_en, 40)
        args.max_val_en = min(args.max_val_en, 20)
        args.bucket_size = min(args.bucket_size, 32)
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

    prep = prepare_bilingual_manifests(
        id_work_dir=args.id_work_dir,
        work_dir=args.work_dir,
        max_gs2=args.max_gs2,
        fleurs_upsample=args.fleurs_upsample,
        max_en=args.max_en,
        max_val_en=args.max_val_en,
        bucket_size=args.bucket_size,
        hf_token=hf_token or None,
        seed=args.seed,
    )

    nemo_path = train_bilingual_resume(
        resume_ckpt=args.resume_ckpt if str(args.resume_ckpt).strip() else None,
        work_dir=args.work_dir,
        train_manifest=prep["train_manifest"],
        val_manifest=prep["val_bilingual_manifest"],
        out_dir=args.out_dir,
        gpu=gpu,
        max_epochs=args.max_epochs,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        ctc_loss_weight=args.ctc_loss_weight,
        val_check_interval=args.val_check_interval,
        gdrive_dest=args.gdrive_dest,
    )

    tstt_bin, q8_path, q8rs_path, q4_path = convert_to_tstt_ctc(nemo_path, args.out_dir, args.tstt_dir)

    artifacts_to_sync: list[Path] = [nemo_path, q8_path, q8rs_path]
    if q4_path is not None and q4_path.is_file():
        artifacts_to_sync.append(q4_path)
    for artifact in artifacts_to_sync:
        rclone_sync_path(artifact, args.gdrive_dest)

    if tstt_bin is not None and tstt_bin.is_file():
        try:
            eval_id = benchmark_tstt_manifest(
                tstt_bin,
                q8_path,
                prep["val_id_manifest"],
                normalize_id_text,
                threads=args.tstt_threads,
            )
        except Exception as exc:
            print(f"[eval] WARNING FLEURS ID benchmark failed: {exc}", flush=True)
            eval_id = {"clips": 0, "error": str(exc)}
        try:
            eval_en = benchmark_tstt_manifest(
                tstt_bin,
                q8_path,
                prep["val_en_manifest"],
                normalize_en_text,
                threads=args.tstt_threads,
            )
        except Exception as exc:
            print(f"[eval] WARNING LibriSpeech EN benchmark failed: {exc}", flush=True)
            eval_en = {"clips": 0, "error": str(exc)}
    else:
        print("[eval] Skipping in-Colab tstt CLI benchmark because tstt binary is unavailable.", flush=True)
        eval_id = {"clips": 0, "error": "tstt binary unavailable"}
        eval_en = {"clips": 0, "error": "tstt binary unavailable"}

    report = {
        "model": MODEL_NAME,
        "resume_ckpt": str(args.resume_ckpt),
        "ctc_loss_weight": args.ctc_loss_weight,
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
