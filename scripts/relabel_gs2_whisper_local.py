#!/usr/bin/env python3
"""Standalone, resumable GS2 Indonesian extraction and Whisper Large v3 Turbo relabeling.

Extracts up to --max-clips 16 kHz mono PCM16 WAV clips from speechcolab/gigaspeech2
and pseudo-labels them locally with transformers AutoModelForSpeechSeq2Seq
(openai/whisper-large-v3-turbo, MIT license, SDPA, bf16/fp16) while preserving
punctuation, capitalization, and digits 0-9. Never uses faster-whisper or PyAV.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import os
import re
import tarfile
import time
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

TARGET_SR = 16000
DEFAULT_MIN_CLIP_SEC = 0.6
DEFAULT_MAX_CLIP_SEC = 16.0
MIN_WHISPER_CHARS = 2
MAX_WHISPER_CHARS_PER_SEC = 35.0
MIN_REPETITION_RUN = 4
WHISPER_MAX_NEW_TOKENS = 160
GS2_MAX_SHARDS = 64

DEFAULT_WORK_DIR = Path("/root/arbo-tiny-v3-work")
DEFAULT_OUT_JSONL = Path("/root/arbo-tiny-v3-work/manifests/gs2_id_whisper_v3_turbo_punct.jsonl")
DEFAULT_WHISPER_MODEL = "openai/whisper-large-v3-turbo"
RAW_MANIFEST_FILENAME = "gs2_id_raw.jsonl"
GS2_WAV_DIRNAME = "gs2_wavs"

_SPACE_RE = re.compile(r"\s+")
_PUNCT_DISALLOWED_RE = re.compile(r"[^A-Za-z0-9.,?!:;' \- %]+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,?!:;])")
_EDGE_APOS_RE = re.compile(r"(?:^|\s)'+|'+(?:\s|$)")
_REPEAT_EDGE_PUNCT = ".,?!:;'-"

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
    # Quotes normalized above are dropped here to keep the ASR charset strictly aligned.
    s = _PUNCT_DISALLOWED_RE.sub(" ", s)
    s = _EDGE_APOS_RE.sub(" ", s)
    s = _SPACE_RE.sub(" ", s).strip()
    s = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", s)
    if not any(ch.isalnum() for ch in s):
        return ""
    return s


def has_repetition_loop(text: str, min_repeat: int = MIN_REPETITION_RUN) -> bool:
    """Detect Whisper hallucination loops where a 1- or 2-word span repeats consecutively."""
    raw_words = text.lower().split()
    words = [w.strip(_REPEAT_EDGE_PUNCT) for w in raw_words]
    words = [w for w in words if w]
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


def filter_whisper_transcript(
    text: str,
    duration: float,
    min_clip_sec: float = DEFAULT_MIN_CLIP_SEC,
    max_clip_sec: float = DEFAULT_MAX_CLIP_SEC,
) -> tuple[str | None, str | None]:
    """Return (cleaned_punct_text, None) if valid, else (None, drop_reason)."""
    if duration < min_clip_sec or duration > max_clip_sec:
        return None, "duration"
    cleaned = clean_punct_text(text)
    if len(cleaned) < MIN_WHISPER_CHARS:
        return None, "empty_or_short"
    if (len(cleaned) / duration) > MAX_WHISPER_CHARS_PER_SEC:
        return None, "chars_per_sec"
    if has_repetition_loop(cleaned, min_repeat=MIN_REPETITION_RUN):
        return None, "repetition"
    return cleaned, None


@dataclass(frozen=True)
class RelabelConfig:
    work_dir: Path
    out_jsonl: Path
    max_clips: int
    max_clip_sec: float
    min_clip_sec: float
    batch_size: int
    num_workers: int
    whisper_model: str
    log_every: int
    force_reextract: bool
    extract_only: bool

    @property
    def raw_manifest(self) -> Path:
        return self.work_dir / "manifests" / RAW_MANIFEST_FILENAME

    @property
    def wav_dir(self) -> Path:
        return self.work_dir / GS2_WAV_DIRNAME

    @property
    def seen_path(self) -> Path:
        return seen_sidecar_path(self.out_jsonl)


@dataclass
class RelabelStats:
    total_candidates: int = 0
    already_seen: int = 0
    processed: int = 0
    kept: int = 0
    errors: int = 0
    drop_reasons: Counter[str] = field(default_factory=Counter)
    elapsed_sec: float = 0.0
    peak_vram_mib: float = 0.0

    def total_dropped(self) -> int:
        return sum(self.drop_reasons.values())

    def top_drop_reason(self) -> str:
        if not self.drop_reasons:
            return "none"
        reason, count = self.drop_reasons.most_common(1)[0]
        return f"{reason}:{count}"


def seen_sidecar_path(out_jsonl: Path) -> Path:
    return Path(f"{out_jsonl}.seen.txt")


def manifest_is_live(manifest_path: Path) -> bool:
    if not manifest_path.is_file() or manifest_path.stat().st_size == 0:
        return False
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                return False
            return Path(str(row.get("audio_filepath", ""))).is_file()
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


def load_seen_paths(out_jsonl: Path, seen_path: Path) -> set[str]:
    """Load processed audio_filepath values from both output JSONL and its .seen.txt sidecar."""
    seen: set[str] = set()
    if out_jsonl.is_file():
        with out_jsonl.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    print(
                        f"[resume] WARNING skipping malformed JSONL line {line_no} in {out_jsonl}",
                        flush=True,
                    )
                    continue
                fp = row.get("audio_filepath")
                if fp:
                    seen.add(str(fp))

    if seen_path.is_file():
        with seen_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                fp = line.strip()
                if fp:
                    seen.add(fp)
    return seen


def select_pending_rows(
    raw_rows: Sequence[dict[str, Any]],
    seen_paths: set[str],
    max_clips: int,
    min_clip_sec: float,
    max_clip_sec: float,
) -> tuple[list[dict[str, Any]], int, int]:
    """Filter duration-eligible candidates up to max_clips, remove seen rows, sort by duration."""
    eligible: list[dict[str, Any]] = []
    dropped_duration = 0
    for row in raw_rows:
        if len(eligible) >= max_clips:
            break
        fp = str(row.get("audio_filepath", "")).strip()
        if not fp:
            continue
        try:
            dur = float(row.get("duration", 0.0))
        except (TypeError, ValueError):
            dropped_duration += 1
            continue
        if dur < min_clip_sec or dur > max_clip_sec:
            dropped_duration += 1
            continue
        eligible.append(row)

    pending: list[dict[str, Any]] = []
    already_seen = 0
    for row in eligible:
        if str(row["audio_filepath"]) in seen_paths:
            already_seen += 1
        else:
            pending.append(row)

    pending.sort(key=lambda r: float(r["duration"]))
    return pending, already_seen, dropped_duration


def resolve_hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        return token
    tok_cache = Path("/root/.cache/huggingface/token")
    if tok_cache.is_file():
        cached = tok_cache.read_text(encoding="utf-8").strip()
        if cached:
            return cached
    return None


def _decode_audio_bytes(raw: bytes) -> tuple[Any, int]:
    import soundfile as sf

    try:
        return sf.read(io.BytesIO(raw), dtype="float32")
    except (RuntimeError, OSError, ValueError):
        import torchaudio

        wav_tensor, sr = torchaudio.load(io.BytesIO(raw))
        return wav_tensor.transpose(0, 1).contiguous().numpy(), int(sr)


def write_pcm16_wav(
    raw_bytes: bytes,
    out_wav: Path,
    *,
    min_clip_sec: float,
    max_clip_sec: float,
) -> float | None:
    import numpy as np
    import soundfile as sf

    samples, sr = _decode_audio_bytes(raw_bytes)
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
    if dur < min_clip_sec or dur > max_clip_sec:
        return None

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), np.clip(samples, -1.0, 1.0), TARGET_SR, subtype="PCM_16")
    return round(dur, 4)


def extract_gs2_id(cfg: RelabelConfig, hf_token: str | None) -> int:
    """Extract up to cfg.max_clips Indonesian clips from GS2 tar shards into cfg.wav_dir."""
    out_manifest = cfg.raw_manifest
    if not cfg.force_reextract and manifest_is_live(out_manifest):
        existing = count_manifest_rows(out_manifest)
        if existing >= cfg.max_clips:
            print(
                f"[data:gs2_id] Reusing cached manifest ({existing} clips): {out_manifest}",
                flush=True,
            )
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
                cleaned = clean_punct_text(parts[1])
                if cleaned:
                    transcripts[parts[0].strip()] = cleaned
    print(
        f"[data:gs2_id] Loaded {len(transcripts)} refined ID transcripts ({time.time() - t0:.1f}s)",
        flush=True,
    )

    cfg.wav_dir.mkdir(parents=True, exist_ok=True)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    tmp_manifest = out_manifest.with_suffix(".tmp.jsonl")
    kept = 0

    with tmp_manifest.open("w", encoding="utf-8") as fh:
        for shard in range(GS2_MAX_SHARDS):
            if kept >= cfg.max_clips:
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
                f"[data:gs2_id] Extracting {shard_name} (kept={kept}/{cfg.max_clips})...",
                flush=True,
            )
            with tarfile.open(tar_path, "r:gz") as tf:
                for member in tf:
                    if kept >= cfg.max_clips:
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
                    wav_path = cfg.wav_dir / f"gs2_{kept:07d}.wav"
                    try:
                        info = sf.info(io.BytesIO(raw))
                        if (
                            info.samplerate == TARGET_SR
                            and info.channels == 1
                            and info.subtype == "PCM_16"
                        ):
                            dur = float(info.frames) / float(info.samplerate)
                            if dur < cfg.min_clip_sec or dur > cfg.max_clip_sec:
                                continue
                            wav_path.write_bytes(raw)
                            dur = round(dur, 4)
                        else:
                            dur_opt = write_pcm16_wav(
                                raw,
                                wav_path,
                                min_clip_sec=cfg.min_clip_sec,
                                max_clip_sec=cfg.max_clip_sec,
                            )
                            if dur_opt is None:
                                continue
                            dur = dur_opt
                    except (RuntimeError, OSError, ValueError):
                        continue

                    row = {
                        "audio_filepath": str(wav_path.resolve()),
                        "duration": dur,
                        "text": text,
                        "lang": "id",
                        "source": "gs2_id",
                    }
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    kept += 1
                    if kept % 5000 == 0:
                        print(
                            f"[data:gs2_id] {kept}/{cfg.max_clips} kept ({time.time() - t0:.1f}s)",
                            flush=True,
                        )

    if kept == 0:
        tmp_manifest.unlink(missing_ok=True)
        raise RuntimeError("0 usable GS2 ID clips extracted from speechcolab/gigaspeech2.")
    tmp_manifest.replace(out_manifest)
    print(
        f"[data:gs2_id] Saved {kept} clips -> {out_manifest} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return kept


def _generate_batch_with_oom_backoff(
    *,
    ready: list[tuple[dict[str, Any], float, Any]],
    processor: Any,
    whisper_model: Any,
    device: str,
    dtype: Any,
    torch_mod: Any,
) -> list[tuple[dict[str, Any], float, str]]:
    """Run greedy Whisper transcription on ready clips, halving batch size on CUDA OOM."""
    results: list[tuple[dict[str, Any], float, str]] = []
    queue: list[list[tuple[dict[str, Any], float, Any]]] = [ready]

    while queue:
        chunk = queue.pop(0)
        try:
            feats = processor(
                [item[2] for item in chunk],
                sampling_rate=TARGET_SR,
                return_tensors="pt",
            )
            in_feats = feats.input_features.to(device=device, dtype=dtype)
            with torch_mod.inference_mode():
                # Avoid passing forced_decoder_ids alongside language/task; transformers 4.57 resolves them directly.
                pred_ids = whisper_model.generate(
                    in_feats,
                    language="indonesian",
                    task="transcribe",
                    max_new_tokens=WHISPER_MAX_NEW_TOKENS,
                    num_beams=1,
                    do_sample=False,
                )
            hyps = processor.batch_decode(pred_ids, skip_special_tokens=True)
            for (row, dur, _), raw_hyp in zip(chunk, hyps):
                results.append((row, dur, raw_hyp))
        except torch_mod.cuda.OutOfMemoryError:
            if torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
            if len(chunk) == 1:
                clip_path = chunk[0][0]["audio_filepath"]
                print(
                    f"[whisper:gs2_id] ERROR CUDA OOM on single clip ({chunk[0][1]:.2f}s): {clip_path}",
                    flush=True,
                )
                raise
            mid = len(chunk) // 2
            print(
                f"[whisper:gs2_id] WARNING CUDA OOM on batch of {len(chunk)}; "
                f"splitting into {mid} + {len(chunk) - mid}",
                flush=True,
            )
            queue.insert(0, chunk[mid:])
            queue.insert(0, chunk[:mid])

    return results


def _print_summary(stats: RelabelStats, out_jsonl: Path) -> None:
    avg_rate = stats.processed / max(1e-3, stats.elapsed_sec)
    out_bytes = out_jsonl.stat().st_size if out_jsonl.is_file() else 0
    if stats.drop_reasons:
        breakdown = ", ".join(f"{k}={v}" for k, v in stats.drop_reasons.most_common())
        print(f"[whisper:gs2_id] Drop breakdown: {breakdown}", flush=True)
    print(
        f"[summary] kept={stats.kept} dropped={stats.total_dropped()} errors={stats.errors} "
        f"elapsed_sec={stats.elapsed_sec:.1f} avg_clips_per_sec={avg_rate:.2f} "
        f"out_jsonl={out_jsonl} bytes={out_bytes}",
        flush=True,
    )


def relabel_with_whisper(cfg: RelabelConfig) -> RelabelStats:
    raw_rows = read_manifest_rows(cfg.raw_manifest)
    if not raw_rows:
        raise RuntimeError(f"Raw GS2 manifest is empty: {cfg.raw_manifest}")

    seen_paths = load_seen_paths(cfg.out_jsonl, cfg.seen_path)
    pending, already_seen, skipped_dur = select_pending_rows(
        raw_rows,
        seen_paths,
        max_clips=cfg.max_clips,
        min_clip_sec=cfg.min_clip_sec,
        max_clip_sec=cfg.max_clip_sec,
    )
    stats = RelabelStats(
        total_candidates=len(pending) + already_seen,
        already_seen=already_seen,
    )
    if skipped_dur:
        print(
            f"[whisper:gs2_id] Skipped {skipped_dur} raw rows outside "
            f"[{cfg.min_clip_sec:.2f}s, {cfg.max_clip_sec:.2f}s]",
            flush=True,
        )
    print(
        f"[resume] candidates={stats.total_candidates} already_seen={already_seen} "
        f"pending={len(pending)} out_jsonl={cfg.out_jsonl}",
        flush=True,
    )
    if not pending:
        _print_summary(stats, cfg.out_jsonl)
        return stats

    import numpy as np
    import soundfile as sf
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    t0 = time.time()
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    if use_cuda:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        torch.cuda.reset_peak_memory_stats()
    else:
        dtype = torch.float32

    print(
        f"[whisper:gs2_id] Loading {cfg.whisper_model} (device={device}, dtype={dtype}, "
        f"attn=sdpa, batch_size={cfg.batch_size}, workers={cfg.num_workers}, "
        f"max_new_tokens={WHISPER_MAX_NEW_TOKENS})",
        flush=True,
    )
    processor = AutoProcessor.from_pretrained(cfg.whisper_model)
    whisper_model = AutoModelForSpeechSeq2Seq.from_pretrained(
        cfg.whisper_model,
        dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    ).to(device)
    whisper_model.eval()

    def _read_wav(path: str) -> tuple[np.ndarray | None, str | None]:
        try:
            audio, sr = sf.read(path, dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != TARGET_SR or audio.size == 0:
                return None, f"unexpected sr={sr} or empty samples"
            return audio, None
        except (OSError, RuntimeError, ValueError) as exc:
            return None, str(exc)

    cfg.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    cfg.seen_path.parent.mkdir(parents=True, exist_ok=True)

    err_logged = 0
    next_log_at = cfg.log_every
    total_pending = len(pending)

    try:
        with (
            cfg.out_jsonl.open("a", encoding="utf-8") as out_fh,
            cfg.seen_path.open("a", encoding="utf-8") as seen_fh,
            ThreadPoolExecutor(max_workers=cfg.num_workers) as pool,
        ):
            for start in range(0, total_pending, cfg.batch_size):
                batch = pending[start : start + cfg.batch_size]
                paths = [str(r["audio_filepath"]) for r in batch]
                reads = list(pool.map(_read_wav, paths))

                ready: list[tuple[dict[str, Any], float, Any]] = []
                for row, (audio, err) in zip(batch, reads):
                    if audio is None:
                        stats.errors += 1
                        if err_logged < 5:
                            print(
                                f"[whisper:gs2_id] Audio read error for {row['audio_filepath']}: {err}",
                                flush=True,
                            )
                            err_logged += 1
                        continue
                    ready.append((row, float(row["duration"]), audio))

                if ready:
                    decoded = _generate_batch_with_oom_backoff(
                        ready=ready,
                        processor=processor,
                        whisper_model=whisper_model,
                        device=device,
                        dtype=dtype,
                        torch_mod=torch,
                    )
                    for row, dur, raw_hyp in decoded:
                        fp = str(row["audio_filepath"])
                        cleaned, drop_reason = filter_whisper_transcript(
                            raw_hyp,
                            dur,
                            min_clip_sec=cfg.min_clip_sec,
                            max_clip_sec=cfg.max_clip_sec,
                        )
                        if drop_reason is not None:
                            stats.drop_reasons[drop_reason] += 1
                        else:
                            out_row = {
                                "audio_filepath": fp,
                                "duration": dur,
                                "text": cleaned,
                                "lang": "id",
                                "source": "gs2_id_whisper_v3_turbo",
                                "raw_text": raw_hyp,
                            }
                            out_fh.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                            stats.kept += 1
                        seen_fh.write(fp + "\n")

                out_fh.flush()
                seen_fh.flush()
                stats.processed += len(batch)

                if stats.processed >= next_log_at or stats.processed == total_pending:
                    elapsed = max(1e-3, time.time() - t0)
                    rate = stats.processed / elapsed
                    remaining = max(0, total_pending - stats.processed)
                    eta_min = (remaining / rate) / 60.0 if rate > 0 else 0.0
                    peak_mib = (
                        torch.cuda.max_memory_allocated() / (1024 * 1024) if use_cuda else 0.0
                    )
                    stats.peak_vram_mib = max(stats.peak_vram_mib, peak_mib)
                    vram_str = f"{peak_mib:.0f}MiB" if use_cuda else "cpu"
                    print(
                        f"[whisper:gs2_id] {stats.processed}/{total_pending} "
                        f"| kept={stats.kept} dropped={stats.total_dropped()} "
                        f"(top={stats.top_drop_reason()}) errors={stats.errors} "
                        f"| {rate:.2f} clips/s | ETA={eta_min:.1f}m | peak_vram={vram_str}",
                        flush=True,
                    )
                    while next_log_at <= stats.processed:
                        next_log_at += cfg.log_every
    finally:
        stats.elapsed_sec = round(time.time() - t0, 1)
        if use_cuda:
            stats.peak_vram_mib = max(
                stats.peak_vram_mib,
                torch.cuda.max_memory_allocated() / (1024 * 1024),
            )
        del processor
        del whisper_model
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    _print_summary(stats, cfg.out_jsonl)
    return stats


def parse_args(argv: Sequence[str] | None = None) -> RelabelConfig:
    p = argparse.ArgumentParser(
        description=(
            "Extract Indonesian GS2 clips and pseudo-label them locally with "
            "transformers openai/whisper-large-v3-turbo (punctuated, cased, digits 0-9)."
        )
    )
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p.add_argument("--out-jsonl", type=Path, default=DEFAULT_OUT_JSONL)
    p.add_argument("--max-clips", type=int, default=20000)
    p.add_argument("--max-clip-sec", type=float, default=DEFAULT_MAX_CLIP_SEC)
    p.add_argument("--min-clip-sec", type=float, default=DEFAULT_MIN_CLIP_SEC)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--whisper-model", type=str, default=DEFAULT_WHISPER_MODEL)
    p.add_argument("--log-every", type=int, default=256)
    p.add_argument("--force-reextract", action="store_true", default=False)
    p.add_argument("--extract-only", action="store_true", default=False)
    ns = p.parse_args(argv)

    if ns.max_clips <= 0:
        p.error("--max-clips must be > 0")
    if ns.min_clip_sec <= 0:
        p.error("--min-clip-sec must be > 0")
    if ns.max_clip_sec < ns.min_clip_sec:
        p.error("--max-clip-sec must be >= --min-clip-sec")
    if ns.batch_size < 1:
        p.error("--batch-size must be >= 1")
    if ns.num_workers < 1:
        p.error("--num-workers must be >= 1")
    if ns.log_every < 1:
        p.error("--log-every must be >= 1")

    return RelabelConfig(
        work_dir=ns.work_dir,
        out_jsonl=ns.out_jsonl,
        max_clips=ns.max_clips,
        max_clip_sec=ns.max_clip_sec,
        min_clip_sec=ns.min_clip_sec,
        batch_size=ns.batch_size,
        num_workers=ns.num_workers,
        whisper_model=ns.whisper_model,
        log_every=ns.log_every,
        force_reextract=ns.force_reextract,
        extract_only=ns.extract_only,
    )


def main(argv: Sequence[str] | None = None) -> int:
    cfg = parse_args(argv)
    hf_token = resolve_hf_token()
    extracted = extract_gs2_id(cfg, hf_token=hf_token)
    if cfg.extract_only:
        raw_bytes = cfg.raw_manifest.stat().st_size if cfg.raw_manifest.is_file() else 0
        print(
            f"[extract-only] raw_clips={extracted} raw_manifest={cfg.raw_manifest} bytes={raw_bytes}",
            flush=True,
        )
        return 0
    relabel_with_whisper(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
