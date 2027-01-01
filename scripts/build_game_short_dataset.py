#!/usr/bin/env python3
"""Build short game-command train/eval 16 kHz datasets using local Piper voices."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

try:
    from scipy.signal import resample_poly as _scipy_resample_poly
except ImportError:
    _scipy_resample_poly = None

TARGET_SR = 16000
MIN_TRAIN_SEC = 0.80
MAX_CLIP_SEC = 12.0
NOISE_W_SCALE = 0.8
DEFAULT_WORK_DIR = Path("/root/arbo-tiny-game-work")
DEFAULT_COMMANDS_FILE = Path("/mnt/e/test/arbo-tstt-id/data/game_commands_id_v1.txt")
DEFAULT_NEGATIVES_FILE = Path("/mnt/e/test/arbo-tstt-id/data/game_negatives_id_v1.txt")


@dataclass(frozen=True)
class VoiceSpec:
    name: str
    model_path: Path


@dataclass(frozen=True)
class LexiconEntry:
    category: str
    phrase: str


@dataclass(frozen=True)
class TrainVariantSpec:
    length_range: tuple[float, float]
    noise_range: tuple[float, float]
    pad_range: tuple[float, float]
    gain_range: tuple[float, float]
    noise_prob: float
    snr_range: tuple[float, float]


@dataclass(frozen=True)
class EvalProfile:
    name: str
    subdir: str
    manifest_name: str
    length_scale: float
    noise_scale: float
    pad_sec: float
    peak_norm: float
    snr_db: float | None
    is_neg: bool = False


TRAIN_VOICES: tuple[VoiceSpec, ...] = (
    VoiceSpec("nina", Path("/mnt/e/test/tts-test/piper-id-22k/models/nina_22k_final/id_ID-nina-medium.onnx")),
    VoiceSpec("ninach", Path("/mnt/e/test/tts-test/piper-id-22k/models/nina_cheerful_22k_best/id_ID-nina_cheerful-medium.onnx")),
    VoiceSpec("omar", Path("/mnt/e/test/tts-test/piper-id-22k/models/omar_22k_best/id_ID-omar-medium.onnx")),
    VoiceSpec("arbonina", Path("/mnt/e/test/tts-test/arboTTS/arbotts_v3_nina_fp32.onnx")),
    VoiceSpec("arboomar", Path("/mnt/e/test/tts-test/arboTTS/arbotts_v3_omar_fp32.onnx")),
)

HELD_OUT_EVAL_VOICE = VoiceSpec(
    "news",
    Path("/mnt/e/test/tts-test/supertonic-bima/models/piper_id/id_ID-news_tts-medium.onnx"),
)

TRAIN_VARIANTS: tuple[TrainVariantSpec, ...] = (
    TrainVariantSpec(
        length_range=(0.80, 0.98),
        noise_range=(0.55, 0.78),
        pad_range=(0.12, 0.45),
        gain_range=(0.65, 1.15),
        noise_prob=0.40,
        snr_range=(12.0, 25.0),
    ),
    TrainVariantSpec(
        length_range=(0.95, 1.22),
        noise_range=(0.60, 0.85),
        pad_range=(0.06, 0.55),
        gain_range=(0.50, 1.20),
        noise_prob=0.60,
        snr_range=(8.0, 22.0),
    ),
)

EVAL_PROFILES: tuple[EvalProfile, ...] = (
    EvalProfile("clean", "eval_news_clean", "eval_game_pos_news_clean.jsonl", 1.0, 0.667, 0.25, 0.85, None),
    EvalProfile("raw", "eval_news_raw", "eval_game_pos_news_raw.jsonl", 1.0, 0.667, 0.0, 0.85, None),
    EvalProfile("noisy", "eval_news_noisy", "eval_game_pos_news_noisy.jsonl", 0.85, 0.75, 0.20, 0.85, 12.0),
    EvalProfile("neg", "eval_news_neg", "eval_game_neg_news.jsonl", 1.0, 0.667, 0.25, 0.85, None, is_neg=True),
)


def _assert_no_speaker_leak(train_voices: Sequence[VoiceSpec], eval_voice: VoiceSpec) -> None:
    for v in train_voices:
        if v.name == eval_voice.name or v.model_path.resolve() == eval_voice.model_path.resolve():
            raise ValueError(f"Held-out eval voice {eval_voice.name!r} must not appear in train voices")


def _clean_phrase(text: str) -> str:
    return " ".join(text.strip().lower().split())


def load_lexicon(path: Path) -> list[LexiconEntry]:
    seen: set[str] = set()
    entries: list[LexiconEntry] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "|" not in line:
            raise ValueError(f"Invalid lexicon line (expected category|phrase): {raw!r}")
        cat, phrase = line.split("|", 1)
        cat_clean = cat.strip()
        phrase_clean = _clean_phrase(phrase)
        if not cat_clean or not phrase_clean or phrase_clean in seen:
            continue
        seen.add(phrase_clean)
        entries.append(LexiconEntry(cat_clean, phrase_clean))
    return entries


def load_negatives(path: Path) -> list[str]:
    seen: set[str] = set()
    items: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = _clean_phrase(raw)
        if not line or line.startswith("#") or line in seen:
            continue
        seen.add(line)
        items.append(line)
    return items


def _det_rng(seed: int, *parts: object) -> random.Random:
    digest = hashlib.blake2b(f"{seed}|{'|'.join(map(str, parts))}".encode("utf-8"), digest_size=8).digest()
    return random.Random(int.from_bytes(digest, "little"))


def _np_rng_from(rng: random.Random) -> np.random.Generator:
    return np.random.default_rng(rng.getrandbits(64))


def resample_to_target(audio: np.ndarray, src_sr: int, dst_sr: int = TARGET_SR) -> np.ndarray:
    if audio.size == 0 or src_sr == dst_sr:
        return audio.astype(np.float32, copy=False)
    if _scipy_resample_poly is not None:
        g = math.gcd(src_sr, dst_sr)
        return _scipy_resample_poly(audio, dst_sr // g, src_sr // g).astype(np.float32, copy=False)
    new_len = max(1, int(round(audio.size * dst_sr / src_sr)))
    x_old = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def peak_normalize(audio: np.ndarray, peak: float) -> np.ndarray:
    if audio.size == 0:
        return audio
    max_abs = float(np.max(np.abs(audio)))
    if max_abs > 1e-6:
        return (audio * (peak / max_abs)).astype(np.float32)
    return audio.astype(np.float32, copy=False)


def pad_silence(audio: np.ndarray, left_s: float, right_s: float, *, min_total_s: float = 0.0) -> np.ndarray:
    left_n = max(0, int(round(left_s * TARGET_SR)))
    right_n = max(0, int(round(right_s * TARGET_SR)))
    min_n = int(round(min_total_s * TARGET_SR))
    if audio.size + left_n + right_n < min_n:
        deficit = min_n - (audio.size + left_n + right_n)
        add_l = deficit // 2
        left_n += add_l
        right_n += deficit - add_l
    out = np.pad(audio, (left_n, right_n), mode="constant").astype(np.float32, copy=False)
    max_n = int(round(MAX_CLIP_SEC * TARGET_SR))
    if out.size > max_n:
        excess = out.size - max_n
        trim_l = min(left_n, excess // 2)
        trim_r = min(right_n, excess - trim_l)
        out = out[trim_l : out.size - trim_r if trim_r else out.size]
    return out


def add_white_noise_snr(audio: np.ndarray, snr_db: float, rng: random.Random) -> np.ndarray:
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    if rms < 1e-6:
        return audio
    noise_rms = rms / (10.0 ** (snr_db / 20.0))
    noise = _np_rng_from(rng).standard_normal(audio.size, dtype=np.float32) * np.float32(noise_rms)
    return np.clip(audio + noise, -0.99, 0.99).astype(np.float32)


def is_valid_wav(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= 44:
        return False
    try:
        with wave.open(str(path), "rb") as wf:
            return (
                wf.getnchannels() == 1
                and wf.getsampwidth() == 2
                and wf.getframerate() == TARGET_SR
                and wf.getnframes() > 0
            )
    except (wave.Error, OSError, EOFError):
        return False


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def write_pcm16_wav_atomic(path: Path, audio: np.ndarray, sr: int = TARGET_SR) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.round(audio * 32767.0), -32768, 32767).astype("<i2")
    tmp = path.with_suffix(".wav.tmp")
    with wave.open(str(tmp), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    os.replace(tmp, path)
    return pcm.size / float(sr)


def _load_piper_voice(model_path: Path):
    try:
        from piper_tts import PiperVoice, SynthesisConfig
    except ImportError:
        from piper import PiperVoice, SynthesisConfig
    if not model_path.is_file():
        raise FileNotFoundError(f"Piper model not found: {model_path}")
    return PiperVoice.load(str(model_path)), SynthesisConfig


def _synthesize_16k(voice, syn_cfg_cls, text: str, length_scale: float, noise_scale: float) -> np.ndarray:
    cfg = syn_cfg_cls(
        length_scale=length_scale,
        noise_scale=noise_scale,
        noise_w_scale=NOISE_W_SCALE,
    )
    chunks: list[np.ndarray] = []
    src_sr = TARGET_SR
    for chunk in voice.synthesize(text, syn_config=cfg):
        src_sr = int(chunk.sample_rate)
        arr = np.asarray(chunk.audio_float_array, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if arr.size > 0:
            chunks.append(arr)
    if not chunks:
        raise RuntimeError(f"Piper synthesized empty audio for {text!r}")
    return resample_to_target(np.concatenate(chunks), src_sr, TARGET_SR)


def _augment_train_audio(audio: np.ndarray, rng: random.Random, spec: TrainVariantSpec) -> np.ndarray:
    left_s = rng.uniform(*spec.pad_range)
    right_s = rng.uniform(*spec.pad_range)
    out = pad_silence(audio, left_s, right_s, min_total_s=MIN_TRAIN_SEC)
    gain = rng.uniform(*spec.gain_range)
    out = out * np.float32(gain)
    if rng.random() < spec.noise_prob:
        out = add_white_noise_snr(out, rng.uniform(*spec.snr_range), rng)
    return np.clip(out, -0.99, 0.99).astype(np.float32)


def _write_manifest(path: Path, rows: Sequence[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _build_train_split(
    *,
    entries: Sequence[LexiconEntry],
    voices: Sequence[VoiceSpec],
    wav_dir: Path,
    split_name: str,
    n_variants: int,
    seed: int,
) -> tuple[list[dict[str, object]], int, int]:
    rows: list[dict[str, object]] = []
    synthesized = 0
    skipped = 0

    for voice_spec in voices:
        voice = None
        syn_cfg_cls = None
        t_v = time.perf_counter()
        v_synth = 0
        for idx, entry in enumerate(entries):
            for var_idx in range(n_variants):
                out_path = wav_dir / f"{voice_spec.name}_{idx:04d}_v{var_idx}.wav"
                rng = _det_rng(seed, split_name, voice_spec.name, idx, var_idx)
                vspec = TRAIN_VARIANTS[var_idx % len(TRAIN_VARIANTS)]
                length_scale = rng.uniform(*vspec.length_range)
                noise_scale = rng.uniform(*vspec.noise_range)
                if is_valid_wav(out_path):
                    dur = wav_duration(out_path)
                    skipped += 1
                else:
                    if voice is None:
                        voice, syn_cfg_cls = _load_piper_voice(voice_spec.model_path)
                    raw = _synthesize_16k(voice, syn_cfg_cls, entry.phrase, length_scale, noise_scale)
                    aug = _augment_train_audio(raw, rng, vspec)
                    dur = write_pcm16_wav_atomic(out_path, aug, TARGET_SR)
                    synthesized += 1
                    v_synth += 1
                rows.append(
                    {
                        "audio_filepath": str(out_path),
                        "duration": round(dur, 4),
                        "text": entry.phrase,
                        "category": entry.category,
                        "voice": voice_spec.name,
                        "split": split_name,
                        "variant": var_idx,
                    }
                )
        del voice
        print(
            f"[{split_name}] voice={voice_spec.name} synth={v_synth} "
            f"total={len(entries) * n_variants} elapsed={time.perf_counter() - t_v:.1f}s",
            flush=True,
        )
    return rows, synthesized, skipped


def _build_eval_news(
    *,
    pos_entries: Sequence[LexiconEntry],
    neg_entries: Sequence[LexiconEntry],
    wav_root: Path,
    manifest_dir: Path,
    seed: int,
) -> tuple[dict[str, list[dict[str, object]]], int, int]:
    voice = None
    syn_cfg_cls = None
    synthesized = 0
    skipped = 0
    by_profile: dict[str, list[dict[str, object]]] = {p.name: [] for p in EVAL_PROFILES}
    clean_p, raw_p, noisy_p, neg_p = EVAL_PROFILES

    for idx, entry in enumerate(pos_entries):
        clean_path = wav_root / clean_p.subdir / f"{HELD_OUT_EVAL_VOICE.name}_{idx:04d}.wav"
        raw_path = wav_root / raw_p.subdir / f"{HELD_OUT_EVAL_VOICE.name}_{idx:04d}.wav"
        need_clean = not is_valid_wav(clean_path)
        need_raw = not is_valid_wav(raw_path)

        # Synthesize once so clean and raw differ strictly by L/R silence padding.
        if need_clean or need_raw:
            if voice is None:
                voice, syn_cfg_cls = _load_piper_voice(HELD_OUT_EVAL_VOICE.model_path)
            base = _synthesize_16k(voice, syn_cfg_cls, entry.phrase, clean_p.length_scale, clean_p.noise_scale)
            base = peak_normalize(base, clean_p.peak_norm)
            if need_clean:
                write_pcm16_wav_atomic(clean_path, pad_silence(base, clean_p.pad_sec, clean_p.pad_sec), TARGET_SR)
                synthesized += 1
            if need_raw:
                write_pcm16_wav_atomic(raw_path, base, TARGET_SR)
                synthesized += 1
        else:
            skipped += 2

        for prof, p_path in ((clean_p, clean_path), (raw_p, raw_path)):
            by_profile[prof.name].append(
                {
                    "audio_filepath": str(p_path),
                    "duration": round(wav_duration(p_path), 4),
                    "text": entry.phrase,
                    "category": entry.category,
                    "voice": HELD_OUT_EVAL_VOICE.name,
                    "split": f"eval_{prof.name}",
                }
            )

        noisy_path = wav_root / noisy_p.subdir / f"{HELD_OUT_EVAL_VOICE.name}_{idx:04d}.wav"
        if is_valid_wav(noisy_path):
            skipped += 1
        else:
            if voice is None:
                voice, syn_cfg_cls = _load_piper_voice(HELD_OUT_EVAL_VOICE.model_path)
            rng = _det_rng(seed, "eval_noisy", HELD_OUT_EVAL_VOICE.name, idx)
            noisy = _synthesize_16k(voice, syn_cfg_cls, entry.phrase, noisy_p.length_scale, noisy_p.noise_scale)
            noisy = peak_normalize(noisy, noisy_p.peak_norm)
            noisy = pad_silence(noisy, noisy_p.pad_sec, noisy_p.pad_sec)
            if noisy_p.snr_db is not None:
                noisy = add_white_noise_snr(noisy, noisy_p.snr_db, rng)
            write_pcm16_wav_atomic(noisy_path, noisy, TARGET_SR)
            synthesized += 1

        by_profile[noisy_p.name].append(
            {
                "audio_filepath": str(noisy_path),
                "duration": round(wav_duration(noisy_path), 4),
                "text": entry.phrase,
                "category": entry.category,
                "voice": HELD_OUT_EVAL_VOICE.name,
                "split": f"eval_{noisy_p.name}",
            }
        )

    for idx, entry in enumerate(neg_entries):
        neg_path = wav_root / neg_p.subdir / f"{HELD_OUT_EVAL_VOICE.name}_{idx:04d}.wav"
        if is_valid_wav(neg_path):
            skipped += 1
        else:
            if voice is None:
                voice, syn_cfg_cls = _load_piper_voice(HELD_OUT_EVAL_VOICE.model_path)
            neg_audio = _synthesize_16k(voice, syn_cfg_cls, entry.phrase, neg_p.length_scale, neg_p.noise_scale)
            neg_audio = peak_normalize(neg_audio, neg_p.peak_norm)
            neg_audio = pad_silence(neg_audio, neg_p.pad_sec, neg_p.pad_sec)
            write_pcm16_wav_atomic(neg_path, neg_audio, TARGET_SR)
            synthesized += 1

        by_profile[neg_p.name].append(
            {
                "audio_filepath": str(neg_path),
                "duration": round(wav_duration(neg_path), 4),
                "text": entry.phrase,
                "category": entry.category,
                "voice": HELD_OUT_EVAL_VOICE.name,
                "split": "eval_neg",
            }
        )

    for prof in EVAL_PROFILES:
        _write_manifest(manifest_dir / prof.manifest_name, by_profile[prof.name])
    return by_profile, synthesized, skipped


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build short game-command train/eval datasets with Piper TTS.")
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p.add_argument("--commands-file", type=Path, default=DEFAULT_COMMANDS_FILE)
    p.add_argument("--negatives-file", type=Path, default=DEFAULT_NEGATIVES_FILE)
    p.add_argument("--train-variants", type=int, default=2)
    p.add_argument("--max-phrases", type=int, default=0, help="Limit phrases per lexicon (for smoke tests).")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.train_variants < 1:
        raise ValueError("--train-variants must be >= 1")
    _assert_no_speaker_leak(TRAIN_VOICES, HELD_OUT_EVAL_VOICE)

    t0 = time.perf_counter()
    pos_entries = load_lexicon(args.commands_file)
    neg_phrases = load_negatives(args.negatives_file)
    if args.max_phrases > 0:
        pos_entries = pos_entries[: args.max_phrases]
        neg_phrases = neg_phrases[: args.max_phrases]
    neg_entries = [LexiconEntry("neg", p) for p in neg_phrases]

    resample_backend = "scipy.signal.resample_poly" if _scipy_resample_poly is not None else "numpy.interp"
    print(
        f"[init] pos={len(pos_entries)} neg={len(neg_entries)} train_voices={len(TRAIN_VOICES)} "
        f"held_out={HELD_OUT_EVAL_VOICE.name} variants={args.train_variants} resample={resample_backend}",
        flush=True,
    )

    wav_root = args.work_dir / "wavs"
    manifest_dir = args.work_dir / "manifests"

    train_pos_rows, s1, k1 = _build_train_split(
        entries=pos_entries,
        voices=TRAIN_VOICES,
        wav_dir=wav_root / "train_pos",
        split_name="train_pos",
        n_variants=args.train_variants,
        seed=args.seed,
    )
    _write_manifest(manifest_dir / "train_game_pos.jsonl", train_pos_rows)

    train_neg_rows, s2, k2 = _build_train_split(
        entries=neg_entries,
        voices=TRAIN_VOICES,
        wav_dir=wav_root / "train_neg",
        split_name="train_neg",
        n_variants=args.train_variants,
        seed=args.seed,
    )
    _write_manifest(manifest_dir / "train_game_neg.jsonl", train_neg_rows)

    eval_by_prof, s3, k3 = _build_eval_news(
        pos_entries=pos_entries,
        neg_entries=neg_entries,
        wav_root=wav_root,
        manifest_dir=manifest_dir,
        seed=args.seed,
    )

    all_splits: dict[str, list[dict[str, object]]] = {
        "train_pos": train_pos_rows,
        "train_neg": train_neg_rows,
        **{f"eval_news_{k}": v for k, v in eval_by_prof.items()},
    }
    stats = {
        name: {
            "clips": len(rows),
            "duration_sec": round(sum(float(r["duration"]) for r in rows), 2),
        }
        for name, rows in all_splits.items()
    }
    total_clips = sum(v["clips"] for v in stats.values())
    total_dur = sum(v["duration_sec"] for v in stats.values())
    elapsed = time.perf_counter() - t0
    summary = {
        "work_dir": str(args.work_dir),
        "resample_backend": resample_backend,
        "train_voices": [v.name for v in TRAIN_VOICES],
        "held_out_eval_voice": HELD_OUT_EVAL_VOICE.name,
        "synthesized": s1 + s2 + s3,
        "skipped_existing": k1 + k2 + k3,
        "total_clips": total_clips,
        "total_duration_sec": round(total_dur, 2),
        "elapsed_sec": round(elapsed, 2),
        "splits": stats,
    }
    summary_path = manifest_dir / "build_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_tmp = summary_path.with_suffix(".json.tmp")
    summary_tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(summary_tmp, summary_path)

    print("\n=== Dataset Summary ===")
    for name, info in stats.items():
        print(f"  {name:<18} clips={info['clips']:5d}  dur={info['duration_sec']:7.1f}s ({info['duration_sec']/60:.2f}m)")
    print(
        f"  {'TOTAL':<18} clips={total_clips:5d}  dur={total_dur:7.1f}s ({total_dur/60:.2f}m)  "
        f"synth={summary['synthesized']} skipped={summary['skipped_existing']} elapsed={elapsed:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
