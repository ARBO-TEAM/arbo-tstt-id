#!/usr/bin/env python3
"""Tier 0 Nano FastConformer-CTC distillation trainer (v6 teacher -> tstt-compatible student).

Trains a small NeMo EncDecCTCModelBPE (dw_striding x8, rel_pos) sharing the exact 1,024-token
lowercase digit-preserving SentencePiece BPE vocabulary from v6, optionally distilling CTC
logits from a frozen v6 hybrid TDT/CTC teacher checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

TARGET_SR = 16000
MAX_ID_INT = 999_999_999
MAX_TSTT_LAYERS = 32
MAX_TSTT_KSZ = 255
DEFAULT_TEACHER_NEMO = Path("/root/arbo-v6-eval/polish_ctc_r2/v6_ctc_r2_soup_50_50.nemo")
DEFAULT_WORK_DIR = Path("/root/arbo-nano-work")
DEFAULT_VAL_MANIFEST = Path("/root/arbo-tiny-v3-work/manifests/val_id_manifest.json")
DEFAULT_TSTT_REPO = Path("/root/tstt-src")
DEFAULT_GS2_MANIFEST = Path("/root/arbo-tiny-v3-work/manifests/gs2_id_whisper_v3_turbo_punct.jsonl")
DEFAULT_CV11_MANIFEST = Path("/root/arbo-tiny-v3-work/manifests/cv11_id_train.jsonl")
DEFAULT_YODAS_MANIFEST = Path("/root/yodas3-probe/manifests/yodas3_pure_tiny_noleak.jsonl")
DEFAULT_FLEURS_MANIFEST = Path("/root/arbo-tiny-v3-work/manifests/fleurs_id_train.jsonl")
DEFAULT_LIBRI_8K_MANIFEST = Path("/root/arbo-bi-acc-v2-local/manifests/libri_en_train_8k.jsonl")
DEFAULT_LIBRI_24K_MANIFEST = Path("/root/arbo-v6-eval/polish_ctc_r2/libri_100_24k.jsonl")

REQUIRED_PREPROCESSOR_CFG = {
    "sample_rate": 16000,
    "features": 80,
    "n_fft": 512,
    "window_size": 0.025,
    "window_stride": 0.01,
    "window": "hann",
    "normalize": "per_feature",
    "frame_splicing": 1,
    "pad_to": 0,
}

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
_DIGIT_RE = re.compile(r"[0-9]")
_V6_ALLOWED_RE = re.compile(r"[^a-z0-9'\s]+")
_ALPHA_ALLOWED_RE = re.compile(r"[^a-z'\s]+")
_SPACE_RE = re.compile(r"\s+")
_EDGE_APOS_RE = re.compile(r"(?:(?<=^)|(?<=\s))'+|'+(?=\s|$)")
_WHITESPACE_CTRL_TABLE = str.maketrans({"\t": " ", "\r": " ", "\n": " ", "\u00a0": " "})
_NORM_CHAR_TABLE = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201b": "'",
        "\u02bc": "'",
        "`": "'",
        "-": " ",
        "\u2010": " ",
        "\u2011": " ",
        "\u2012": " ",
        "\u2013": " ",
        "\u2014": " ",
        "\u2212": " ",
    }
)


# ---------------------------------------------------------------------------
# Pure Text Normalization & Metrics (exact parity with train_bi_tdt_v6.py)
# ---------------------------------------------------------------------------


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


def _fold_ascii_lower(text: str) -> str:
    s = text.translate(_WHITESPACE_CTRL_TABLE)
    s = "".join(ch for ch in s if unicodedata.category(ch) not in ("Cc", "Cf"))
    s = unicodedata.normalize("NFKC", s)
    s = s.translate(_NORM_CHAR_TABLE)
    decomposed = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return s.lower()


def normalize_v6_text(text: str) -> str:
    """Lowercase and strip punctuation while keeping ASCII digits 0-9 and contractions (')."""
    if not text:
        return ""
    s = _fold_ascii_lower(text)
    s = _V6_ALLOWED_RE.sub(" ", s)
    s = _EDGE_APOS_RE.sub(" ", s)
    return _SPACE_RE.sub(" ", s).strip()


def normalize_id_numwords(text: str) -> str:
    """Normalize Indonesian text converting digits to words for v4/v5 apples-to-apples eval."""
    if not text:
        return ""
    s = text.translate(_WHITESPACE_CTRL_TABLE)
    s = "".join(ch for ch in s if unicodedata.category(ch) not in ("Cc", "Cf"))
    s = unicodedata.normalize("NFKC", s)
    s = s.translate(_NORM_CHAR_TABLE)
    decomposed = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn").lower()
    s = _ID_THOUSANDS_RE.sub(_replace_id_thousands, s)
    s = _INT_TOKEN_RE.sub(_replace_id_int, s)
    s = _ALPHA_ALLOWED_RE.sub(" ", s)
    s = _EDGE_APOS_RE.sub(" ", s)
    return _SPACE_RE.sub(" ", s).strip()


def normalize_id_no_digit(text: str) -> str:
    """Normalize Indonesian text to [a-z' ] dropping digits for non-digit eval subset."""
    if not text:
        return ""
    s = _fold_ascii_lower(text)
    s = _ALPHA_ALLOWED_RE.sub(" ", s)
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


def compute_wer_cer(refs: Sequence[str], hyps: Sequence[str]) -> dict[str, Any]:
    word_edits = 0
    word_total = 0
    char_edits = 0
    char_total = 0
    for ref, hyp in zip(refs, hyps):
        r_words = ref.split()
        h_words = hyp.split()
        word_edits += _levenshtein(r_words, h_words)
        word_total += len(r_words)
        char_edits += _levenshtein(list(ref), list(hyp))
        char_total += len(ref)
    return {
        "wer": (word_edits / word_total) if word_total else 0.0,
        "cer": (char_edits / char_total) if char_total else 0.0,
        "word_edits": word_edits,
        "word_total": word_total,
        "char_edits": char_edits,
        "char_total": char_total,
    }


def validate_tstt_student_dims(
    *,
    d_model: int,
    n_layers: int,
    n_heads: int,
    conv_kernel_size: int,
    subsampling_conv_channels: int,
    ff_expansion_factor: int = 4,
) -> None:
    """Assert student architecture invariants required by spelabs-ai/tstt convert.py and model.c."""
    if not (1 <= n_layers <= MAX_TSTT_LAYERS):
        raise ValueError(f"n_layers must be in 1..{MAX_TSTT_LAYERS}, got {n_layers}")
    if not (4 <= d_model <= 4096) or d_model % 4 != 0:
        raise ValueError(f"d_model must be in 4..4096 and divisible by 4, got {d_model}")
    if not (1 <= n_heads <= d_model) or d_model % n_heads != 0:
        raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
    if (d_model // n_heads) % 4 != 0:
        raise ValueError(f"head dim d_model//n_heads ({d_model // n_heads}) must be divisible by 4")
    if not (1 <= conv_kernel_size <= MAX_TSTT_KSZ) or conv_kernel_size % 2 == 0:
        raise ValueError(f"conv_kernel_size must be odd in 1..{MAX_TSTT_KSZ}, got {conv_kernel_size}")
    if not (16 <= subsampling_conv_channels <= 4096) or subsampling_conv_channels % 16 != 0:
        raise ValueError(
            f"subsampling_conv_channels must be in 16..4096 and divisible by 16 for dw_striding, "
            f"got {subsampling_conv_channels}"
        )
    dff = d_model * ff_expansion_factor
    if not (4 <= dff <= 65536) or dff % 4 != 0:
        raise ValueError(f"dff ({dff}) must be in 4..65536 and divisible by 4")


def ctc_greedy_collapse(ids: Sequence[int], blank_id: int) -> list[int]:
    out: list[int] = []
    prev = -1
    for tok in ids:
        if tok != prev and tok != blank_id:
            out.append(int(tok))
        prev = tok
    return out


# ---------------------------------------------------------------------------
# Archive & Manifest Helpers
# ---------------------------------------------------------------------------


def _safe_extract_tar(tar: tarfile.TarFile, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    for member in tar.getmembers():
        target = (root / member.name).resolve()
        if not str(target).startswith(str(root) + os.sep) and target != root:
            raise RuntimeError(f"Unsafe tar member path: {member.name}")
    tar.extractall(path=root)


def extract_teacher_tokenizer(teacher_nemo: Path, tok_dir: Path) -> tuple[Path, list[str]]:
    """Extract tokenizer.model, tokenizer.vocab, vocab.txt and exact vocab list from teacher .nemo."""
    import yaml

    if not teacher_nemo.is_file():
        raise FileNotFoundError(f"Teacher .nemo not found: {teacher_nemo}")
    tok_dir.mkdir(parents=True, exist_ok=True)

    wanted = {
        "tokenizer.model": tok_dir / "tokenizer.model",
        "tokenizer.vocab": tok_dir / "tokenizer.vocab",
        "vocab.txt": tok_dir / "vocab.txt",
    }
    found: set[str] = set()
    model_cfg: dict[str, Any] = {}

    with tarfile.open(teacher_nemo, "r:*") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            base = Path(member.name).name
            if base == "model_config.yaml":
                fh = tar.extractfile(member)
                if fh is not None:
                    model_cfg = yaml.safe_load(fh.read().decode("utf-8"))
                continue
            for suffix, dst in wanted.items():
                if base == suffix or base.endswith(f"_{suffix}"):
                    fh = tar.extractfile(member)
                    if fh is None:
                        continue
                    dst.write_bytes(fh.read())
                    found.add(suffix)

    missing = sorted(set(wanted.keys()) - found)
    if missing:
        raise RuntimeError(f"Missing tokenizer files in {teacher_nemo}: {missing}")

    if "aux_ctc" in model_cfg and isinstance(model_cfg["aux_ctc"], dict):
        vocab = list((model_cfg["aux_ctc"].get("decoder") or {}).get("vocabulary") or [])
    else:
        vocab = list((model_cfg.get("decoder") or {}).get("vocabulary") or [])
    if not vocab:
        vocab = [line.rstrip("\n") for line in wanted["vocab.txt"].read_text(encoding="utf-8").splitlines()]
    if not vocab:
        raise RuntimeError(f"Could not extract vocabulary list from {teacher_nemo}")
    return tok_dir, vocab


def read_manifest(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text[0] == "[":
        return list(json.loads(text))
    return [json.loads(line) for line in text.splitlines() if line.strip()]


@dataclass(frozen=True)
class Sample:
    audio_filepath: str
    duration: float
    text: str
    source: str


def load_training_samples(
    *,
    sources: Sequence[tuple[str, Path, int]],
    en_paths: Sequence[Path],
    include_en_max: int,
    val_norm_texts: set[str],
    min_dur: float,
    max_dur: float,
    seed: int,
) -> tuple[list[Sample], dict[str, Any]]:
    rng = random.Random(seed)
    samples: list[Sample] = []
    stats: dict[str, Any] = {}

    def add_rows(name: str, rows: Sequence[dict[str, Any]], upsample: int) -> None:
        kept: list[Sample] = []
        dropped_dur = dropped_empty = dropped_missing = dropped_val = 0
        for r in rows:
            fp = str(r.get("audio_filepath") or r.get("path") or "")
            dur = float(r.get("duration") if r.get("duration") is not None else r.get("dur", 0.0))
            if not fp or not os.path.isfile(fp):
                dropped_missing += 1
                continue
            if not (min_dur <= dur <= max_dur):
                dropped_dur += 1
                continue
            norm = normalize_v6_text(str(r.get("text") or ""))
            if not norm:
                dropped_empty += 1
                continue
            if norm in val_norm_texts:
                dropped_val += 1
                continue
            kept.append(Sample(audio_filepath=fp, duration=dur, text=norm, source=name))
        for _ in range(max(1, upsample)):
            samples.extend(kept)
        stats[name] = {
            "raw": len(rows),
            "kept": len(kept),
            "upsample": upsample,
            "dropped_missing": dropped_missing,
            "dropped_dur": dropped_dur,
            "dropped_empty": dropped_empty,
            "dropped_val_dedup": dropped_val,
        }

    for name, path, upsample in sources:
        if not path.is_file():
            stats[name] = {"raw": 0, "kept": 0, "missing_manifest": str(path)}
            continue
        add_rows(name, read_manifest(path), upsample)

    if include_en_max > 0:
        seen_fp: set[str] = set()
        en_rows: list[dict[str, Any]] = []
        for ep in en_paths:
            if not ep.is_file():
                continue
            for r in read_manifest(ep):
                fp = str(r.get("audio_filepath") or r.get("path") or "")
                if fp and fp not in seen_fp:
                    seen_fp.add(fp)
                    en_rows.append(r)
        if len(en_rows) > include_en_max:
            rng.shuffle(en_rows)
            en_rows = en_rows[:include_en_max]
        add_rows("libri_en", en_rows, 1)

    return samples, stats


# ---------------------------------------------------------------------------
# PyTorch / NeMo Helpers (lazy imports so CLI --help & pure tests stay instant)
# ---------------------------------------------------------------------------


def _build_student_config(
    *,
    tok_dir: Path,
    vocab: list[str],
    d_model: int,
    n_layers: int,
    n_heads: int,
    conv_kernel_size: int,
    subsampling_conv_channels: int,
    ff_expansion_factor: int,
    dropout: float,
    pre_cfg: dict[str, Any],
) -> Any:
    from omegaconf import OmegaConf

    return OmegaConf.create(
        {
            "sample_rate": TARGET_SR,
            "labels": list(vocab),
            "model_defaults": {"enc_hidden": d_model},
            "preprocessor": pre_cfg,
            "encoder": {
                "_target_": "nemo.collections.asr.modules.ConformerEncoder",
                "feat_in": 80,
                "feat_out": -1,
                "n_layers": n_layers,
                "d_model": d_model,
                "subsampling": "dw_striding",
                "subsampling_factor": 8,
                "subsampling_conv_channels": subsampling_conv_channels,
                "ff_expansion_factor": ff_expansion_factor,
                "self_attention_model": "rel_pos",
                "n_heads": n_heads,
                "att_context_size": [-1, -1],
                "xscaling": False,
                "untie_biases": True,
                "pos_emb_max_len": 5000,
                "conv_kernel_size": conv_kernel_size,
                "conv_norm_type": "batch_norm",
                "causal_downsampling": False,
                "dropout": dropout,
                "dropout_pre_encoder": dropout,
                "dropout_emb": 0.0,
                "dropout_att": dropout,
            },
            "decoder": {
                "_target_": "nemo.collections.asr.modules.ConvASRDecoder",
                "feat_in": d_model,
                "num_classes": len(vocab),
                "vocabulary": list(vocab),
            },
            "tokenizer": {
                "dir": str(tok_dir),
                "type": "bpe",
            },
            "decoding": {
                "strategy": "greedy",
                "greedy": {},
            },
            "train_ds": None,
            "validation_ds": None,
            "test_ds": None,
        }
    )


def _extract_ctc_logits(ctc_module: Any, encoded: Any) -> Any:
    """Return raw fp32 CTC logits [B, T, V+1].

    NeMo ConvASRDecoder.forward applies log_softmax; calling decoder_layers directly avoids
    a redundant log_softmax roundtrip in bf16 before temperature-scaled KL distillation.
    """
    layers = getattr(ctc_module, "decoder_layers", None)
    if layers is not None:
        return layers(encoded).transpose(1, 2).float()
    return ctc_module(encoder_output=encoded).float()


def _make_dataset_and_loader(
    samples: Sequence[Sample],
    tokenizer: Any,
    *,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    shuffle_buckets: bool,
    seed: int,
    is_val: bool = False,
) -> Any:
    import numpy as np
    import soundfile as sf
    import torch
    from torch.utils.data import DataLoader, Dataset, Sampler

    class AudioDataset(Dataset):
        def __init__(self, items: Sequence[Sample]) -> None:
            self.items = list(items)

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> tuple[Any, Any, str]:
            s = self.items[idx]
            wav, sr = sf.read(s.audio_filepath, dtype="float32", always_2d=True)
            mono = wav.mean(axis=1)
            if sr != TARGET_SR:
                new_len = max(1, int(round(len(mono) * TARGET_SR / sr)))
                x_old = np.linspace(0.0, 1.0, num=len(mono), endpoint=False)
                x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
                mono = np.interp(x_new, x_old, mono).astype(np.float32)
            toks = [] if is_val else tokenizer.text_to_ids(s.text)
            return torch.from_numpy(mono), torch.tensor(toks, dtype=torch.long), s.text

    class DurationBucketBatchSampler(Sampler[list[int]]):
        def __init__(self, durations: Sequence[float], bs: int, shuffle: bool, base_seed: int) -> None:
            self.order = sorted(range(len(durations)), key=lambda i: durations[i])
            self.bs = bs
            self.shuffle = shuffle
            self.seed = base_seed
            self.epoch = 0

        def set_epoch(self, epoch: int) -> None:
            self.epoch = epoch

        def __iter__(self):
            rng = random.Random(self.seed + self.epoch)
            order = list(self.order)
            if self.shuffle:
                window = self.bs * 16
                for start in range(0, len(order), window):
                    chunk = order[start : start + window]
                    rng.shuffle(chunk)
                    order[start : start + window] = chunk
            batches = [order[i : i + self.bs] for i in range(0, len(order), self.bs)]
            if self.shuffle:
                rng.shuffle(batches)
            return iter(batches)

        def __len__(self) -> int:
            return (len(self.order) + self.bs - 1) // self.bs

    def collate_fn(batch: list[tuple[Any, Any, str]]) -> dict[str, Any]:
        valid = batch if is_val else [b for b in batch if b[1].numel() > 0]
        if not valid:
            return {"empty": True}
        wavs, toks, texts = zip(*valid)
        wav_lens = torch.tensor([w.numel() for w in wavs], dtype=torch.long)
        max_wav = int(wav_lens.max().item())
        padded = torch.zeros((len(wavs), max_wav), dtype=torch.float32)
        for i, w in enumerate(wavs):
            padded[i, : w.numel()] = w
        tok_lens = torch.tensor([t.numel() for t in toks], dtype=torch.long)
        targets_1d = torch.cat(list(toks), dim=0) if not is_val else torch.empty((0,), dtype=torch.long)
        return {
            "empty": False,
            "wavs": padded,
            "wav_lens": wav_lens,
            "targets": targets_1d,
            "target_lens": tok_lens,
            "texts": list(texts),
        }

    ds = AudioDataset(samples)
    sampler = DurationBucketBatchSampler([s.duration for s in samples], batch_size, shuffle_buckets, seed)
    loader = DataLoader(
        ds,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )
    return loader, sampler


def _compute_distill_loss(
    *,
    s_logits: Any,
    s_enc_len: Any,
    t_logits: Any | None,
    t_enc_len: Any | None,
    targets: Any,
    target_lens: Any,
    blank_id: int,
    kd_alpha: float,
    kd_temp: float,
) -> tuple[Any, float, float]:
    import torch
    import torch.nn.functional as F

    s_log_probs = F.log_softmax(s_logits, dim=-1)
    s_lens_ctc = s_enc_len.clamp(min=1, max=s_log_probs.size(1))
    ctc_loss = F.ctc_loss(
        log_probs=s_log_probs.transpose(0, 1),
        targets=targets,
        input_lengths=s_lens_ctc,
        target_lengths=target_lens,
        blank=blank_id,
        reduction="mean",
        zero_infinity=True,
    )

    if t_logits is None or t_enc_len is None or kd_alpha <= 0.0:
        return ctc_loss, float(ctc_loss.detach().item()), 0.0

    t_align = min(s_logits.size(1), t_logits.size(1))
    feat_len = torch.minimum(s_enc_len, t_enc_len).clamp(min=0, max=t_align)
    mask = torch.arange(t_align, device=s_logits.device).unsqueeze(0) < feat_len.unsqueeze(1)

    t_log_p = F.log_softmax(t_logits[:, :t_align, :] / kd_temp, dim=-1)
    s_log_p = F.log_softmax(s_logits[:, :t_align, :] / kd_temp, dim=-1)
    kl_frame = F.kl_div(s_log_p, t_log_p, log_target=True, reduction="none").sum(dim=-1)
    denom = mask.sum().clamp_min(1)
    kd_loss = (kl_frame * mask).sum() / denom * (kd_temp * kd_temp)

    total = (1.0 - kd_alpha) * ctc_loss + kd_alpha * kd_loss
    return total, float(ctc_loss.detach().item()), float(kd_loss.detach().item())


def _eval_validation(
    student: Any,
    val_loader: Any,
    *,
    device: Any,
    blank_id: int,
    amp_enabled: bool,
) -> dict[str, Any]:
    import torch

    student.eval()
    refs_dig: list[str] = []
    hyps_dig: list[str] = []
    refs_nw: list[str] = []
    hyps_nw: list[str] = []
    refs_nd: list[str] = []
    hyps_nd: list[str] = []

    with torch.no_grad():
        for batch in val_loader:
            if batch["empty"]:
                continue
            wavs = batch["wavs"].to(device, non_blocking=True)
            wav_lens = batch["wav_lens"].to(device, non_blocking=True)
            mel, mel_len = student.preprocessor(input_signal=wavs, length=wav_lens)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                enc, enc_len = student.encoder(audio_signal=mel, length=mel_len)
                logits = _extract_ctc_logits(student.decoder, enc)
            pred_ids = logits.argmax(dim=-1).cpu().tolist()
            lens = enc_len.cpu().tolist()
            for row_ids, t_len, ref_raw in zip(pred_ids, lens, batch["texts"]):
                collapsed = ctc_greedy_collapse(row_ids[:t_len], blank_id)
                hyp_raw = student.tokenizer.ids_to_text(collapsed)
                rd = normalize_v6_text(ref_raw)
                hd = normalize_v6_text(hyp_raw)
                refs_dig.append(rd)
                hyps_dig.append(hd)
                refs_nw.append(normalize_id_numwords(ref_raw))
                hyps_nw.append(normalize_id_numwords(hyp_raw))
                if not _DIGIT_RE.search(rd):
                    refs_nd.append(normalize_id_no_digit(ref_raw))
                    hyps_nd.append(normalize_id_no_digit(hyp_raw))

    student.train()
    return {
        "clips": len(refs_dig),
        "no_digit_clips": len(refs_nd),
        "digits": compute_wer_cer(refs_dig, hyps_dig),
        "numwords": compute_wer_cer(refs_nw, hyps_nw),
        "no_digit": compute_wer_cer(refs_nd, hyps_nd),
    }


def _export_tstt(nemo_path: Path, out_dir: Path, tstt_repo: Path, d_model: int, prefix: str) -> dict[str, Any]:
    convert_py = tstt_repo / "tools" / "convert.py"
    add_rowsums_py = tstt_repo / "tools" / "add_rowsums.py"
    if not convert_py.is_file():
        raise FileNotFoundError(f"convert.py not found: {convert_py}")

    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="nano_tstt_ext_") as tmp:
        ext_dir = Path(tmp)
        with tarfile.open(nemo_path, "r:*") as tar:
            _safe_extract_tar(tar, ext_dir)

        q8_path = out_dir / f"{prefix}.q8.tstt"
        subprocess.run(
            [sys.executable, str(convert_py), str(ext_dir), str(q8_path), "--quant", "q8", "--fold-ln"],
            check=True,
        )
        results["q8"] = str(q8_path)
        results["q8_bytes"] = q8_path.stat().st_size

        if add_rowsums_py.is_file():
            q8rs_path = out_dir / f"{prefix}.q8rs.tstt"
            subprocess.run([sys.executable, str(add_rowsums_py), str(q8_path), str(q8rs_path)], check=True)
            results["q8rs"] = str(q8rs_path)
            results["q8rs_bytes"] = q8rs_path.stat().st_size

        group = 32 if d_model % 32 == 0 else 16
        q4_path = out_dir / f"{prefix}.q4.tstt"
        subprocess.run(
            [
                sys.executable,
                str(convert_py),
                str(ext_dir),
                str(q4_path),
                "--quant",
                "q4",
                "--group",
                str(group),
                "--fold-ln",
            ],
            check=True,
        )
        results["q4"] = str(q4_path)
        results["q4_group"] = group
        results["q4_bytes"] = q4_path.stat().st_size

    return results


# ---------------------------------------------------------------------------
# CLI & Main Loop
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Distill Tier 0 Nano FastConformer-CTC from v6 teacher.")
    p.add_argument("--teacher-nemo", type=Path, default=DEFAULT_TEACHER_NEMO)
    p.add_argument("--no-teacher", action="store_true", help="Pure CTC baseline (still reads vocab from --teacher-nemo).")
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p.add_argument("--resume-nemo", type=Path, default=None)

    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-layers", type=int, default=10)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--conv-kernel-size", type=int, default=9)
    p.add_argument("--ff-expansion-factor", type=int, default=4)
    p.add_argument("--subsampling-conv-channels", type=int, default=None)
    p.add_argument("--dropout", type=float, default=0.1)

    p.add_argument("--gs2-manifest", type=Path, default=DEFAULT_GS2_MANIFEST)
    p.add_argument("--cv11-manifest", type=Path, default=DEFAULT_CV11_MANIFEST)
    p.add_argument("--yodas-manifest", type=Path, default=DEFAULT_YODAS_MANIFEST)
    p.add_argument("--fleurs-manifest", type=Path, default=DEFAULT_FLEURS_MANIFEST)
    p.add_argument("--fleurs-upsample", type=int, default=3)
    p.add_argument("--libri-8k-manifest", type=Path, default=DEFAULT_LIBRI_8K_MANIFEST)
    p.add_argument("--libri-24k-manifest", type=Path, default=DEFAULT_LIBRI_24K_MANIFEST)
    p.add_argument("--include-libri-24k", action="store_true")
    p.add_argument("--include-en-max", type=int, default=8000)
    p.add_argument("--val-manifest", type=Path, default=DEFAULT_VAL_MANIFEST)
    p.add_argument("--min-dur", type=float, default=0.5)
    p.add_argument("--max-dur", type=float, default=18.0)

    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--val-batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--min-lr-ratio", type=float, default=0.02)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--kd-alpha", type=float, default=0.5)
    p.add_argument("--kd-temp", type=float, default=2.0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--pin-memory", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--smoke-steps", type=int, default=0, help="Run N optimizer steps and exit after verifying finite loss.")

    p.add_argument("--export-tstt", action="store_true")
    p.add_argument("--tstt-repo", type=Path, default=DEFAULT_TSTT_REPO)
    p.add_argument("--export-prefix", type=str, default="arbo-nano-v1")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.subsampling_conv_channels is None:
        args.subsampling_conv_channels = args.d_model

    validate_tstt_student_dims(
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        conv_kernel_size=args.conv_kernel_size,
        subsampling_conv_channels=args.subsampling_conv_channels,
        ff_expansion_factor=args.ff_expansion_factor,
    )

    if not (0.0 <= args.kd_alpha <= 1.0):
        raise ValueError(f"--kd-alpha must be in [0, 1], got {args.kd_alpha}")
    if args.kd_temp <= 0.0:
        raise ValueError(f"--kd-temp must be > 0, got {args.kd_temp}")

    import torch
    from nemo.collections.asr.models import EncDecCTCModelBPE, EncDecHybridRNNTCTCBPEModel

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    if amp_enabled:
        torch.cuda.manual_seed_all(args.seed)

    work_dir = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    tok_dir, vocab = extract_teacher_tokenizer(args.teacher_nemo, work_dir / "tokenizer_v6")
    blank_id = len(vocab)

    val_rows = read_manifest(args.val_manifest)
    val_norm_texts = {normalize_v6_text(str(r.get("text") or "")) for r in val_rows}
    val_norm_texts.discard("")
    val_samples = [
        Sample(
            audio_filepath=str(r.get("audio_filepath") or r.get("path") or ""),
            duration=float(r.get("duration") if r.get("duration") is not None else r.get("dur", 0.0)),
            text=str(r.get("text") or ""),
            source="val_id",
        )
        for r in val_rows
    ]

    en_paths = [args.libri_8k_manifest]
    if args.include_libri_24k:
        en_paths.append(args.libri_24k_manifest)
    train_sources = [
        ("gs2_id", args.gs2_manifest, 1),
        ("cv11_id", args.cv11_manifest, 1),
        ("yodas3_id", args.yodas_manifest, 1),
        ("fleurs_id", args.fleurs_manifest, args.fleurs_upsample),
    ]
    train_samples, data_stats = load_training_samples(
        sources=train_sources,
        en_paths=en_paths,
        include_en_max=args.include_en_max,
        val_norm_texts=val_norm_texts,
        min_dur=args.min_dur,
        max_dur=args.max_dur,
        seed=args.seed,
    )
    if not train_samples:
        raise RuntimeError("No training samples loaded; check manifest paths.")
    print(f"[data] total={len(train_samples)} | stats={json.dumps(data_stats)}", flush=True)

    teacher: Any = None
    pre_cfg: dict[str, Any] = {
        "_target_": "nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor",
        **REQUIRED_PREPROCESSOR_CFG,
        "dither": 1e-5,
    }
    if not args.no_teacher:
        print(f"[teacher] Loading {args.teacher_nemo}...", flush=True)
        teacher = EncDecHybridRNNTCTCBPEModel.restore_from(str(args.teacher_nemo), map_location="cpu")
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        teacher.to(device)
        from omegaconf import OmegaConf

        t_pre = OmegaConf.to_container(teacher.cfg.preprocessor, resolve=True)
        for k, expected in REQUIRED_PREPROCESSOR_CFG.items():
            if t_pre.get(k, expected if k in ("frame_splicing", "pad_to") else None) != expected:
                raise RuntimeError(f"Teacher preprocessor mismatch {k}: {t_pre.get(k)!r} != {expected!r}")
        pre_cfg = t_pre

    if args.resume_nemo is not None:
        print(f"[student] Resuming from {args.resume_nemo}...", flush=True)
        student = EncDecCTCModelBPE.restore_from(str(args.resume_nemo), map_location="cpu")
    else:
        s_cfg = _build_student_config(
            tok_dir=tok_dir,
            vocab=vocab,
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            conv_kernel_size=args.conv_kernel_size,
            subsampling_conv_channels=args.subsampling_conv_channels,
            ff_expansion_factor=args.ff_expansion_factor,
            dropout=args.dropout,
            pre_cfg=pre_cfg,
        )
        student = EncDecCTCModelBPE(cfg=s_cfg)

    student.to(device)
    student.train()
    if student.decoder.num_classes_with_blank != len(vocab) + 1:
        raise RuntimeError(
            f"Student blank mismatch: {student.decoder.num_classes_with_blank} != {len(vocab) + 1}"
        )
    if teacher is not None:
        t_vocab = list(teacher.cfg.aux_ctc.decoder.vocabulary)
        if list(student.decoder.vocabulary) != t_vocab:
            raise RuntimeError("Student and teacher vocabularies differ!")
    n_params = sum(p.numel() for p in student.parameters())
    print(
        f"[student] d={args.d_model} L={args.n_layers} H={args.n_heads} ksz={args.conv_kernel_size} "
        f"C={args.subsampling_conv_channels} vocab={len(vocab)} params={n_params/1e6:.3f}M",
        flush=True,
    )

    train_loader, train_sampler = _make_dataset_and_loader(
        train_samples,
        student.tokenizer,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory and amp_enabled,
        shuffle_buckets=True,
        seed=args.seed,
    )
    val_loader, _ = _make_dataset_and_loader(
        val_samples,
        student.tokenizer,
        batch_size=args.val_batch_size,
        num_workers=min(2, args.num_workers),
        pin_memory=args.pin_memory and amp_enabled,
        shuffle_buckets=False,
        seed=args.seed,
        is_val=True,
    )

    micro_per_epoch = len(train_loader)
    steps_per_epoch = max(1, (micro_per_epoch + args.grad_accum - 1) // args.grad_accum)
    total_steps = args.smoke_steps if args.smoke_steps > 0 else steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio)) if total_steps > 1 else 0

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        prog = min(1.0, max(0.0, prog))
        cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
        return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    mel_source = teacher if teacher is not None else student
    best_wer = float("inf")
    best_epoch = -1
    best_nemo_path = work_dir / "nano_best.nemo"
    summary: dict[str, Any] = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "n_params": n_params,
        "vocab_size": len(vocab),
        "data_stats": data_stats,
        "epochs": [],
    }

    global_step = 0
    t_run_start = time.perf_counter()
    if amp_enabled:
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, args.epochs + 1):
        train_sampler.set_epoch(epoch)
        optimizer.zero_grad(set_to_none=True)
        t_ep = time.perf_counter()
        ep_clips = 0
        ep_loss_sum = ep_ctc_sum = ep_kd_sum = 0.0
        ep_micro = 0
        accum_count = 0
        accum_target = args.grad_accum

        for micro_idx, batch in enumerate(train_loader):
            if batch["empty"]:
                continue
            remaining = micro_per_epoch - micro_idx
            if accum_count == 0:
                accum_target = min(args.grad_accum, remaining)

            wavs = batch["wavs"].to(device, non_blocking=True)
            wav_lens = batch["wav_lens"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            target_lens = batch["target_lens"].to(device, non_blocking=True)

            with torch.no_grad():
                mel, mel_len = mel_source.preprocessor(input_signal=wavs, length=wav_lens)
                if teacher is not None and args.kd_alpha > 0.0:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                        t_enc, t_enc_len = teacher.encoder(audio_signal=mel, length=mel_len)
                        t_logits = _extract_ctc_logits(teacher.ctc_decoder, t_enc)
                else:
                    t_logits = t_enc_len = None

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                s_enc, s_enc_len = student.encoder(audio_signal=mel, length=mel_len)
                s_logits = _extract_ctc_logits(student.decoder, s_enc)

            loss, ctc_val, kd_val = _compute_distill_loss(
                s_logits=s_logits,
                s_enc_len=s_enc_len,
                t_logits=t_logits,
                t_enc_len=t_enc_len,
                targets=targets,
                target_lens=target_lens,
                blank_id=blank_id,
                kd_alpha=args.kd_alpha if teacher is not None else 0.0,
                kd_temp=args.kd_temp,
            )
            loss_val = float(loss.detach().item())
            if not math.isfinite(loss_val):
                raise RuntimeError(f"Non-finite loss={loss_val!r} at epoch={epoch} step={global_step}")

            (loss / float(accum_target)).backward()
            accum_count += 1
            ep_clips += int(wavs.size(0))
            ep_loss_sum += loss_val
            ep_ctc_sum += ctc_val
            ep_kd_sum += kd_val
            ep_micro += 1

            if accum_count >= accum_target:
                torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0
                global_step += 1

                if global_step % args.log_every == 0 or (args.smoke_steps > 0 and global_step == args.smoke_steps):
                    elapsed = max(1e-6, time.perf_counter() - t_ep)
                    total_elapsed = max(1e-6, time.perf_counter() - t_run_start)
                    clips_s = ep_clips / elapsed
                    eta_s = (total_elapsed / global_step) * max(0, total_steps - global_step)
                    vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if amp_enabled else 0.0
                    lr_now = scheduler.get_last_lr()[0]
                    print(
                        f"[ep {epoch:02d} step {global_step}/{total_steps}] "
                        f"loss={ep_loss_sum/ep_micro:.4f} ctc={ep_ctc_sum/ep_micro:.4f} kd={ep_kd_sum/ep_micro:.4f} "
                        f"lr={lr_now:.2e} {clips_s:.1f} clips/s eta={eta_s/60:.1f}m vram={vram_gb:.2f}GB",
                        flush=True,
                    )

                if args.smoke_steps > 0 and global_step >= args.smoke_steps:
                    print(f"[smoke] Passed {global_step} finite steps cleanly.", flush=True)
                    return 0

        if accum_count > 0:
            torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

        val_metrics = _eval_validation(
            student, val_loader, device=device, blank_id=blank_id, amp_enabled=amp_enabled
        )
        ep_sec = time.perf_counter() - t_ep
        vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if amp_enabled else 0.0
        dig_wer = val_metrics["digits"]["wer"]
        ep_nemo = work_dir / f"nano_ep{epoch:02d}.nemo"
        student.save_to(str(ep_nemo))

        is_best = dig_wer < best_wer
        if is_best:
            best_wer = dig_wer
            best_epoch = epoch
            shutil.copy2(ep_nemo, best_nemo_path)

        rec = {
            "epoch": epoch,
            "train_loss": round(ep_loss_sum / max(1, ep_micro), 5),
            "train_ctc": round(ep_ctc_sum / max(1, ep_micro), 5),
            "train_kd": round(ep_kd_sum / max(1, ep_micro), 5),
            "epoch_sec": round(ep_sec, 1),
            "clips_per_sec": round(ep_clips / max(1e-6, ep_sec), 2),
            "peak_vram_gb": round(vram_gb, 3),
            "val": val_metrics,
            "nemo_path": str(ep_nemo),
            "is_best": is_best,
        }
        summary["epochs"].append(rec)
        summary["best_epoch"] = best_epoch
        summary["best_val_wer_digits"] = round(best_wer, 5)
        summary["best_nemo"] = str(best_nemo_path)
        (work_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"[val ep {epoch:02d}] dig={dig_wer*100:.2f}%/{val_metrics['digits']['cer']*100:.2f}% "
            f"nw={val_metrics['numwords']['wer']*100:.2f}%/{val_metrics['numwords']['cer']*100:.2f}% "
            f"nd={val_metrics['no_digit']['wer']*100:.2f}%/{val_metrics['no_digit']['cer']*100:.2f}% "
            f"{'*BEST*' if is_best else ''}",
            flush=True,
        )

    if args.export_tstt and best_nemo_path.is_file():
        print(f"[export] Converting {best_nemo_path} via {args.tstt_repo}...", flush=True)
        exports = _export_tstt(
            best_nemo_path,
            work_dir / "tstt_out",
            args.tstt_repo,
            args.d_model,
            args.export_prefix,
        )
        summary["tstt_exports"] = exports
        (work_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[export] {json.dumps(exports)}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
