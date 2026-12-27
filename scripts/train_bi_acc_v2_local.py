#!/usr/bin/env python3
"""Local RTX 5060 Ti 16GB pure-CTC continuation trainer for arbo-tstt-id-en-acc-v2-local.

Initializes from nvidia/parakeet-tdt_ctc-110m with the epoch-0 1024-piece BPE tokenizer,
loads ONLY encoder.* and ctc_decoder.* weights from the 114M bilingual ID+EN checkpoint
(with strict missing/unexpected assertions), runs pure-CTC continuation training across
local GS2 ID + CV11 ID + FLEURS ID + YODAS v3 clean ID (excluding brand eval paths) +
LibriSpeech EN, averages the top-2 lowest val_wer checkpoints on CPU into the in-memory
model, exports CTC-only .q8/.q8rs/.q4 .tstt artifacts with --fold-ln, and benchmarks
baseline vs after_q8rs vs after_q4 on all 4 evaluation suites.
"""

from __future__ import annotations

import argparse
import gc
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
from pathlib import Path
from typing import Any, Callable, Sequence

MODEL_NAME = "arbo-tstt-id-en-acc-v2-local"
BASE_MODEL_NAME = "nvidia/parakeet-tdt_ctc-110m"
TSTT_REPO_URL = "https://github.com/spelabs-ai/tstt"

HF_BASELINE_REPO = "arbo-team/arbo-tstt-id"
HF_BASELINE_FILENAME = "arbo-tstt-id-en-accurate.q8rs.tstt"

DEFAULT_INIT_CKPT = Path(
    "/mnt/e/test/arbo-tstt-id/models/init_114m/"
    "arbo-tstt-id-en-accurate-epoch=00-val_wer=0.8479.ckpt"
)
DEFAULT_TOKENIZER_DIR = Path("/root/arbo-bi-acc-v2-local/tokenizer_ep0")
DEFAULT_WORK_DIR = Path("/root/arbo-bi-acc-v2-local")
DEFAULT_OUT_DIR = Path("/root/arbo-bi-acc-v2-local/out")
DEFAULT_TSTT_SRC = Path("/root/tstt-src")
DEFAULT_TSTT_BIN = Path("/root/tstt-bench/tstt")
DEFAULT_BASELINE_TSTT = Path(
    "/mnt/e/test/arbo-tstt-id/models/init_114m/arbo-tstt-id-en-accurate.q8rs.tstt"
)

DEFAULT_GS2_MANIFEST = Path(
    "/root/arbo-tiny-v3-work/manifests/gs2_id_whisper_v3_turbo_punct.jsonl"
)
DEFAULT_CV11_MANIFEST = Path("/root/arbo-tiny-v3-work/manifests/cv11_id_train.jsonl")
DEFAULT_FLEURS_TRAIN_MANIFEST = Path(
    "/root/arbo-tiny-v3-work/manifests/fleurs_id_train.jsonl"
)
DEFAULT_YODAS_TRAIN_MANIFEST = Path(
    "/root/yodas3-probe/manifests/yodas3_0000_clean_punct.jsonl"
)
DEFAULT_YODAS_EVAL_MANIFEST = Path(
    "/root/yodas3-probe/manifests/yodas3_brand_eval_whisper.jsonl"
)
DEFAULT_EN_TRAIN_MANIFEST = Path(
    "/root/arbo-bi-acc-v2-local/manifests/libri_en_train_8k.jsonl"
)
DEFAULT_VAL_ID_MANIFEST = Path("/root/arbo-tiny-v3-work/manifests/val_id_manifest.json")
DEFAULT_VAL_EN_MANIFEST = Path("/root/arbo-bi-acc-v2-local/manifests/val_en_200.json")
DEFAULT_FLEURS_BENCH_JSON = Path("/root/tstt-bench/id_rows.json")

MIN_CLIP_SEC = 0.5
MAX_CLIP_SEC = 16.0
MAX_ID_INT = 999_999_999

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
_RTF_RE = re.compile(r"audio\s+([0-9.]+)\s+s,\s+compute\s+([0-9.]+)\s+s")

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


# ---------------------------------------------------------------------------
# Exact Text Normalization & WER/CER (reused from train_arbo_tstt_bilingual_colab.py)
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


def compute_wer_cer(refs: list[str], hyps: list[str]) -> dict[str, Any]:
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


# ---------------------------------------------------------------------------
# Manifest I/O & Duration-Bucketed Batching
# ---------------------------------------------------------------------------


def read_jsonl_rows(manifest_path: Path) -> list[dict[str, Any]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    rows: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_eval_rows(manifest_path: Path) -> list[dict[str, Any]]:
    """Load either a JSON array manifest (e.g. id_rows.json) or JSONL manifest."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Eval manifest not found: {manifest_path}")
    raw = manifest_path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if raw.startswith("["):
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON array in {manifest_path}")
        return data
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def write_jsonl_atomic(rows: Sequence[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_path.replace(out_path)


def collect_excluded_paths(manifest_path: Path) -> set[str]:
    excluded: set[str] = set()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"YODAS brand eval manifest not found: {manifest_path}")
    for row in read_jsonl_rows(manifest_path):
        raw = str(row.get("audio_filepath") or row.get("path") or "").strip()
        if not raw:
            continue
        excluded.add(raw)
        excluded.add(str(Path(raw).resolve()))
    return excluded


def load_and_normalize_rows(
    manifest_path: Path,
    normalizer: Callable[[str], str],
    *,
    tag: str,
    max_rows: int | None = None,
    shuffle_seed: int | None = None,
    exclude_paths: set[str] | None = None,
    enforce_duration: bool = True,
    require_non_empty: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    raw_rows = read_jsonl_rows(manifest_path)
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(raw_rows)

    kept: list[dict[str, Any]] = []
    skipped_missing = 0
    skipped_excluded = 0
    skipped_duration = 0
    skipped_text = 0

    for row in raw_rows:
        if max_rows is not None and max_rows >= 0 and len(kept) >= max_rows:
            break
        raw_fp = str(row.get("audio_filepath") or "").strip()
        if not raw_fp:
            skipped_missing += 1
            continue
        fp = Path(raw_fp)
        resolved = str(fp.resolve())
        if exclude_paths and (raw_fp in exclude_paths or resolved in exclude_paths):
            skipped_excluded += 1
            continue
        if not fp.is_file():
            skipped_missing += 1
            continue
        dur = float(row.get("duration", 0.0))
        if enforce_duration and not (MIN_CLIP_SEC <= dur <= MAX_CLIP_SEC):
            skipped_duration += 1
            continue
        text = normalizer(str(row.get("text") or ""))
        if not text:
            skipped_text += 1
            continue
        kept.append(
            {
                "audio_filepath": resolved,
                "duration": round(dur, 4),
                "text": text,
            }
        )

    stats = {
        "raw": len(raw_rows),
        "kept": len(kept),
        "skipped_missing": skipped_missing,
        "skipped_excluded": skipped_excluded,
        "skipped_duration": skipped_duration,
        "skipped_text": skipped_text,
    }
    print(f"[data:{tag}] {json.dumps(stats)} <- {manifest_path}", flush=True)
    if require_non_empty and not kept:
        raise RuntimeError(f"[{tag}] 0 usable clips loaded from {manifest_path}: {stats}")
    return kept, stats


def build_bucketed_manifest(
    rows: Sequence[dict[str, Any]],
    out_manifest: Path,
    *,
    bucket_size: int = 256,
    seed: int = 42,
) -> int:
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

    ordered = [row for bucket in buckets for row in bucket]
    write_jsonl_atomic(ordered, out_manifest)
    print(
        f"[manifest] Wrote {len(ordered)} duration-bucketed rows "
        f"({len(buckets)} buckets of {bucket_size}) -> {out_manifest}",
        flush=True,
    )
    return len(ordered)


def prepare_local_manifests(args: argparse.Namespace) -> dict[str, Any]:
    manifests_dir = args.work_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    excluded_yodas = collect_excluded_paths(args.yodas_eval_manifest)
    print(
        f"[data:yodas_eval_guard] Loaded {len(excluded_yodas)} excluded path keys "
        f"from {args.yodas_eval_manifest}",
        flush=True,
    )

    gs2_rows, gs2_stats = load_and_normalize_rows(
        args.gs2_manifest,
        normalize_id_text,
        tag="gs2_id",
        max_rows=args.max_gs2,
        shuffle_seed=args.seed,
    )
    cv11_rows, cv11_stats = load_and_normalize_rows(
        args.cv11_manifest,
        normalize_id_text,
        tag="cv11_id",
        max_rows=args.max_cv11,
        shuffle_seed=args.seed + 1,
    )
    fleurs_rows, fleurs_stats = load_and_normalize_rows(
        args.fleurs_train_manifest,
        normalize_id_text,
        tag="fleurs_id_train",
        max_rows=args.smoke_cap if args.smoke_test else None,
        shuffle_seed=args.seed + 2 if args.smoke_test else None,
    )
    yodas_rows, yodas_stats = load_and_normalize_rows(
        args.yodas_train_manifest,
        normalize_id_text,
        tag="yodas3_clean_id",
        max_rows=args.smoke_cap if args.smoke_test else None,
        shuffle_seed=args.seed + 3 if args.smoke_test else None,
        exclude_paths=excluded_yodas,
    )
    en_rows, en_stats = load_and_normalize_rows(
        args.en_train_manifest,
        normalize_en_text,
        tag="libri_en_train",
        max_rows=args.smoke_cap if args.smoke_test else None,
        shuffle_seed=args.seed + 4 if args.smoke_test else None,
    )

    combined_train: list[dict[str, Any]] = []
    combined_train.extend(gs2_rows)
    combined_train.extend(cv11_rows)
    for _ in range(max(0, args.fleurs_upsample)):
        combined_train.extend(fleurs_rows)
    for _ in range(max(0, args.yodas_upsample)):
        combined_train.extend(yodas_rows)
    for _ in range(max(0, args.en_upsample)):
        combined_train.extend(en_rows)

    if not combined_train:
        raise RuntimeError("No training clips collected across local manifests.")

    train_manifest = manifests_dir / "train_bi_acc_v2_local.json"
    train_total = build_bucketed_manifest(
        combined_train,
        train_manifest,
        bucket_size=args.bucket_size,
        seed=args.seed,
    )

    val_id_norm_rows, val_id_stats = load_and_normalize_rows(
        args.val_id_manifest,
        normalize_id_text,
        tag="val_id_norm",
        max_rows=min(args.smoke_cap, 32) if args.smoke_test else None,
        enforce_duration=False,
    )
    val_id_norm_manifest = manifests_dir / "val_id_norm.json"
    write_jsonl_atomic(val_id_norm_rows, val_id_norm_manifest)

    val_en_rows, val_en_stats = load_and_normalize_rows(
        args.val_en_manifest,
        normalize_en_text,
        tag="val_en",
        max_rows=min(args.smoke_cap, 32) if args.smoke_test else None,
        enforce_duration=False,
    )

    val_combined_manifest = manifests_dir / "val_combined_local.json"
    write_jsonl_atomic(val_id_norm_rows + val_en_rows, val_combined_manifest)

    counts = {
        "gs2_id": len(gs2_rows),
        "cv11_id": len(cv11_rows),
        "fleurs_id_train_base": len(fleurs_rows),
        "fleurs_id_train_upsampled": len(fleurs_rows) * max(0, args.fleurs_upsample),
        "yodas3_clean_base": len(yodas_rows),
        "yodas3_clean_excluded_eval": yodas_stats["skipped_excluded"],
        "yodas3_clean_upsampled": len(yodas_rows) * max(0, args.yodas_upsample),
        "libri_en_train_base": len(en_rows),
        "libri_en_train_upsampled": len(en_rows) * max(0, args.en_upsample),
        "train_total": train_total,
        "val_id": len(val_id_norm_rows),
        "val_en": len(val_en_rows),
        "val_combined_total": len(val_id_norm_rows) + len(val_en_rows),
        "details": {
            "gs2_id": gs2_stats,
            "cv11_id": cv11_stats,
            "fleurs_id_train": fleurs_stats,
            "yodas3_clean_id": yodas_stats,
            "libri_en_train": en_stats,
            "val_id_norm": val_id_stats,
            "val_en": val_en_stats,
        },
    }
    print(
        f"[manifest] Summary: train={train_total} (gs2={len(gs2_rows)}, cv11={len(cv11_rows)}, "
        f"fleurs={counts['fleurs_id_train_upsampled']}, yodas={counts['yodas3_clean_upsampled']} "
        f"[excl={yodas_stats['skipped_excluded']}], en={counts['libri_en_train_upsampled']}) | "
        f"val={counts['val_combined_total']} (id={len(val_id_norm_rows)}, en={len(val_en_rows)})",
        flush=True,
    )
    return {
        "train_manifest": train_manifest,
        "val_id_norm_manifest": val_id_norm_manifest,
        "val_combined_manifest": val_combined_manifest,
        "counts": counts,
    }


# ---------------------------------------------------------------------------
# NeMo Compatibility Stub, Init Load, & Architecture Invariants
# ---------------------------------------------------------------------------


def _stub_missing_nemo_modules() -> None:
    """Stub missing NeMo decoding module so torch.load can unpickle the checkpoint cleanly."""
    missing_name = "nemo.collections.asr.parts.utils.batched_beam_decoding_utils"
    if missing_name in sys.modules:
        return
    try:
        __import__(missing_name)
    except Exception:
        class _DummyEnumMeta(type):
            def __getattr__(cls, attr: str) -> Any:
                return attr

        class _DummyObj(metaclass=_DummyEnumMeta):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            def __call__(self, *args: Any, **kwargs: Any) -> Any:
                return None

        class _StubModule(types.ModuleType):
            def __getattr__(self, attr: str) -> Any:
                return _DummyObj

        stub = _StubModule(missing_name)
        stub.BlankLMScoreMode = _DummyObj
        sys.modules[missing_name] = stub
        print(f"[compat] Stubbed missing module: {missing_name}", flush=True)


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


def _validate_tokenizer_dir(tok_dir: Path) -> None:
    if not tok_dir.is_dir():
        raise FileNotFoundError(f"Tokenizer directory not found: {tok_dir}")
    missing = [fn for fn in ("tokenizer.model", "vocab.txt") if not (tok_dir / fn).is_file()]
    if missing:
        raise FileNotFoundError(f"Tokenizer directory {tok_dir} is missing: {missing}")


def load_initialized_model(init_ckpt: Path, tokenizer_dir: Path) -> Any:
    import torch
    from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel

    if not init_ckpt.is_file():
        raise FileNotFoundError(f"Init checkpoint not found: {init_ckpt}")

    _stub_missing_nemo_modules()
    if init_ckpt.suffix == ".nemo":
        print(f"[init] Restoring NeMo archive directly: {init_ckpt}", flush=True)
        model = EncDecHybridRNNTCTCBPEModel.restore_from(str(init_ckpt), map_location="cpu")
        assert_tstt_ctc_compatible(model.cfg)
        return model

    _validate_tokenizer_dir(tokenizer_dir)
    print(f"[init] Loading checkpoint state_dict on CPU: {init_ckpt}", flush=True)
    payload = torch.load(str(init_ckpt), map_location="cpu", weights_only=False)
    state = payload.get("state_dict", payload)
    ec_sd = {
        k: v
        for k, v in state.items()
        if k.startswith("encoder.") or k.startswith("ctc_decoder.")
    }
    if not ec_sd:
        raise RuntimeError(f"No encoder.*/ctc_decoder.* tensors found in {init_ckpt}")

    ctc_w = ec_sd.get("ctc_decoder.decoder_layers.0.weight")
    ctc_shape = tuple(ctc_w.shape) if ctc_w is not None else None
    print(
        f"[init] Checkpoint tensors total={len(state)} | encoder+ctc_decoder={len(ec_sd)} | "
        f"ctc_weight_shape={ctc_shape}",
        flush=True,
    )
    del payload, state

    print(f"[init] Loading base architecture: {BASE_MODEL_NAME}", flush=True)
    model = EncDecHybridRNNTCTCBPEModel.from_pretrained(BASE_MODEL_NAME, map_location="cpu")
    print(f"[init] Applying BPE tokenizer: {tokenizer_dir}", flush=True)
    model.change_vocabulary(new_tokenizer_dir=str(tokenizer_dir), new_tokenizer_type="bpe")

    load_res = model.load_state_dict(ec_sd, strict=False)
    missing_ec = [
        k for k in load_res.missing_keys if k.startswith("encoder.") or k.startswith("ctc_decoder.")
    ]
    unexpected_ec = [
        k
        for k in load_res.unexpected_keys
        if k.startswith("encoder.") or k.startswith("ctc_decoder.")
    ]
    assert missing_ec == [], f"missing_ec must be empty, got: {missing_ec}"
    assert unexpected_ec == [], f"unexpected_ec must be empty, got: {unexpected_ec}"
    print(
        f"[init] Loaded {len(ec_sd)} encoder/ctc_decoder tensors cleanly "
        f"(missing_ec=0, unexpected_ec=0, non_ec_missing={len(load_res.missing_keys)})",
        flush=True,
    )

    del ec_sd
    gc.collect()
    assert_tstt_ctc_compatible(model.cfg)
    return model


# ---------------------------------------------------------------------------
# Pure-CTC Overrides, Checkpoint Soup, & Training Loop
# ---------------------------------------------------------------------------


def average_checkpoint_state_dicts(ckpt_paths: Sequence[Path]) -> dict[str, Any]:
    import torch

    if not ckpt_paths:
        raise ValueError("average_checkpoint_state_dicts requires at least one checkpoint path")

    _stub_missing_nemo_modules()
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

    def _pure_ctc_validation_step(
        self: Any, batch: Any, batch_idx: int, dataloader_idx: int = 0
    ) -> dict[str, Any] | None:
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
            total_den = torch.stack(
                [o["val_wer_denom"].float().to(self.device) for o in outputs]
            ).sum()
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

        is_sanity = bool(
            self.trainer is not None and getattr(self.trainer, "sanity_checking", False)
        )
        epoch_idx = int(getattr(self, "current_epoch", 0))
        wer_f = float(val_wer.detach().item())
        loss_f = float(val_loss.detach().item())

        if is_sanity:
            print(
                f"[sanity] val_wer={wer_f:.4f} val_loss={loss_f:.4f} | "
                f"peak_vram={peak_vram:.0f} MiB",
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


def _resolve_runtime_precision(requested: str) -> tuple[str, str]:
    import torch

    if not torch.cuda.is_available():
        return "cpu", "32-true"
    if requested == "bf16-mixed" and not torch.cuda.is_bf16_supported():
        return "gpu", "16-mixed"
    return "gpu", requested


def train_and_soup_pure_ctc(
    *,
    init_ckpt: Path,
    tokenizer_dir: Path,
    train_manifest: Path,
    val_manifest: Path,
    args: argparse.Namespace,
) -> tuple[Path, list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    import lightning.pytorch as pl
    import torch
    from hydra.utils import instantiate
    from lightning.pytorch.callbacks import Callback, ModelCheckpoint
    from omegaconf import OmegaConf, open_dict

    def _apply_freeze_bn(pl_module: Any) -> int:
        frozen = 0
        for sub in pl_module.modules():
            if isinstance(sub, torch.nn.modules.batchnorm._BatchNorm):
                sub.eval()
                for param in sub.parameters(recurse=False):
                    param.requires_grad_(False)
                frozen += 1
        return frozen

    class FreezeBatchNormCallback(Callback):
        def on_train_epoch_start(
            self, trainer: pl.Trainer, pl_module: pl.LightningModule
        ) -> None:
            del trainer
            _apply_freeze_bn(pl_module)

        def on_train_batch_start(
            self,
            trainer: pl.Trainer,
            pl_module: pl.LightningModule,
            batch: Any,
            batch_idx: int,
        ) -> None:
            del trainer, batch, batch_idx
            _apply_freeze_bn(pl_module)

    class EpochTimingCallback(Callback):
        def on_train_epoch_start(
            self, trainer: pl.Trainer, pl_module: pl.LightningModule
        ) -> None:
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
    accelerator, precision = _resolve_runtime_precision(args.precision)
    pin_memory = accelerator == "gpu"
    gpu_info = {
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "vram_mib": (
            int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024))
            if torch.cuda.is_available()
            else 0
        ),
        "accelerator": accelerator,
        "precision": precision,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "num_workers": args.num_workers,
    }
    print(f"[runtime] {json.dumps(gpu_info)}", flush=True)

    model = load_initialized_model(init_ckpt, tokenizer_dir)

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
        model.cfg.train_ds.batch_size = args.batch_size
        model.cfg.train_ds.num_workers = args.num_workers
        # Duration-bucketed manifest relies on contiguous reads to minimize zero-padding.
        model.cfg.train_ds.shuffle = False
        model.cfg.train_ds.pin_memory = pin_memory
        model.cfg.train_ds.min_duration = MIN_CLIP_SEC
        model.cfg.train_ds.max_duration = MAX_CLIP_SEC

        model.cfg.validation_ds.manifest_filepath = str(val_manifest)
        model.cfg.validation_ds.is_tarred = False
        model.cfg.validation_ds.tarred_audio_filepaths = None
        if "use_lhotse" in model.cfg.validation_ds:
            model.cfg.validation_ds.use_lhotse = False
        model.cfg.validation_ds.batch_size = args.batch_size
        model.cfg.validation_ds.num_workers = args.num_workers
        model.cfg.validation_ds.shuffle = False
        model.cfg.validation_ds.pin_memory = pin_memory

        model.cfg.optim = OmegaConf.create(
            {
                "name": "adamw",
                "lr": args.lr,
                "betas": [0.9, 0.98],
                "weight_decay": 1e-3,
                "sched": {
                    "name": "CosineAnnealing",
                    "warmup_steps": args.warmup_steps,
                    "warmup_ratio": None,
                    "min_lr": args.min_lr,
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
    n_bn_frozen = _apply_freeze_bn(model) if getattr(args, "freeze_bn", False) else 0
    model.setup_optimization(model.cfg.optim)

    print(
        f"[train] Pure-CTC | SpecAugment(freq=2x27, time=5x0.05) | "
        f"lr={args.lr} -> {args.min_lr} | warmup={args.warmup_steps} | epochs={args.epochs}",
        flush=True,
    )

    ckpt_dir = args.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_cb = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        filename=f"{MODEL_NAME}-{{epoch:02d}}-{{val_wer:.4f}}",
        monitor="val_wer",
        mode="min",
        save_top_k=3,
        save_last=True,
    )
    callbacks: list[Any] = [checkpoint_cb, EpochTimingCallback()]
    if getattr(args, "freeze_bn", False):
        callbacks.append(FreezeBatchNormCallback())
        print(f"[train] Frozen {n_bn_frozen} BatchNorm modules in eval mode (folded BN safe)", flush=True)

    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=1,
        precision=precision,
        max_epochs=args.epochs,
        accumulate_grad_batches=args.grad_accum,
        val_check_interval=1.0,
        gradient_clip_val=1.0,
        log_every_n_steps=25,
        enable_checkpointing=True,
        default_root_dir=str(args.out_dir / "pl_logs"),
        callbacks=callbacks,
    )

    model.set_trainer(trainer)
    trainer.fit(model)

    epoch_history = list(getattr(model, "_epoch_history", []))
    top_ckpts = select_top_k_val_wer_checkpoints(checkpoint_cb, ckpt_dir, top_k=2)
    soup_info = [{"path": p.name, "val_wer": score} for p, score in top_ckpts]

    # Load soup weights directly in-memory on CPU to avoid nemo:tokenizer.model reload crashes.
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
    nemo_path = args.out_dir / f"{MODEL_NAME}.nemo"
    model_soup.save_to(str(nemo_path))
    print(f"[soup] Saved souped NeMo model -> {nemo_path}", flush=True)

    del model, model_soup
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return nemo_path, soup_info, epoch_history, gpu_info


# ---------------------------------------------------------------------------
# spelabs-ai/tstt Conversion & Clean 4-Suite Benchmark
# ---------------------------------------------------------------------------


def _ensure_tstt_repo(tstt_src: Path) -> str | None:
    if not (tstt_src / "tools" / "convert.py").is_file():
        if tstt_src.exists():
            shutil.rmtree(tstt_src)
        tstt_src.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", TSTT_REPO_URL, str(tstt_src)], check=True)
    if (tstt_src / ".git").is_dir():
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(tstt_src),
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0:
            commit = res.stdout.strip()
            print(f"[tstt] Reusing {tstt_src} at commit {commit}", flush=True)
            return commit
    print(f"[tstt] Reusing {tstt_src}", flush=True)
    return None


def _locate_tstt_binary(tstt_bin: Path, tstt_src: Path) -> Path | None:
    for candidate in (tstt_bin, tstt_src / "tstt", tstt_src / "build" / "tstt"):
        if candidate.is_file():
            return candidate
    if (tstt_src / "Makefile").is_file():
        try:
            subprocess.run(["make", "-j"], cwd=str(tstt_src), check=True)
            for candidate in (tstt_src / "tstt", tstt_src / "build" / "tstt"):
                if candidate.is_file():
                    return candidate
        except Exception as exc:
            print(f"[tstt] WARNING failed to build tstt binary: {exc}", flush=True)
    return None


def convert_to_tstt_ctc(
    nemo_path: Path,
    out_dir: Path,
    tstt_src: Path,
    tstt_bin_pref: Path,
) -> tuple[str | None, Path | None, Path, Path | None, Path | None]:
    tstt_commit = _ensure_tstt_repo(tstt_src)

    extracted_dir = out_dir / "extracted_nemo"
    if extracted_dir.exists():
        shutil.rmtree(extracted_dir)
    extracted_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(nemo_path, "r:*") as tar:
        try:
            tar.extractall(path=extracted_dir, filter="data")
        except TypeError:
            tar.extractall(path=extracted_dir)

    convert_py = tstt_src / "tools" / "convert.py"
    q8_path = out_dir / f"{MODEL_NAME}.q8.tstt"
    q8rs_path: Path | None = out_dir / f"{MODEL_NAME}.q8rs.tstt"
    q4_path: Path | None = out_dir / f"{MODEL_NAME}.q4.tstt"

    subprocess.run(
        [
            sys.executable,
            str(convert_py),
            str(extracted_dir),
            str(q8_path),
            "--quant",
            "q8",
            "--fold-ln",
        ],
        check=True,
    )

    add_rowsums_py = tstt_src / "tools" / "add_rowsums.py"
    if add_rowsums_py.is_file():
        try:
            subprocess.run(
                [sys.executable, str(add_rowsums_py), str(q8_path), str(q8rs_path)],
                check=True,
            )
        except Exception as exc:
            print(f"[tstt] WARNING add_rowsums.py failed (keeping q8): {exc}", flush=True)
            if q8rs_path is not None and q8rs_path.exists():
                q8rs_path.unlink(missing_ok=True)
            q8rs_path = None
    else:
        print("[tstt] WARNING add_rowsums.py not found; keeping q8.", flush=True)
        q8rs_path = None

    try:
        subprocess.run(
            [
                sys.executable,
                str(convert_py),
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

    q8rs_msg = (
        f"{q8rs_path.stat().st_size / 1e6:.2f} MB"
        if q8rs_path is not None and q8rs_path.is_file()
        else "skipped"
    )
    q4_msg = (
        f"{q4_path.stat().st_size / 1e6:.2f} MB"
        if q4_path is not None and q4_path.is_file()
        else "skipped"
    )
    print(
        f"[tstt] Exported CTC-only q8={q8_path.stat().st_size / 1e6:.2f} MB | "
        f"q8rs={q8rs_msg} | q4={q4_msg}",
        flush=True,
    )

    tstt_bin = _locate_tstt_binary(tstt_bin_pref, tstt_src)
    if tstt_bin is None:
        print(f"[tstt] WARNING tstt binary not found (checked {tstt_bin_pref})", flush=True)
    return tstt_commit, tstt_bin, q8_path, q8rs_path, q4_path


def _resolve_baseline_tstt(baseline_path: Path | None) -> Path | None:
    if baseline_path is not None and baseline_path.is_file():
        return baseline_path
    print(
        f"[eval:baseline] Local baseline not found at {baseline_path}; "
        f"trying hf_hub_download({HF_BASELINE_REPO}/{HF_BASELINE_FILENAME})...",
        flush=True,
    )
    try:
        from huggingface_hub import hf_hub_download

        downloaded = Path(
            hf_hub_download(
                repo_id=HF_BASELINE_REPO,
                filename=HF_BASELINE_FILENAME,
                repo_type="model",
            )
        )
        if downloaded.is_file():
            print(f"[eval:baseline] Downloaded baseline -> {downloaded}", flush=True)
            return downloaded
    except Exception as exc:
        print(f"[eval:baseline] WARNING baseline unavailable, skipping BEFORE eval: {exc}", flush=True)
    return None


def benchmark_tstt_suite(
    tstt_bin: Path,
    model_path: Path,
    manifest_path: Path,
    *,
    path_key: str,
    normalizer: Callable[[str], str],
    threads: int = 4,
    chunk_size: int = 128,
    kw_key: str | None = None,
) -> dict[str, Any]:
    if not manifest_path.is_file():
        return {"clips": 0, "error": f"missing manifest: {manifest_path}"}

    rows = load_eval_rows(manifest_path)
    if not rows:
        return {"clips": 0, "error": "empty manifest"}

    refs: list[str] = []
    hyps: list[str] = []
    total_audio_s = 0.0
    total_compute_s = 0.0
    kw_hits = 0
    kw_total = 0

    for start in range(0, len(rows), chunk_size):
        chunk = rows[start : start + chunk_size]
        wav_paths = [str(r[path_key]) for r in chunk]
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

        match = _RTF_RE.search(proc.stderr)
        if match:
            total_audio_s += float(match.group(1))
            total_compute_s += float(match.group(2))
        else:
            total_audio_s += sum(float(r.get("duration", r.get("dur", 0.0))) for r in chunk)
            total_compute_s += wall_s

        for row, hyp_raw in zip(chunk, out_lines):
            ref_norm = normalizer(str(row.get("text") or ""))
            hyp_norm = normalizer(hyp_raw)
            refs.append(ref_norm)
            hyps.append(hyp_norm)
            if kw_key:
                kw_norm = normalizer(str(row.get(kw_key) or ""))
                if kw_norm:
                    kw_total += 1
                    if kw_norm in hyp_norm:
                        kw_hits += 1

    metrics = compute_wer_cer(refs, hyps)
    rtf = (total_compute_s / total_audio_s) if total_audio_s > 0 else 0.0
    result: dict[str, Any] = {
        "clips": len(rows),
        "audio_sec": round(total_audio_s, 3),
        "compute_sec": round(total_compute_s, 4),
        "rtf": round(rtf, 5),
        "realtime_x": round(1.0 / rtf, 1) if rtf > 0 else 0.0,
        "wer": round(metrics["wer"], 4),
        "cer": round(metrics["cer"], 4),
        "samples": [{"ref": r, "hyp": h} for r, h in zip(refs[:5], hyps[:5])],
    }
    if kw_key:
        result["brand_kw_hits"] = kw_hits
        result["brand_kw_total"] = kw_total
        result["brand_kw_recall"] = round(kw_hits / kw_total, 4) if kw_total else 0.0
    return result


def evaluate_four_suites(
    *,
    tstt_bin: Path | None,
    model_path: Path | None,
    label: str,
    suites: Sequence[dict[str, Any]],
    threads: int,
) -> dict[str, Any]:
    if tstt_bin is None or not tstt_bin.is_file():
        return {"error": "tstt binary unavailable"}
    if model_path is None or not model_path.is_file():
        return {"error": f"{label} model unavailable"}

    print(f"[eval:{label}] Benchmarking {model_path.name} (-t {threads})...", flush=True)
    results: dict[str, Any] = {"model_file": model_path.name}
    for suite in suites:
        suite_id = suite["id"]
        try:
            res = benchmark_tstt_suite(
                tstt_bin,
                model_path,
                suite["path"],
                path_key=suite["path_key"],
                normalizer=suite["normalizer"],
                threads=threads,
                kw_key=suite.get("kw_key"),
            )
        except Exception as exc:
            print(f"[eval:{label}] WARNING suite {suite_id} failed: {exc}", flush=True)
            res = {"clips": 0, "error": str(exc)}
        results[suite_id] = res
    return results


def print_eval_summary_table(eval_results: dict[str, Any], suites: Sequence[dict[str, Any]]) -> None:
    header = f"{'Model':<14} | {'Suite':<20} | {'Clips':>5} | {'WER':>7} | {'CER':>7} | {'RTx':>7} | {'Brand Recall':>14}"
    sep = "-" * len(header)
    print("\n" + sep, flush=True)
    print(header, flush=True)
    print(sep, flush=True)
    for model_label, block in eval_results.items():
        if not isinstance(block, dict) or block.get("error"):
            err = block.get("error", "unavailable") if isinstance(block, dict) else "unavailable"
            print(f"{model_label:<14} | {'ERROR':<20} | {'-':>5} | {'-':>7} | {'-':>7} | {'-':>7} | {err}", flush=True)
            continue
        for suite in suites:
            sid = suite["id"]
            r = block.get(sid) or {}
            if r.get("error"):
                print(
                    f"{model_label:<14} | {sid:<20} | {r.get('clips', 0):>5} | {'ERR':>7} | "
                    f"{'ERR':>7} | {'-':>7} | {r['error']}",
                    flush=True,
                )
                continue
            wer_s = f"{r['wer'] * 100:.2f}%"
            cer_s = f"{r['cer'] * 100:.2f}%"
            rtx_s = f"{r['realtime_x']:.1f}x"
            if "brand_kw_recall" in r:
                br_s = f"{r['brand_kw_hits']}/{r['brand_kw_total']} ({r['brand_kw_recall'] * 100:.1f}%)"
            else:
                br_s = "-"
            print(
                f"{model_label:<14} | {sid:<20} | {r['clips']:>5} | {wer_s:>7} | "
                f"{cer_s:>7} | {rtx_s:>7} | {br_s:>14}",
                flush=True,
            )
    print(sep + "\n", flush=True)


# ---------------------------------------------------------------------------
# CLI & Main Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Local RTX 5060 Ti 16GB pure-CTC continuation trainer for 114M bilingual ID+EN "
            "(GS2 + CV11 + FLEURS + YODAS v3 clean + LibriSpeech EN), top-2 CPU soup, "
            "CTC-only .tstt export, and 4-suite before/after evaluation."
        )
    )
    p.add_argument("--init-ckpt", type=Path, default=DEFAULT_INIT_CKPT)
    p.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER_DIR)
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--tstt-src", type=Path, default=DEFAULT_TSTT_SRC)
    p.add_argument("--tstt-bin", type=Path, default=DEFAULT_TSTT_BIN)
    p.add_argument("--baseline-tstt", type=Path, default=DEFAULT_BASELINE_TSTT)

    p.add_argument("--gs2-manifest", type=Path, default=DEFAULT_GS2_MANIFEST)
    p.add_argument("--cv11-manifest", type=Path, default=DEFAULT_CV11_MANIFEST)
    p.add_argument("--fleurs-train-manifest", type=Path, default=DEFAULT_FLEURS_TRAIN_MANIFEST)
    p.add_argument("--yodas-train-manifest", type=Path, default=DEFAULT_YODAS_TRAIN_MANIFEST)
    p.add_argument("--yodas-eval-manifest", type=Path, default=DEFAULT_YODAS_EVAL_MANIFEST)
    p.add_argument("--en-train-manifest", type=Path, default=DEFAULT_EN_TRAIN_MANIFEST)
    p.add_argument("--val-id-manifest", type=Path, default=DEFAULT_VAL_ID_MANIFEST)
    p.add_argument("--val-en-manifest", type=Path, default=DEFAULT_VAL_EN_MANIFEST)
    p.add_argument("--fleurs-bench-json", type=Path, default=DEFAULT_FLEURS_BENCH_JSON)

    p.add_argument("--max-gs2", type=int, default=16000)
    p.add_argument("--max-cv11", type=int, default=6000)
    p.add_argument("--fleurs-upsample", type=int, default=2)
    p.add_argument("--yodas-upsample", type=int, default=2)
    p.add_argument("--en-upsample", type=int, default=1)
    p.add_argument("--bucket-size", type=int, default=256)

    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--precision", type=str, default="bf16-mixed")
    p.add_argument("--num-workers", type=int, default=4)

    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--min-lr", type=float, default=5e-6)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--tstt-threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--freeze-bn",
        action="store_true",
        help="Keep BatchNorm layers frozen in eval mode (required for folded-BN rescued .nemo).",
    )
    p.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast 1-epoch verification on tiny data subsets.",
    )
    return p.parse_args(argv)


def _file_size_or_none(path: Path | None) -> int | None:
    if path is not None and path.is_file():
        return path.stat().st_size
    return None


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.time()

    args.smoke_cap = 64
    if args.smoke_test:
        args.max_gs2 = min(args.max_gs2, 64)
        args.max_cv11 = min(args.max_cv11, 32)
        args.fleurs_upsample = 1
        args.yodas_upsample = 1
        args.en_upsample = 1
        args.bucket_size = min(args.bucket_size, 32)
        args.epochs = 1
        args.warmup_steps = 5

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    prep = prepare_local_manifests(args)

    nemo_path, soup_info, epoch_history, gpu_info = train_and_soup_pure_ctc(
        init_ckpt=args.init_ckpt,
        tokenizer_dir=args.tokenizer_dir,
        train_manifest=prep["train_manifest"],
        val_manifest=prep["val_combined_manifest"],
        args=args,
    )

    tstt_commit, tstt_bin, q8_path, q8rs_path, q4_path = convert_to_tstt_ctc(
        nemo_path,
        args.out_dir,
        args.tstt_src,
        args.tstt_bin,
    )

    suites: list[dict[str, Any]] = [
        {
            "id": "fleurs_id_100",
            "path": args.fleurs_bench_json,
            "path_key": "path",
            "normalizer": normalize_id_text,
        },
        {
            "id": "fleurs_id_val",
            "path": args.val_id_manifest,
            "path_key": "audio_filepath",
            "normalizer": normalize_id_text,
        },
        {
            "id": "yodas3_brand_55",
            "path": args.yodas_eval_manifest,
            "path_key": "audio_filepath",
            "normalizer": normalize_id_text,
            "kw_key": "brand_kw",
        },
        {
            "id": "librispeech_en_200",
            "path": args.val_en_manifest,
            "path_key": "audio_filepath",
            "normalizer": normalize_en_text,
        },
    ]

    eval_results: dict[str, Any] = {}
    baseline_path = _resolve_baseline_tstt(args.baseline_tstt)
    if baseline_path is not None:
        eval_results["baseline"] = evaluate_four_suites(
            tstt_bin=tstt_bin,
            model_path=baseline_path,
            label="baseline",
            suites=suites,
            threads=args.tstt_threads,
        )

    after_q8rs_target = q8rs_path if (q8rs_path is not None and q8rs_path.is_file()) else q8_path
    eval_results["after_q8rs"] = evaluate_four_suites(
        tstt_bin=tstt_bin,
        model_path=after_q8rs_target,
        label="after_q8rs",
        suites=suites,
        threads=args.tstt_threads,
    )
    if q4_path is not None and q4_path.is_file():
        eval_results["after_q4"] = evaluate_four_suites(
            tstt_bin=tstt_bin,
            model_path=q4_path,
            label="after_q4",
            suites=suites,
            threads=args.tstt_threads,
        )

    report = {
        "model": MODEL_NAME,
        "base_model": BASE_MODEL_NAME,
        "tstt_commit": tstt_commit,
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "runtime": gpu_info,
        "dataset_counts": prep["counts"],
        "epoch_history": epoch_history,
        "soup_checkpoints": soup_info,
        "artifacts": {
            "nemo_path": str(nemo_path),
            "nemo_bytes": _file_size_or_none(nemo_path),
            "q8_tstt_bytes": _file_size_or_none(q8_path),
            "q8rs_tstt_bytes": _file_size_or_none(q8rs_path),
            "q4_tstt_bytes": _file_size_or_none(q4_path),
        },
        "eval": eval_results,
        "elapsed_sec": round(time.time() - t_start, 1),
    }

    report_path = args.out_dir / "eval_report_local.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[eval] Wrote report -> {report_path}", flush=True)
    print_eval_summary_table(eval_results, suites)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
