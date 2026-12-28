#!/usr/bin/env python3
"""Colab A100 safe, resume-capable pure-CTC v5 scaling trainer for arbo-tstt-id-en-accurate-v5.

Starts from v4_scale/v4_ep00.nemo (private HF arbo-team/arbo-tstt-id-ckpts; holds final v4 Epoch 1 weights)
or resumes from the latest v5_epXX.nemo + progress.json in the private HF prefix.
Scales zero-waste Indonesian speech directly from GigaSpeech2 train_refined.tsv (FLAC/WAV),
FLEURS id_id, Common Voice 11 ID filtered, LibriSpeech clean/train.100, and optional
espnet/yodas3 shards pseudo-labeled with SDPA batched Whisper-large-v3-turbo.
Uploads every epoch .nemo and progress.json to private HF (never public HF).
"""

from __future__ import annotations

import argparse
import gc
import io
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
import types
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

MODEL_NAME = "arbo-tstt-id-en-accurate-v5"
HF_PRIVATE_REPO = "arbo-team/arbo-tstt-id-ckpts"
HF_INIT_FILENAME = "v4_scale/v4_ep00.nemo"
HF_DEFAULT_PREFIX = "v5_scale"
HF_PUBLIC_BASELINE_REPO = "arbo-team/arbo-tstt-id"
HF_PUBLIC_BASELINE_FILE = "arbo-tstt-id-en-accurate-v4.q8rs.tstt"
GS2_REPO_ID = "speechcolab/gigaspeech2"
GS2_TSV_PATH = "data/id/train_refined.tsv"
FLEURS_REPO_ID = "google/fleurs"
CV11_REPO_ID = "evanarlian/common_voice_11_0_id_filtered"
LIBRI_REPO_ID = "openslr/librispeech_asr"
YODAS_REPO_ID = "espnet/yodas3"
WHISPER_MODEL_ID = "openai/whisper-large-v3-turbo"
TSTT_REPO_URL = "https://github.com/spelabs-ai/tstt"

DEFAULT_WORK_DIR = Path("/content/arbo-v5-work")
DEFAULT_OUT_DIR = Path("/content/arbo-v5-out")
DEFAULT_TSTT_SRC = Path("/content/tstt-src")
DEFAULT_TSTT_BIN = Path("/content/tstt-src/tstt")

TARGET_SR = 16000
MIN_CLIP_SEC = 1.0
MAX_CLIP_SEC = 18.0
MIN_CPS = 3.5
MAX_CPS = 24.0
MAX_UNK_RATE = 0.005
MAX_ID_INT = 999_999_999
MIN_DISK_GB = 30.0
DISK_WARN_GB = 25.0
MIN_DISK_GB_SMOKE = 5.0
LOW_VRAM_THRESHOLD_GB = 20.0
HF_UPLOAD_RETRIES = 3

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
_ALPHA_ALLOWED_RE = re.compile(r"[^a-z'\s]+")
_SPACE_RE = re.compile(r"\s+")
_EDGE_APOS_RE = re.compile(r"(?:^|\s)'+|'+(?:\s|$)")
_CV11_TRAIN_SHARD_RE = re.compile(r"^data/train-.*\.parquet$")
_EP_NEMO_RE = re.compile(r"^v5_ep(\d+)\.nemo$")
_RTF_RE = re.compile(r"audio\s+([0-9.]+)\s+s,\s+compute\s+([0-9.]+)\s+s")

_SUBTITLE_CREDITS = (
    "sub indo",
    "subtitle",
    "subscribe",
    "amara.org",
)

_MALAY_WORD_MARKERS = frozenset(
    {
        "kerana",
        "faham",
        "bahawa",
        "cikgu",
        "encik",
        "puan",
        "ringgit",
        "malaysia",
        "kitorang",
        "korang",
        "hampa",
        "hangpa",
        "depa",
        "takde",
        "takda",
        "takleh",
        "takkanlah",
        "syok",
        "seronok",
        "kelakar",
        "sempoi",
        "pegi",
        "stesen",
        "universiti",
        "syarikat",
        "basikal",
        "lori",
        "budak",
        "awak",
        "mahu",
        "hendak",
        "tengok",
        "cakap",
        "jom",
        "sahaja",
        "elok",
        "bandaraya",
        "selangor",
        "johor",
        "penang",
        "kelantan",
        "terengganu",
        "kedah",
        "perlis",
        "melaka",
        "sarawak",
        "sabah",
        "putrajaya",
        "pahang",
        "perak",
        "seremban",
        "ipoh",
        "petaling",
        "subang",
        "klang",
        "berhad",
        "sdn",
        "bhd",
        "bumbung",
        "tingkap",
        "bilik",
        "pejabat",
        "pasaraya",
        "tandas",
        "telefon",
        "televisyen",
        "khabar",
        "bising",
        "degil",
        "senyap",
        "sekejap",
        "laju",
        "perlahan",
    }
)

_MALAY_PHRASE_MARKERS = (
    "macam mana",
    "apa khabar",
    "kat sini",
    "kat situ",
    "kat mana",
    "tak nak",
    "tak boleh",
    "tak ada",
    "macam ni",
    "macam tu",
    "nak pergi",
    "sdn bhd",
    "kuala lumpur",
    "pulau pinang",
    "negeri sembilan",
    "selamat petang",
)

_WHITESPACE_CTRL_TABLE = str.maketrans({"\t": " ", "\r": " ", "\n": " ", "\u00a0": " "})
_APOS_TABLE = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201b": "'",
        "\u02bc": "'",
        "`": "'",
    }
)


# ---------------------------------------------------------------------------
# Domain Types
# ---------------------------------------------------------------------------


@dataclass
class ProgressState:
    model_name: str = MODEL_NAME
    status: str = "initializing"
    last_epoch: int = -1
    best_epoch: int | None = None
    best_val_wer: float | None = None
    best_nemo_name: str | None = None
    hf_prefix: str = HF_DEFAULT_PREFIX
    epochs: list[dict[str, Any]] = field(default_factory=list)
    dataset_counts: dict[str, Any] = field(default_factory=dict)
    elapsed_sec: float = 0.0
    error: str | None = None
    updated_at_utc: str = ""

    def touch(self, t_start: float) -> None:
        self.elapsed_sec = round(max(0.0, time.time() - t_start), 1)
        self.updated_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProgressState":
        valid_keys = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)


@dataclass(frozen=True)
class PreflightResult:
    token_source: str
    gpu_name: str
    vram_gb: float
    free_disk_gb: float
    batch_size: int
    grad_accum: int
    precision: str
    resume_nemo_name: str | None = None
    resume_progress: dict[str, Any] | None = None


@dataclass(frozen=True)
class FilterStats:
    raw: int = 0
    kept: int = 0
    dropped: dict[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Pure Text Normalization, Filtering, & Metrics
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
    s = s.translate(_APOS_TABLE)
    decomposed = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return s.lower()


def normalize_id_text(text: str) -> str:
    """Normalize Indonesian text converting digits to Indonesian words."""
    if not text:
        return ""
    s = _fold_ascii_lower(text)
    s = _ID_THOUSANDS_RE.sub(_replace_id_thousands, s)
    s = _INT_TOKEN_RE.sub(_replace_id_int, s)
    s = _ALPHA_ALLOWED_RE.sub(" ", s)
    s = _EDGE_APOS_RE.sub(" ", s)
    return _SPACE_RE.sub(" ", s).strip()


def normalize_id_no_digit(text: str) -> str:
    """Normalize Indonesian text to [a-z' ] dropping any digit characters."""
    if not text:
        return ""
    s = _fold_ascii_lower(text)
    s = _ALPHA_ALLOWED_RE.sub(" ", s)
    s = _EDGE_APOS_RE.sub(" ", s)
    return _SPACE_RE.sub(" ", s).strip()


def normalize_en_text(text: str) -> str:
    """Normalize English transcript to lowercase [a-z' ] matching the ID BPE alphabet."""
    if not text:
        return ""
    s = _fold_ascii_lower(text)
    s = _ALPHA_ALLOWED_RE.sub(" ", s)
    s = _EDGE_APOS_RE.sub(" ", s)
    return _SPACE_RE.sub(" ", s).strip()


def has_subtitle_credit(text: str) -> bool:
    low = text.lower()
    return any(marker in low for marker in _SUBTITLE_CREDITS)


def has_repeated_word_loop(text: str, ngram_size: int = 4) -> bool:
    """Detect repeated 4-word loops (consecutive or >=3 occurrences) and 1-word x4 runs."""
    words = text.lower().split()
    if not words:
        return False

    run = 1
    for i in range(1, len(words)):
        if words[i] == words[i - 1]:
            run += 1
            if run >= 4:
                return True
        else:
            run = 1

    if len(words) < ngram_size * 2:
        return False

    counts: dict[tuple[str, ...], int] = {}
    for i in range(len(words) - ngram_size + 1):
        gram = tuple(words[i : i + ngram_size])
        if i >= ngram_size and tuple(words[i - ngram_size : i]) == gram:
            return True
        next_count = counts.get(gram, 0) + 1
        if next_count >= 3:
            return True
        counts[gram] = next_count
    return False


def filter_transcript_strict(
    raw_text: str,
    duration: float | None = None,
    *,
    drop_digits: bool = True,
    min_sec: float = MIN_CLIP_SEC,
    max_sec: float = MAX_CLIP_SEC,
    min_cps: float = MIN_CPS,
    max_cps: float = MAX_CPS,
) -> tuple[str | None, str | None]:
    """Filter raw transcript strictly; returns (normalized_text, None) or (None, reason)."""
    if duration is not None and not (min_sec <= duration <= max_sec):
        return None, "duration"
    if not raw_text or not raw_text.strip():
        return None, "empty"

    nfkc_raw = unicodedata.normalize("NFKC", raw_text).lower()
    if drop_digits and _DIGIT_RE.search(nfkc_raw):
        return None, "digit"
    if has_subtitle_credit(nfkc_raw):
        return None, "subtitle_credit"

    norm = normalize_id_no_digit(nfkc_raw) if drop_digits else normalize_id_text(nfkc_raw)
    if not norm:
        return None, "empty"
    if has_subtitle_credit(norm):
        return None, "subtitle_credit"
    if has_repeated_word_loop(norm, ngram_size=4):
        return None, "loop"

    if duration is not None and duration > 0:
        cps = len(norm) / duration
        if cps < min_cps or cps > max_cps:
            return None, "cps"
    return norm, None


def is_malay_text(text: str) -> bool:
    """Return True if a normalized clip contains Malay-skewed lexical or phrase markers."""
    low = text.lower()
    if any(phrase in low for phrase in _MALAY_PHRASE_MARKERS):
        return True
    tokens = set(low.split())
    return any(tok in _MALAY_WORD_MARKERS for tok in tokens)


def is_malay_video(transcripts: Sequence[str], min_ratio: float = 0.15) -> tuple[bool, float]:
    """Return (is_malay, ratio) where ratio is fraction of non-empty clips matching Malay markers."""
    non_empty = [t for t in transcripts if t and t.strip()]
    if not non_empty:
        return False, 0.0
    hits = sum(1 for t in non_empty if is_malay_text(t))
    ratio = hits / len(non_empty)
    return ratio >= min_ratio, round(ratio, 4)


def check_finite_value(value: float, step: int, label: str = "loss") -> None:
    """Raise RuntimeError if metric is NaN or Inf so training aborts before burning CU."""
    if not math.isfinite(value):
        raise RuntimeError(
            f"[nan_abort] Non-finite {label}={value!r} detected at step {step}; aborting run."
        )


def should_check_step(step: int, initial_steps: int = 10, every_n: int = 200) -> bool:
    return step < initial_steps or (step > 0 and step % every_n == 0)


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


def dedup_train_against_eval(
    train_rows: Sequence[dict[str, Any]],
    eval_texts: set[str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Drop training rows whose normalized text appears in eval_texts; report collisions per source."""
    kept: list[dict[str, Any]] = []
    dropped_by_source: dict[str, int] = {}
    for row in train_rows:
        txt = str(row.get("text") or "").strip()
        if txt in eval_texts:
            src = str(row.get("source") or "unknown")
            dropped_by_source[src] = dropped_by_source.get(src, 0) + 1
            continue
        kept.append(row)
    return kept, dropped_by_source


# ---------------------------------------------------------------------------
# Token Resolution, Disk Cleanup, & Private HF Helpers
# ---------------------------------------------------------------------------


def resolve_hf_token(env_name: str = "HF_TOKEN") -> tuple[str | None, str]:
    """Resolve HF token without printing or logging its value."""
    val = os.environ.get(env_name, "").strip()
    if val:
        return val, f"env:{env_name}"

    for candidate in (
        Path("/root/.cache/huggingface/token"),
        Path.home() / ".cache" / "huggingface" / "token",
    ):
        if candidate.is_file():
            tok = candidate.read_text(encoding="utf-8").strip()
            if tok:
                return tok, f"file:{candidate}"

    try:
        from google.colab import userdata  # type: ignore

        tok = (userdata.get("HF_TOKEN") or "").strip()
        if tok:
            return tok, "colab:userdata.HF_TOKEN"
    except Exception:
        pass

    return None, "missing"


def _delete_hf_cached_file(cached_path: str | Path) -> None:
    """Delete both HF hub snapshot symlink and its resolved blob target immediately."""
    p = Path(cached_path)
    targets: list[Path] = []
    try:
        real = p.resolve(strict=False)
        if real != p:
            targets.append(real)
    except OSError:
        pass
    targets.append(p)
    for target in targets:
        try:
            if target.is_file() or target.is_symlink():
                target.unlink(missing_ok=True)
        except OSError as exc:
            print(f"[cleanup] WARNING failed removing {target}: {exc}", flush=True)


def _nearest_existing_dir(path: Path) -> Path:
    cur = path.resolve(strict=False)
    while not cur.exists() and cur != cur.parent:
        cur = cur.parent
    return cur


def _join_hf_path(prefix: str, filename: str) -> str:
    clean = prefix.strip().strip("/")
    return f"{clean}/{filename}" if clean else filename


def upload_file_with_retry(
    *,
    local_path: Path,
    repo_id: str,
    path_in_repo: str,
    token: str,
    repo_type: str = "model",
    max_retries: int = HF_UPLOAD_RETRIES,
) -> None:
    """Upload a single file to Hugging Face with retry backoff; raises on persistent failure."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                repo_type=repo_type,
                token=token,
            )
            size_mb = local_path.stat().st_size / (1024 * 1024)
            print(
                f"[hf:upload] {local_path.name} ({size_mb:.2f} MB) -> {repo_id}/{path_in_repo}",
                flush=True,
            )
            return
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                wait_s = 5 * (2 ** (attempt - 1))
                print(
                    f"[hf:upload] Retry {attempt}/{max_retries} failed for {path_in_repo}: "
                    f"{exc}; sleeping {wait_s}s",
                    flush=True,
                )
                time.sleep(wait_s)
    raise RuntimeError(
        f"Failed uploading {local_path} to {repo_id}/{path_in_repo} after {max_retries} attempts: {last_exc}"
    )


def write_json_atomic(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_jsonl_atomic(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def count_jsonl_rows(path: Path) -> int:
    if not path.is_file():
        return 0
    count = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                count += 1
    return count


def manifest_is_live(path: Path, min_rows: int = 1) -> bool:
    if not path.is_file():
        return False
    rows = read_jsonl_rows(path)
    if len(rows) < min_rows:
        return False
    sample_fp = str(rows[0].get("audio_filepath") or "")
    return bool(sample_fp) and Path(sample_fp).is_file()


def _find_latest_hf_epoch_nemo(files: Sequence[str], hf_prefix: str) -> tuple[int, str] | None:
    clean_prefix = hf_prefix.strip().strip("/")
    prefix_slash = f"{clean_prefix}/" if clean_prefix else ""
    best: tuple[int, str] | None = None
    for fn in files:
        if prefix_slash and not fn.startswith(prefix_slash):
            continue
        name = fn[len(prefix_slash) :] if prefix_slash else fn
        if "/" in name:
            continue
        m = _EP_NEMO_RE.match(name)
        if not m:
            continue
        ep = int(m.group(1))
        if best is None or ep > best[0]:
            best = (ep, fn)
    return best


def _free_disk_gb(path: Path) -> float:
    return shutil.disk_usage(_nearest_existing_dir(path)).free / (1024**3)


def _log_disk_headroom(label: str, path: Path, warn_gb: float = DISK_WARN_GB) -> float:
    probe = _nearest_existing_dir(path)
    free_gb = _free_disk_gb(probe)
    print(f"[disk:{label}] {free_gb:.1f} GB free on {probe}", flush=True)
    if free_gb < warn_gb:
        print(
            f"[disk:{label}] WARNING free disk {free_gb:.1f} GB is below soft threshold {warn_gb:.1f} GB.",
            flush=True,
        )
    return free_gb


def _resolve_batch_config(
    args: argparse.Namespace,
    vram_gb: float,
    user_set_batch: bool,
) -> tuple[int, int]:
    bs = int(args.batch_size)
    ga = int(args.grad_accum)
    if user_set_batch or vram_gb <= 0:
        return bs, ga
    cap: int | None = None
    tier = ""
    if vram_gb >= 70.0:
        return bs, ga
    if vram_gb >= 35.0:
        cap = 64
        tier = "35-70 GB"
    elif vram_gb >= LOW_VRAM_THRESHOLD_GB:
        cap = 32
        tier = "20-35 GB"
    else:
        cap = 16
        tier = f"< {LOW_VRAM_THRESHOLD_GB:.0f} GB"
    if bs > cap:
        eff = bs * ga
        bs = cap
        ga = max(1, (eff + bs - 1) // bs)
        print(
            f"[preflight] WARNING GPU VRAM {vram_gb:.1f} GB ({tier}); "
            f"auto-adjusting to batch_size={bs}, grad_accum={ga} (eff={bs * ga})",
            flush=True,
        )
    return bs, ga


def preflight_check(args: argparse.Namespace, argv: Sequence[str]) -> tuple[PreflightResult, str]:
    """Fail fast in <15s on missing packages, tokens, gated/private HF access, GPU, or disk."""
    t0 = time.time()
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "12")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "12")

    required_pkgs = ["torch", "nemo", "soundfile", "pyarrow", "sentencepiece", "huggingface_hub"]
    if args.yodas_shards:
        required_pkgs.append("transformers")
    missing_pkgs: list[str] = []
    for pkg in required_pkgs:
        try:
            __import__(pkg)
        except Exception:
            missing_pkgs.append(pkg)
    if missing_pkgs:
        raise RuntimeError(
            f"[preflight] Missing required Python packages: {missing_pkgs}. "
            f"Install them before launching training."
        )

    token, token_source = resolve_hf_token(args.hf_token_env)
    if not token:
        raise RuntimeError(
            f"[preflight] HF token not found (checked env:{args.hf_token_env}, "
            "/root/.cache/huggingface/token, and colab userdata HF_TOKEN). "
            "Set HF_TOKEN with access to gated speechcolab/gigaspeech2 and private "
            f"{args.hf_ckpt_repo}."
        )
    print(f"[preflight] Resolved HF token via {token_source} (value redacted).", flush=True)

    from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url

    api = HfApi(token=token)
    try:
        api.dataset_info(GS2_REPO_ID, token=token)
        gs2_url = hf_hub_url(repo_id=GS2_REPO_ID, filename=GS2_TSV_PATH, repo_type="dataset")
        get_hf_file_metadata(gs2_url, token=token, timeout=12)
    except Exception as exc:
        raise RuntimeError(
            f"[preflight] Cannot access gated dataset {GS2_REPO_ID}/{GS2_TSV_PATH}: {exc}. "
            "Accept the GigaSpeech2 license on Hugging Face and verify HF_TOKEN has read access."
        ) from exc
    print(f"[preflight] Verified access to gated {GS2_REPO_ID}/{GS2_TSV_PATH}.", flush=True)

    resume_nemo_name: str | None = None
    resume_progress: dict[str, Any] | None = None
    try:
        repo_info = api.model_info(args.hf_ckpt_repo, token=token)
        repo_files = [s.rfilename for s in (repo_info.siblings or [])]
    except Exception as exc:
        raise RuntimeError(
            f"[preflight] Cannot access private checkpoint repo {args.hf_ckpt_repo}: {exc}. "
            "Verify HF_TOKEN has read/write access to this repository."
        ) from exc
    print(f"[preflight] Verified access to private {args.hf_ckpt_repo} ({len(repo_files)} files).", flush=True)

    if args.resume_from_hf:
        latest = _find_latest_hf_epoch_nemo(repo_files, args.hf_prefix)
        if latest is None:
            raise RuntimeError(
                f"[preflight] --resume-from-hf set, but no v5_epXX.nemo found under "
                f"{args.hf_ckpt_repo}/{args.hf_prefix}."
            )
        resume_nemo_name = latest[1]
        prog_repo_path = _join_hf_path(args.hf_prefix, "progress.json")
        if prog_repo_path in repo_files:
            from huggingface_hub import hf_hub_download

            prog_local = Path(
                hf_hub_download(
                    repo_id=args.hf_ckpt_repo,
                    filename=prog_repo_path,
                    repo_type="model",
                    token=token,
                )
            )
            resume_progress = json.loads(prog_local.read_text(encoding="utf-8"))
        print(
            f"[preflight] Resume target found: {resume_nemo_name} (progress={'yes' if resume_progress else 'no'})",
            flush=True,
        )
    elif args.init_nemo is not None:
        if not args.init_nemo.is_file():
            raise RuntimeError(f"[preflight] --init-nemo file not found: {args.init_nemo}")
    else:
        if args.init_hf_file not in repo_files:
            raise RuntimeError(
                f"[preflight] Init model {args.init_hf_file} not found in {args.hf_ckpt_repo}. "
                f"Pass --init-nemo or --init-hf-file to override."
            )

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "[preflight] CUDA GPU is required for Colab A100 v5 scaling trainer, but none detected."
        )
    props = torch.cuda.get_device_properties(0)
    gpu_name = props.name
    vram_gb = props.total_memory / (1024**3)
    user_set_batch = any(a == "--batch-size" or a.startswith("--batch-size=") for a in argv)
    batch_size, grad_accum = _resolve_batch_config(args, vram_gb, user_set_batch)
    precision = args.precision
    if precision == "bf16-mixed" and not torch.cuda.is_bf16_supported():
        print("[preflight] WARNING bf16 unsupported on this GPU; falling back to 16-mixed.", flush=True)
        precision = "16-mixed"

    disk_probe = _nearest_existing_dir(args.work_dir)
    free_disk_gb = shutil.disk_usage(disk_probe).free / (1024**3)
    min_disk_req = MIN_DISK_GB_SMOKE if args.smoke_test else MIN_DISK_GB
    if free_disk_gb < min_disk_req:
        raise RuntimeError(
            f"[preflight] Insufficient free disk on {disk_probe}: {free_disk_gb:.1f} GB free "
            f"(requires >= {min_disk_req:.1f} GB)."
        )

    res = PreflightResult(
        token_source=token_source,
        gpu_name=gpu_name,
        vram_gb=round(vram_gb, 2),
        free_disk_gb=round(free_disk_gb, 2),
        batch_size=batch_size,
        grad_accum=grad_accum,
        precision=precision,
        resume_nemo_name=resume_nemo_name,
        resume_progress=resume_progress,
    )
    print(
        f"[preflight] OK in {time.time() - t0:.1f}s | GPU={gpu_name} ({vram_gb:.1f} GB) | "
        f"disk={free_disk_gb:.1f} GB free | bs={batch_size}x{grad_accum} (eff={batch_size * grad_accum}) | "
        f"precision={precision}",
        flush=True,
    )
    return res, token


# ---------------------------------------------------------------------------
# Audio Decoding & Dataset Collectors (FLAC PCM_16, Zero-Waste Cleanup)
# ---------------------------------------------------------------------------


def _decode_audio_bytes(raw: bytes, ext_hint: str = ".wav") -> tuple[Any, int] | tuple[None, None]:
    import numpy as np
    import soundfile as sf

    try:
        audio, sr = sf.read(io.BytesIO(raw), dtype="float32")
        return audio, int(sr)
    except Exception:
        pass

    try:
        import torchaudio

        wav_tensor, sr = torchaudio.load(io.BytesIO(raw))
        return wav_tensor.transpose(0, 1).contiguous().numpy().astype(np.float32), int(sr)
    except Exception:
        pass

    if shutil.which("ffmpeg") is not None:
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-ac",
            "1",
            "-ar",
            str(TARGET_SR),
            "-f",
            "f32le",
            "pipe:1",
        ]
        try:
            proc = subprocess.run(cmd, input=raw, capture_output=True, check=False, timeout=30)
            if proc.returncode == 0 and proc.stdout:
                samples = np.frombuffer(proc.stdout, dtype=np.float32).copy()
                if samples.size > 0:
                    return samples, TARGET_SR
        except Exception:
            pass
    del ext_hint
    return None, None


def _resample_to_16k(samples: Any, sr: int) -> Any:
    import numpy as np

    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if sr == TARGET_SR:
        return arr
    try:
        import soxr

        return soxr.resample(arr, sr, TARGET_SR).astype(np.float32)
    except ImportError:
        from math import gcd
        from scipy.signal import resample_poly

        g = gcd(sr, TARGET_SR)
        return resample_poly(arr, TARGET_SR // g, sr // g).astype(np.float32)


def _extract_audio_array(audio_obj: Any) -> tuple[Any, int] | tuple[None, None]:
    import numpy as np
    import soundfile as sf

    if isinstance(audio_obj, dict):
        if audio_obj.get("array") is not None and audio_obj.get("sampling_rate"):
            return np.asarray(audio_obj["array"], dtype=np.float32), int(audio_obj["sampling_rate"])
        if audio_obj.get("bytes"):
            return _decode_audio_bytes(bytes(audio_obj["bytes"]))
        if audio_obj.get("path") and Path(audio_obj["path"]).is_file():
            try:
                audio, sr = sf.read(audio_obj["path"], dtype="float32")
                return audio, int(sr)
            except Exception:
                return None, None
    elif isinstance(audio_obj, (bytes, bytearray)):
        return _decode_audio_bytes(bytes(audio_obj))
    return None, None


def write_pcm16_flac(
    samples: Any,
    sr: int,
    out_flac: Path,
    *,
    min_sec: float = MIN_CLIP_SEC,
    max_sec: float = MAX_CLIP_SEC,
    enforce_duration: bool = True,
) -> float | None:
    import numpy as np
    import soundfile as sf

    arr = _resample_to_16k(samples, sr)
    dur = float(len(arr)) / float(TARGET_SR)
    if enforce_duration and not (min_sec <= dur <= max_sec):
        return None
    if dur <= 0.0:
        return None

    out_flac.parent.mkdir(parents=True, exist_ok=True)
    sf.write(
        str(out_flac),
        np.clip(arr, -1.0, 1.0),
        TARGET_SR,
        format="FLAC",
        subtype="PCM_16",
    )
    return round(dur, 4)


def write_pcm16_wav(
    samples: Any,
    sr: int,
    out_wav: Path,
    *,
    min_sec: float = MIN_CLIP_SEC,
    max_sec: float = MAX_CLIP_SEC,
    enforce_duration: bool = True,
) -> float | None:
    """Write mono 16 kHz PCM16 WAV via stdlib wave (avoids FLAC encoder CPU overhead)."""
    import wave
    import numpy as np

    arr = _resample_to_16k(samples, sr)
    dur = float(len(arr)) / float(TARGET_SR)
    if enforce_duration and not (min_sec <= dur <= max_sec):
        return None
    if dur <= 0.0:
        return None

    pcm16 = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_SR)
        wf.writeframes(pcm16.tobytes())
    return round(dur, 4)


def _gs2_wav_header_info(raw: bytes) -> tuple[bool, float]:
    """Return (is_16k_mono_pcm16_wav, duration_sec) using stdlib wave."""
    import io
    import wave

    if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        return False, 0.0
    try:
        with wave.open(io.BytesIO(raw), "rb") as wf:
            if wf.getcomptype() != "NONE":
                return False, 0.0
            if wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == TARGET_SR:
                return True, float(wf.getnframes()) / float(TARGET_SR)
            return False, float(wf.getnframes()) / float(max(wf.getframerate(), 1))
    except Exception:
        return False, 0.0


_GS2_RAW_TRANSCRIPTS: dict[str, str] = {}


def _process_gs2_shard_worker(
    shard: int,
    tar_path_str: str,
    audio_dir_str: str,
) -> tuple[int, list[dict[str, Any]], dict[str, int]]:
    """Extract one GS2 tar.gz shard: raw-copy 16kHz mono PCM16 WAVs (no re-encode), fallback FLAC."""
    tar_path = Path(tar_path_str)
    audio_dir = Path(audio_dir_str)
    shard_transcripts = _GS2_RAW_TRANSCRIPTS
    rows: list[dict[str, Any]] = []
    drops: dict[str, int] = {}
    local_idx = 0
    try:
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tf:
                if not member.isfile() or not member.name.endswith((".wav", ".flac")):
                    continue
                stem = Path(member.name).stem
                raw_text = shard_transcripts.get(stem)
                if not raw_text:
                    continue
                norm_text, reason = filter_transcript_strict(raw_text, duration=None, drop_digits=True)
                if norm_text is None:
                    key = reason or "text"
                    drops[key] = drops.get(key, 0) + 1
                    continue
                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                raw = extracted.read()
                is_pcm16_16k, dur = _gs2_wav_header_info(raw)
                if is_pcm16_16k:
                    _, reason = filter_transcript_strict(norm_text, duration=dur, drop_digits=False)
                    if reason is not None:
                        drops[reason] = drops.get(reason, 0) + 1
                        continue
                    out_path = audio_dir / f"gs2_s{shard:03d}_{local_idx:06d}.wav"
                    out_path.write_bytes(raw)
                    saved_dur = round(dur, 4)
                else:
                    samples, sr = _decode_audio_bytes(raw)
                    if samples is None or sr is None:
                        drops["decode"] = drops.get("decode", 0) + 1
                        continue
                    dur = float(len(samples)) / float(sr)
                    _, reason = filter_transcript_strict(norm_text, duration=dur, drop_digits=False)
                    if reason is not None:
                        drops[reason] = drops.get(reason, 0) + 1
                        continue
                    out_path = audio_dir / f"gs2_s{shard:03d}_{local_idx:06d}.flac"
                    saved_dur = write_pcm16_flac(samples, sr, out_path)
                    if saved_dur is None:
                        drops["duration"] = drops.get("duration", 0) + 1
                        continue
                rows.append(
                    {
                        "audio_filepath": str(out_path.resolve()),
                        "duration": saved_dur,
                        "text": norm_text,
                        "source": "gs2_id",
                    }
                )
                local_idx += 1
    finally:
        _delete_hf_cached_file(str(tar_path))
    return shard, rows, drops


def collect_gigaspeech2_flac(
    *,
    out_manifest: Path,
    audio_dir: Path,
    max_clips: int,
    hf_token: str,
    force_rebuild: bool = False,
) -> tuple[int, dict[str, int]]:
    """Fast parallel GS2 shard extractor: raw-copies 16kHz mono WAVs, deletes each tar immediately."""
    if max_clips <= 0:
        return 0, {}
    if not force_rebuild and manifest_is_live(out_manifest):
        existing = count_jsonl_rows(out_manifest)
        if existing >= max_clips:
            print(f"[data:gs2_id] Reusing manifest ({existing} clips): {out_manifest}", flush=True)
            return existing, {"reused": existing}

    from concurrent.futures import ProcessPoolExecutor, as_completed
    from huggingface_hub import hf_hub_download

    t0 = time.time()
    print(f"[data:gs2_id] Downloading {GS2_REPO_ID}/{GS2_TSV_PATH}...", flush=True)
    tsv_path = hf_hub_download(
        repo_id=GS2_REPO_ID,
        filename=GS2_TSV_PATH,
        repo_type="dataset",
        token=hf_token,
    )

    # Fast load raw transcripts (~4-6s instead of ~240s); strict-filter only extracted clips.
    global _GS2_RAW_TRANSCRIPTS
    _GS2_RAW_TRANSCRIPTS = {}
    with open(tsv_path, "r", encoding="utf-8") as fh:
        for line in fh:
            tab = line.find("\t")
            if tab <= 0:
                continue
            _GS2_RAW_TRANSCRIPTS[line[:tab].strip()] = line[tab + 1 :].rstrip("\r\n")
    print(
        f"[data:gs2_id] Fast-loaded {len(_GS2_RAW_TRANSCRIPTS)} raw transcripts in {time.time() - t0:.1f}s",
        flush=True,
    )

    audio_dir.mkdir(parents=True, exist_ok=True)
    tmp_manifest = out_manifest.with_suffix(".tmp.jsonl")
    kept = 0
    drop_counts: dict[str, int] = {}

    import multiprocessing as mp

    n_workers = min(10, max(2, (os.cpu_count() or 2) - 2))
    wave_size = n_workers
    use_fork = "fork" in mp.get_all_start_methods()
    _log_disk_headroom("gs2_before", audio_dir)
    print(
        f"[data:gs2_id] Parallel fast-extract (workers={n_workers}, fork={use_fork}, raw PCM16 WAV copy)...",
        flush=True,
    )

    next_shard = 0
    done_eof = False
    ctx = mp.get_context("fork") if use_fork else None
    with tmp_manifest.open("w", encoding="utf-8", newline="\n") as fh:
        pool = ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) if use_fork else None
        try:
            while kept < max_clips and not done_eof and next_shard < 128:
                wave: list[tuple[int, str]] = []
                need_est = max(1, (max_clips - kept + 6999) // 7000)
                batch_n = min(wave_size, need_est, 128 - next_shard)
                for _ in range(batch_n):
                    shard = next_shard
                    next_shard += 1
                    shard_name = f"data/id/train/{shard}.tar.gz"
                    try:
                        tar_path = hf_hub_download(
                            repo_id=GS2_REPO_ID,
                            filename=shard_name,
                            repo_type="dataset",
                            token=hf_token,
                        )
                        wave.append((shard, tar_path))
                    except Exception as exc:
                        print(f"[data:gs2_id] Stopping at shard {shard} ({shard_name}): {exc}", flush=True)
                        done_eof = True
                        break
                if not wave:
                    break

                if pool is not None:
                    futs = {
                        pool.submit(_process_gs2_shard_worker, shard, tar_path, str(audio_dir)): shard
                        for shard, tar_path in wave
                    }
                    results_iter = (fut.result() for fut in as_completed(futs))
                else:
                    results_iter = (
                        _process_gs2_shard_worker(shard, tar_path, str(audio_dir)) for shard, tar_path in wave
                    )

                for shard_id, rows, drops in results_iter:
                    for k, v in drops.items():
                        drop_counts[k] = drop_counts.get(k, 0) + v
                    for r in rows:
                        if kept < max_clips:
                            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                            kept += 1
                        else:
                            Path(r["audio_filepath"]).unlink(missing_ok=True)
                    print(
                        f"[data:gs2_id] shard {shard_id:02d} done (+{len(rows)} raw) | kept={kept}/{max_clips} ({time.time() - t0:.1f}s)",
                        flush=True,
                    )
                gc.collect()
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

    _GS2_RAW_TRANSCRIPTS.clear()
    gc.collect()
    if kept == 0:
        tmp_manifest.unlink(missing_ok=True)
        raise RuntimeError("0 usable GS2 ID clips extracted from speechcolab/gigaspeech2.")
    tmp_manifest.replace(out_manifest)
    _log_disk_headroom("gs2_after", audio_dir)
    print(
        f"[data:gs2_id] Saved {kept} clips -> {out_manifest} "
        f"(dropped={drop_counts}, {time.time() - t0:.1f}s)",
        flush=True,
    )
    return kept, drop_counts


def _extract_row_text(row: dict[str, Any]) -> str:
    for key in ("transcription", "sentence", "text", "raw_transcription", "transcript"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def _extract_row_audio(row: dict[str, Any]) -> Any:
    for key in ("audio", "mp3", "wav"):
        val = row.get(key)
        if val is not None:
            return val
    return None


def collect_fleurs_id_flac(
    *,
    split: str,
    out_manifest: Path,
    audio_dir: Path,
    max_clips: int | None,
    hf_token: str,
    enforce_duration: bool = True,
    force_rebuild: bool = False,
) -> int:
    """Download google/fleurs id_id parquet split and save 16 kHz mono FLAC clips."""
    tag = f"fleurs_id_{split}"
    if not force_rebuild and manifest_is_live(out_manifest):
        existing = count_jsonl_rows(out_manifest)
        print(f"[data:{tag}] Reusing manifest ({existing} clips): {out_manifest}", flush=True)
        return existing

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    t0 = time.time()
    filename = f"id_id/{split}/0000.parquet"
    print(f"[data:{tag}] Downloading {FLEURS_REPO_ID}/{filename} (refs/convert/parquet)...", flush=True)
    parquet_path = hf_hub_download(
        repo_id=FLEURS_REPO_ID,
        filename=filename,
        repo_type="dataset",
        revision="refs/convert/parquet",
        token=hf_token,
    )
    try:
        rows = pq.read_table(parquet_path).to_pylist()
    finally:
        _delete_hf_cached_file(parquet_path)

    audio_dir.mkdir(parents=True, exist_ok=True)
    tmp_manifest = out_manifest.with_suffix(".tmp.jsonl")
    kept = 0
    skipped = 0
    with tmp_manifest.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            if max_clips is not None and kept >= max_clips:
                break
            raw_text = _extract_row_text(row)
            text_numwords = normalize_id_text(raw_text)
            text_nodigit = normalize_id_no_digit(raw_text)
            if not text_numwords:
                skipped += 1
                continue
            samples, sr = _extract_audio_array(_extract_row_audio(row))
            if samples is None or sr is None:
                skipped += 1
                continue
            flac_path = audio_dir / f"{tag}_{kept:07d}.flac"
            dur = write_pcm16_flac(
                samples,
                sr,
                flac_path,
                enforce_duration=enforce_duration,
            )
            if dur is None:
                skipped += 1
                continue
            entry: dict[str, Any] = {
                "audio_filepath": str(flac_path.resolve()),
                "duration": dur,
                "text": text_numwords,
                "text_no_digit": text_nodigit,
                "has_digit": bool(_DIGIT_RE.search(unicodedata.normalize("NFKC", raw_text))),
                "source": tag,
            }
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            kept += 1

    if kept == 0:
        tmp_manifest.unlink(missing_ok=True)
        raise RuntimeError(f"0 usable clips extracted for {tag}.")
    tmp_manifest.replace(out_manifest)
    print(
        f"[data:{tag}] Saved {kept} FLAC clips (skipped={skipped}) -> {out_manifest} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return kept


def collect_cv11_id_flac(
    *,
    out_manifest: Path,
    audio_dir: Path,
    max_clips: int,
    hf_token: str,
    force_rebuild: bool = False,
) -> int:
    """Download evanarlian/common_voice_11_0_id_filtered train shards, deleting blobs immediately."""
    tag = "cv11_id"
    if max_clips <= 0:
        return 0
    if not force_rebuild and manifest_is_live(out_manifest):
        existing = count_jsonl_rows(out_manifest)
        if existing >= max_clips:
            print(f"[data:{tag}] Reusing manifest ({existing} clips): {out_manifest}", flush=True)
            return existing

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    t0 = time.time()
    api = HfApi(token=hf_token)
    try:
        all_files = api.list_repo_files(repo_id=CV11_REPO_ID, repo_type="dataset")
    except Exception as exc:
        print(f"[data:{tag}] WARNING list_repo_files failed: {exc}; skipping CV11.", flush=True)
        return 0
    parquet_files = sorted(fn for fn in all_files if _CV11_TRAIN_SHARD_RE.match(fn))
    if not parquet_files:
        print(f"[data:{tag}] WARNING no train parquet shards found in {CV11_REPO_ID}; skipping.", flush=True)
        return 0

    audio_dir.mkdir(parents=True, exist_ok=True)
    tmp_manifest = out_manifest.with_suffix(".tmp.jsonl")
    kept = 0
    skipped = 0
    with tmp_manifest.open("w", encoding="utf-8", newline="\n") as fh:
        for idx, filename in enumerate(parquet_files):
            if kept >= max_clips:
                break
            parquet_path = hf_hub_download(
                repo_id=CV11_REPO_ID,
                filename=filename,
                repo_type="dataset",
                token=hf_token,
            )
            try:
                rows = pq.read_table(parquet_path).to_pylist()
            finally:
                _delete_hf_cached_file(parquet_path)

            print(
                f"[data:{tag}] Processing {idx + 1}/{len(parquet_files)}: {filename} (kept={kept}/{max_clips})",
                flush=True,
            )
            for row in rows:
                if kept >= max_clips:
                    break
                text = normalize_id_text(_extract_row_text(row))
                if not text or has_subtitle_credit(text):
                    skipped += 1
                    continue
                samples, sr = _extract_audio_array(_extract_row_audio(row))
                if samples is None or sr is None:
                    skipped += 1
                    continue
                flac_path = audio_dir / f"cv11_{kept:07d}.flac"
                dur = write_pcm16_flac(samples, sr, flac_path)
                if dur is None:
                    skipped += 1
                    continue
                fh.write(
                    json.dumps(
                        {
                            "audio_filepath": str(flac_path.resolve()),
                            "duration": dur,
                            "text": text,
                            "source": tag,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                kept += 1
                if kept % 5000 == 0:
                    print(f"[data:{tag}] {kept}/{max_clips} kept ({time.time() - t0:.1f}s)", flush=True)

    if kept == 0:
        tmp_manifest.unlink(missing_ok=True)
        print(f"[data:{tag}] WARNING 0 usable CV11 clips extracted; skipping.", flush=True)
        return 0
    tmp_manifest.replace(out_manifest)
    print(
        f"[data:{tag}] Saved {kept} FLAC clips (skipped={skipped}) -> {out_manifest} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return kept


def _match_libri_parquet(files: Sequence[str], split_prefix: str) -> list[str]:
    slash = f"{split_prefix}/"
    dash = f"{split_prefix}-"
    exact = f"{split_prefix}.parquet"
    return sorted(
        fn
        for fn in files
        if fn.endswith(".parquet")
        and (fn.startswith(slash) or fn.startswith(dash) or fn == exact)
    )


def collect_librispeech_en_flac(
    *,
    split_prefix: str,
    tag: str,
    out_manifest: Path,
    audio_dir: Path,
    max_clips: int,
    hf_token: str,
    enforce_duration: bool = True,
    force_rebuild: bool = False,
) -> int:
    """Download openslr/librispeech_asr parquet shards, saving FLAC and deleting blobs immediately."""
    if max_clips <= 0:
        return 0
    if not force_rebuild and manifest_is_live(out_manifest):
        existing = count_jsonl_rows(out_manifest)
        if existing >= max_clips:
            print(f"[data:{tag}] Reusing manifest ({existing} clips): {out_manifest}", flush=True)
            return existing

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    t0 = time.time()
    api = HfApi(token=hf_token)
    parquet_files: list[str] = []
    used_rev: str | None = None
    for rev in (None, "refs/convert/parquet"):
        try:
            all_files = api.list_repo_files(repo_id=LIBRI_REPO_ID, repo_type="dataset", revision=rev)
            matched = _match_libri_parquet(all_files, split_prefix)
            if matched:
                parquet_files = matched
                used_rev = rev
                break
        except Exception:
            continue
    if not parquet_files:
        raise RuntimeError(f"No parquet shards found for {LIBRI_REPO_ID} split '{split_prefix}'.")

    audio_dir.mkdir(parents=True, exist_ok=True)
    tmp_manifest = out_manifest.with_suffix(".tmp.jsonl")
    kept = 0
    skipped = 0
    with tmp_manifest.open("w", encoding="utf-8", newline="\n") as fh:
        for idx, filename in enumerate(parquet_files):
            if kept >= max_clips:
                break
            parquet_path = hf_hub_download(
                repo_id=LIBRI_REPO_ID,
                filename=filename,
                repo_type="dataset",
                revision=used_rev,
                token=hf_token,
            )
            try:
                rows = pq.read_table(parquet_path).to_pylist()
            finally:
                _delete_hf_cached_file(parquet_path)

            print(
                f"[data:{tag}] Processing {idx + 1}/{len(parquet_files)}: {filename} (kept={kept}/{max_clips})",
                flush=True,
            )
            for row in rows:
                if kept >= max_clips:
                    break
                text = normalize_en_text(_extract_row_text(row))
                if not text:
                    skipped += 1
                    continue
                samples, sr = _extract_audio_array(_extract_row_audio(row))
                if samples is None or sr is None:
                    skipped += 1
                    continue
                flac_path = audio_dir / f"{tag}_{kept:07d}.flac"
                dur = write_pcm16_flac(
                    samples,
                    sr,
                    flac_path,
                    enforce_duration=enforce_duration,
                )
                if dur is None:
                    skipped += 1
                    continue
                fh.write(
                    json.dumps(
                        {
                            "audio_filepath": str(flac_path.resolve()),
                            "duration": dur,
                            "text": text,
                            "source": tag,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                kept += 1
                if kept % 5000 == 0:
                    print(f"[data:{tag}] {kept}/{max_clips} kept ({time.time() - t0:.1f}s)", flush=True)

    if kept == 0:
        tmp_manifest.unlink(missing_ok=True)
        raise RuntimeError(f"0 usable clips extracted for {tag}.")
    tmp_manifest.replace(out_manifest)
    print(
        f"[data:{tag}] Saved {kept} FLAC clips (skipped={skipped}) -> {out_manifest} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return kept


def _extract_yodas_segments(meta_row: dict[str, Any] | None, total_dur: float) -> list[tuple[float, float]]:
    """Extract (start_sec, end_sec) segments from a yodas3 metadata row or fall back to whole clip."""
    if meta_row:
        raw_utt = meta_row.get("utterances") or meta_row.get("segments")
        if raw_utt is None and meta_row.get("transcript"):
            try:
                parsed = json.loads(meta_row["transcript"])
                if isinstance(parsed, list):
                    raw_utt = parsed
            except Exception:
                raw_utt = None
        if isinstance(raw_utt, (list, tuple)) and raw_utt:
            segs: list[tuple[float, float]] = []
            for item in raw_utt:
                if not isinstance(item, dict):
                    continue
                start = item.get("start")
                end = item.get("end")
                dur = item.get("duration")
                if start is None or (end is None and dur is None):
                    continue
                s_f = float(start)
                if end is not None:
                    e_f = float(end)
                else:
                    e_f = s_f + float(dur)
                # espnet/yodas3 transcript JSON stores start/duration in milliseconds.
                if e_f > total_dur + 1.0 or (dur is not None and end is None):
                    s_f /= 1000.0
                    e_f /= 1000.0
                if MIN_CLIP_SEC <= (e_f - s_f) <= MAX_CLIP_SEC and e_f <= total_dur + 0.5:
                    segs.append((max(0.0, s_f), min(total_dur, e_f)))
            if segs:
                return segs
    if MIN_CLIP_SEC <= total_dur <= MAX_CLIP_SEC:
        return [(0.0, total_dur)]
    return []


def _decode_yodas_member(
    stem: str,
    raw_bytes: bytes,
    ext_hint: str,
    meta_row: dict[str, Any] | None,
) -> tuple[str, list[tuple[Any, float]], bool]:
    """Decode, resample to 16 kHz, and slice segments on a CPU worker thread (no CUDA)."""
    samples, sr = _decode_audio_bytes(raw_bytes, ext_hint=ext_hint)
    if samples is None or sr is None:
        return stem, [], True
    arr16 = _resample_to_16k(samples, sr)
    total_dur = float(len(arr16)) / float(TARGET_SR)
    segs = _extract_yodas_segments(meta_row, total_dur)
    if not segs:
        return stem, [], False
    sliced: list[tuple[Any, float]] = []
    for s_f, e_f in segs:
        seg_arr = arr16[int(s_f * TARGET_SR) : int(e_f * TARGET_SR)].copy()
        seg_dur = float(len(seg_arr)) / float(TARGET_SR)
        if MIN_CLIP_SEC <= seg_dur <= MAX_CLIP_SEC:
            sliced.append((seg_arr, seg_dur))
    return stem, sliced, False


class _YodasCrossVideoBatcher:
    """Cross-video GPU batcher preserving per-video Malay filtering semantics."""

    def __init__(
        self,
        *,
        processor: Any,
        whisper: Any,
        dtype: Any,
        device: str = "cuda",
        batch_size: int = 32,
        malay_min_ratio: float = 0.15,
        max_new_tokens: int | None = None,
    ) -> None:
        self.processor = processor
        self.whisper = whisper
        self.dtype = dtype
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.malay_min_ratio = malay_min_ratio
        self.max_new_tokens = (
            (128 if MAX_CLIP_SEC > 16 else 96) if max_new_tokens is None else int(max_new_tokens)
        )
        gen_cfg = getattr(self.whisper, "generation_config", None)
        if gen_cfg is not None and getattr(gen_cfg, "max_length", None) is not None:
            gen_cfg.max_length = None

        self._pending: list[tuple[int, Any, float]] = []
        # job_id -> [video_id, expected_count, [(seg_arr, seg_dur, raw_hyp), ...]]
        self._videos: dict[int, list[Any]] = {}
        self._next_job_id = 0
        self.dropped_malay_videos = 0
        self.dropped_clips = 0

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def clear(self) -> None:
        self._pending.clear()
        self._videos.clear()

    def _finalize_video(self, video_id: str, results: list[tuple[Any, float, str]]) -> list[tuple[str, Any, float, str]]:
        if not results:
            return []
        raw_hyps = [hyp for _, _, hyp in results]
        malay_flag, malay_ratio = is_malay_video(raw_hyps, min_ratio=self.malay_min_ratio)
        if malay_flag:
            self.dropped_malay_videos += 1
            self.dropped_clips += len(results)
            print(
                f"[data:yodas3] Dropped Malay video {video_id} "
                f"(ratio={malay_ratio:.2f}, clips={len(results)})",
                flush=True,
            )
            return []

        accepted: list[tuple[str, Any, float, str]] = []
        for seg_arr, seg_dur, hyp in results:
            norm, _ = filter_transcript_strict(hyp, duration=seg_dur, drop_digits=True)
            if norm is None:
                self.dropped_clips += 1
                continue
            accepted.append((video_id, seg_arr, seg_dur, norm))
        return accepted

    def enqueue_video(
        self,
        video_id: str,
        segs: Sequence[tuple[Any, float]],
    ) -> list[tuple[str, Any, float, str]]:
        if not segs:
            return []
        job_id = self._next_job_id
        self._next_job_id += 1
        self._videos[job_id] = [video_id, len(segs), []]
        for seg_arr, seg_dur in segs:
            self._pending.append((job_id, seg_arr, seg_dur))
        return self.flush_batches(force=False)

    def flush_batches(self, *, force: bool = False) -> list[tuple[str, Any, float, str]]:
        import torch

        accepted: list[tuple[str, Any, float, str]] = []
        while self._pending and (force or len(self._pending) >= self.batch_size):
            chunk = self._pending[: self.batch_size]
            del self._pending[: self.batch_size]
            feats = self.processor(
                [seg_arr for _, seg_arr, _ in chunk],
                sampling_rate=TARGET_SR,
                return_tensors="pt",
            )
            in_feats = feats.input_features.to(device=self.device, dtype=self.dtype)
            with torch.inference_mode():
                pred_ids = self.whisper.generate(
                    in_feats,
                    language="id",
                    task="transcribe",
                    max_new_tokens=self.max_new_tokens,
                    num_beams=1,
                    do_sample=False,
                    use_cache=True,
                    return_dict_in_generate=False,
                )
            raw_hyps = self.processor.batch_decode(pred_ids, skip_special_tokens=True)
            for (job_id, seg_arr, seg_dur), hyp in zip(chunk, raw_hyps):
                state = self._videos.get(job_id)
                if state is None:
                    continue
                state[2].append((seg_arr, seg_dur, hyp))
                if len(state[2]) >= state[1]:
                    self._videos.pop(job_id, None)
                    accepted.extend(self._finalize_video(state[0], state[2]))
        return accepted

    def flush_remaining(self) -> list[tuple[str, Any, float, str]]:
        accepted = self.flush_batches(force=True)
        if self._videos:
            leftover = list(self._videos.values())
            self._videos.clear()
            for video_id, _, results in leftover:
                accepted.extend(self._finalize_video(video_id, results))
        return accepted


def collect_yodas3_whisper_flac(
    *,
    shards: Sequence[int],
    out_manifest: Path,
    audio_dir: Path,
    max_clips: int,
    hf_token: str,
    whisper_batch_size: int = 32,
    malay_min_ratio: float = 0.15,
    force_rebuild: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Stream espnet/yodas3 shards, pseudo-label via cross-video SDPA Whisper, write PCM16 WAV."""
    if not shards or max_clips <= 0:
        return 0, {"enabled": False}
    if not force_rebuild and manifest_is_live(out_manifest):
        existing = count_jsonl_rows(out_manifest)
        print(f"[data:yodas3] Reusing manifest ({existing} clips): {out_manifest}", flush=True)
        return existing, {"reused": existing}

    from concurrent.futures import ALL_COMPLETED, FIRST_COMPLETED, ThreadPoolExecutor, wait

    import pyarrow.parquet as pq
    import torch
    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    from transformers.utils import logging as hf_logging

    t0 = time.time()
    api = HfApi(token=hf_token)
    try:
        repo_files = set(api.list_repo_files(repo_id=YODAS_REPO_ID, repo_type="dataset"))
    except Exception as exc:
        print(f"[data:yodas3] WARNING cannot list {YODAS_REPO_ID}: {exc}; skipping YODAS.", flush=True)
        return 0, {"error": str(exc)}

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    max_new_tokens = 128 if MAX_CLIP_SEC > 16 else 96
    print(
        f"[data:yodas3] Loading {WHISPER_MODEL_ID} (SDPA, dtype={dtype}, bs={whisper_batch_size}, "
        f"max_new_tokens={max_new_tokens}) for shards={list(shards)}",
        flush=True,
    )
    processor = AutoProcessor.from_pretrained(WHISPER_MODEL_ID)
    whisper = AutoModelForSpeechSeq2Seq.from_pretrained(
        WHISPER_MODEL_ID,
        dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    ).to("cuda")
    whisper.eval()

    batcher = _YodasCrossVideoBatcher(
        processor=processor,
        whisper=whisper,
        dtype=dtype,
        device="cuda",
        batch_size=whisper_batch_size,
        malay_min_ratio=malay_min_ratio,
        max_new_tokens=max_new_tokens,
    )

    audio_dir.mkdir(parents=True, exist_ok=True)
    tmp_manifest = out_manifest.with_suffix(".tmp.jsonl")
    kept = 0
    decode_or_write_dropped = 0
    n_workers = min(6, max(2, os.cpu_count() or 2))
    max_inflight = n_workers * 2
    prev_tf_verbosity = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()

    try:
        with tmp_manifest.open("w", encoding="utf-8", newline="\n") as fh:
            def _write_accepted(items: list[tuple[str, Any, float, str]]) -> None:
                nonlocal kept, decode_or_write_dropped
                for vid, seg_arr, _, norm in items:
                    if kept >= max_clips:
                        break
                    wav_path = audio_dir / f"yodas_{kept:07d}.wav"
                    saved_dur = write_pcm16_wav(seg_arr, TARGET_SR, wav_path)
                    if saved_dur is None:
                        decode_or_write_dropped += 1
                        continue
                    fh.write(
                        json.dumps(
                            {
                                "audio_filepath": str(wav_path.resolve()),
                                "duration": saved_dur,
                                "text": norm,
                                "source": "yodas3_id",
                                "video_id": vid,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    kept += 1
                    if kept % 1000 == 0:
                        elapsed = max(time.time() - t0, 1e-6)
                        rate = kept / elapsed
                        print(
                            f"[data:yodas3] {kept}/{max_clips} kept ({rate:.1f} clips/s) | "
                            f"malay_vids_dropped={batcher.dropped_malay_videos} ({elapsed:.1f}s)",
                            flush=True,
                        )

            for shard in shards:
                if kept >= max_clips:
                    break
                tar_rel = f"data/id/audio/{shard:04d}.tar"
                meta_rel = f"data/id/metadata/{shard:04d}.parquet"
                if tar_rel not in repo_files:
                    print(f"[data:yodas3] WARNING shard {tar_rel} not in {YODAS_REPO_ID}; skipping.", flush=True)
                    continue

                tar_local = hf_hub_download(
                    repo_id=YODAS_REPO_ID,
                    filename=tar_rel,
                    repo_type="dataset",
                    token=hf_token,
                )
                meta_map: dict[str, dict[str, Any]] = {}
                meta_local: str | None = None
                if meta_rel in repo_files:
                    meta_local = hf_hub_download(
                        repo_id=YODAS_REPO_ID,
                        filename=meta_rel,
                        repo_type="dataset",
                        token=hf_token,
                    )
                    try:
                        for row in pq.read_table(meta_local).to_pylist():
                            rid = str(row.get("id") or "")
                            if rid:
                                meta_map[rid] = row
                    finally:
                        _delete_hf_cached_file(meta_local)

                print(
                    f"[data:yodas3] Processing {tar_rel} "
                    f"(kept={kept}/{max_clips}, decode_workers={n_workers}, bs={whisper_batch_size})...",
                    flush=True,
                )
                inflight: set[Any] = set()
                pool = ThreadPoolExecutor(max_workers=n_workers)
                try:
                    def _drain_completed(wait_all: bool = False) -> None:
                        nonlocal decode_or_write_dropped
                        while inflight and kept < max_clips:
                            done, _ = wait(
                                inflight,
                                return_when=ALL_COMPLETED if wait_all else FIRST_COMPLETED,
                            )
                            inflight.difference_update(done)
                            for fut in done:
                                stem, segs, failed = fut.result()
                                if failed:
                                    decode_or_write_dropped += 1
                                    continue
                                if not segs:
                                    continue
                                accepted = batcher.enqueue_video(stem, segs)
                                if accepted:
                                    _write_accepted(accepted)
                                    if kept >= max_clips:
                                        return
                            if not wait_all:
                                break

                    with tarfile.open(tar_local, "r:*") as tf:
                        for member in tf:
                            if kept >= max_clips:
                                break
                            if not member.isfile():
                                continue
                            stem = Path(member.name).stem
                            extracted = tf.extractfile(member)
                            if extracted is None:
                                continue
                            raw_bytes = extracted.read()
                            while len(inflight) >= max_inflight and kept < max_clips:
                                _drain_completed(wait_all=False)
                            if kept >= max_clips:
                                break
                            inflight.add(
                                pool.submit(
                                    _decode_yodas_member,
                                    stem,
                                    raw_bytes,
                                    Path(member.name).suffix,
                                    meta_map.get(stem),
                                )
                            )

                    if kept < max_clips and inflight:
                        _drain_completed(wait_all=True)
                    if kept < max_clips:
                        _write_accepted(batcher.flush_remaining())
                    else:
                        batcher.clear()
                finally:
                    pool.shutdown(wait=True, cancel_futures=True)
                    batcher.clear()
                    _delete_hf_cached_file(tar_local)
                    gc.collect()
    finally:
        hf_logging.set_verbosity(prev_tf_verbosity)
        dropped_malay_videos = batcher.dropped_malay_videos
        dropped_clips = decode_or_write_dropped + batcher.dropped_clips
        del batcher, processor, whisper
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if kept == 0:
        tmp_manifest.unlink(missing_ok=True)
        print("[data:yodas3] WARNING 0 usable YODAS clips kept; continuing without YODAS.", flush=True)
        return 0, {"kept": 0, "malay_videos_dropped": dropped_malay_videos, "clips_dropped": dropped_clips}
    tmp_manifest.replace(out_manifest)
    stats = {
        "kept": kept,
        "malay_videos_dropped": dropped_malay_videos,
        "clips_dropped": dropped_clips,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"[data:yodas3] Saved {kept} WAV clips -> {out_manifest} ({stats})", flush=True)
    return kept, stats


def build_bucketed_manifest(
    rows: Sequence[dict[str, Any]],
    out_manifest: Path,
    *,
    bucket_size: int = 256,
    seed: int = 42,
) -> int:
    valid = [
        r
        for r in rows
        if r.get("audio_filepath")
        and r.get("text")
        and MIN_CLIP_SEC <= float(r.get("duration", 0.0)) <= MAX_CLIP_SEC
    ]
    valid.sort(key=lambda r: float(r["duration"]))
    buckets = [valid[i : i + bucket_size] for i in range(0, len(valid), bucket_size)]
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


def _yodas_cache_tar_name(shards: Sequence[int], max_yodas: int) -> str:
    shard_tag = "".join(str(s) for s in shards)
    count_tag = f"{max_yodas // 1000}k" if max_yodas >= 1000 and max_yodas % 1000 == 0 else str(max_yodas)
    return f"yodas3_s{shard_tag}_{count_tag}.tar"


def _maybe_upload_yodas_cache(
    *,
    yodas_manifest: Path,
    yodas_audio_dir: Path,
    shards: Sequence[int],
    max_yodas: int,
    hf_ckpt_repo: str,
    hf_token: str,
    work_dir: Path,
) -> None:
    """Best-effort tar + upload of reusable YODAS3 WAVs and manifest to private HF datasets/."""
    tar_name = _yodas_cache_tar_name(shards, max_yodas)
    tar_path = work_dir / tar_name
    try:
        wav_files = sorted(p for p in yodas_audio_dir.iterdir() if p.is_file() and p.suffix.lower() == ".wav")
        if not yodas_manifest.is_file() or not wav_files:
            print("[data:yodas3:cache] Skipping HF cache upload (no manifest or WAVs found).", flush=True)
            return
        t0 = time.time()
        print(
            f"[data:yodas3:cache] Packing {len(wav_files)} WAVs + {yodas_manifest.name} -> {tar_name}...",
            flush=True,
        )
        with tarfile.open(tar_path, "w") as tf:
            tf.add(str(yodas_manifest), arcname="yodas3_id.jsonl")
            for wp in wav_files:
                tf.add(str(wp), arcname=f"yodas3_id/{wp.name}")
        size_gb = tar_path.stat().st_size / (1024**3)
        print(f"[data:yodas3:cache] Packed {tar_name} ({size_gb:.2f} GB) in {time.time() - t0:.1f}s.", flush=True)
        upload_file_with_retry(
            local_path=tar_path,
            repo_id=hf_ckpt_repo,
            path_in_repo=f"datasets/{tar_name}",
            token=hf_token,
        )
        upload_file_with_retry(
            local_path=yodas_manifest,
            repo_id=hf_ckpt_repo,
            path_in_repo="datasets/yodas3_id.jsonl",
            token=hf_token,
        )
    except Exception as exc:
        print(
            f"[data:yodas3:cache] WARNING optional HF cache upload failed (non-fatal): {exc}",
            flush=True,
        )
    finally:
        if tar_path.exists():
            tar_path.unlink(missing_ok=True)
            print(f"[data:yodas3:cache] Removed temp archive {tar_path.name}.", flush=True)


def prepare_datasets(args: argparse.Namespace, hf_token: str) -> dict[str, Any]:
    manifests_dir = args.work_dir / "manifests"
    audio_root = args.work_dir / "audio"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    audio_root.mkdir(parents=True, exist_ok=True)

    gs2_manifest = manifests_dir / "gs2_id.jsonl"
    fleurs_train_manifest = manifests_dir / "fleurs_id_train.jsonl"
    fleurs_val_manifest = manifests_dir / "fleurs_id_val.jsonl"
    cv11_manifest = manifests_dir / "cv11_id.jsonl"
    en_train_manifest = manifests_dir / "libri_en_train.jsonl"
    en_val_manifest = manifests_dir / "libri_en_val.jsonl"
    yodas_manifest = manifests_dir / "yodas3_id.jsonl"

    _, gs2_drops = collect_gigaspeech2_flac(
        out_manifest=gs2_manifest,
        audio_dir=audio_root / "gs2_id",
        max_clips=args.max_gs2,
        hf_token=hf_token,
        force_rebuild=args.force_rebuild,
    )
    collect_fleurs_id_flac(
        split="train",
        out_manifest=fleurs_train_manifest,
        audio_dir=audio_root / "fleurs_id_train",
        max_clips=args.smoke_fleurs if args.smoke_test else None,
        hf_token=hf_token,
        force_rebuild=args.force_rebuild,
    )
    collect_fleurs_id_flac(
        split="validation",
        out_manifest=fleurs_val_manifest,
        audio_dir=audio_root / "fleurs_id_val",
        max_clips=args.smoke_val if args.smoke_test else None,
        hf_token=hf_token,
        enforce_duration=False,
        force_rebuild=args.force_rebuild,
    )
    collect_cv11_id_flac(
        out_manifest=cv11_manifest,
        audio_dir=audio_root / "cv11_id",
        max_clips=args.max_cv11,
        hf_token=hf_token,
        force_rebuild=args.force_rebuild,
    )
    collect_librispeech_en_flac(
        split_prefix="clean/train.100",
        tag="libri_en_train",
        out_manifest=en_train_manifest,
        audio_dir=audio_root / "libri_en_train",
        max_clips=args.max_en,
        hf_token=hf_token,
        force_rebuild=args.force_rebuild,
    )
    collect_librispeech_en_flac(
        split_prefix="clean/validation",
        tag="libri_en_val",
        out_manifest=en_val_manifest,
        audio_dir=audio_root / "libri_en_val",
        max_clips=args.smoke_val if args.smoke_test else args.val_en_clips,
        hf_token=hf_token,
        enforce_duration=False,
        force_rebuild=args.force_rebuild,
    )

    yodas_stats: dict[str, Any] = {"enabled": False}
    if args.yodas_shards:
        yodas_kept, yodas_stats = collect_yodas3_whisper_flac(
            shards=args.yodas_shards,
            out_manifest=yodas_manifest,
            audio_dir=audio_root / "yodas3_id",
            max_clips=args.max_yodas,
            hf_token=hf_token,
            whisper_batch_size=args.whisper_batch_size,
            malay_min_ratio=args.malay_min_ratio,
            force_rebuild=args.force_rebuild,
        )
        if args.save_yodas_hf and not args.smoke_test and yodas_kept > 0 and yodas_manifest.is_file():
            _maybe_upload_yodas_cache(
                yodas_manifest=yodas_manifest,
                yodas_audio_dir=audio_root / "yodas3_id",
                shards=args.yodas_shards,
                max_yodas=args.max_yodas,
                hf_ckpt_repo=args.hf_ckpt_repo,
                hf_token=hf_token,
                work_dir=args.work_dir,
            )

    gs2_rows = read_jsonl_rows(gs2_manifest) if gs2_manifest.is_file() else []
    fleurs_train_rows = read_jsonl_rows(fleurs_train_manifest)
    cv11_rows = read_jsonl_rows(cv11_manifest) if cv11_manifest.is_file() else []
    en_train_rows = read_jsonl_rows(en_train_manifest) if en_train_manifest.is_file() else []
    yodas_rows = read_jsonl_rows(yodas_manifest) if (args.yodas_shards and yodas_manifest.is_file()) else []
    val_id_rows = read_jsonl_rows(fleurs_val_manifest)
    val_en_rows = read_jsonl_rows(en_val_manifest)

    eval_texts = {
        str(r.get("text") or "").strip()
        for r in (val_id_rows + val_en_rows)
        if str(r.get("text") or "").strip()
    }
    eval_texts.update(
        str(r.get("text_no_digit") or "").strip()
        for r in val_id_rows
        if str(r.get("text_no_digit") or "").strip()
    )

    combined_raw: list[dict[str, Any]] = []
    combined_raw.extend(gs2_rows)
    combined_raw.extend(cv11_rows)
    for _ in range(max(0, args.fleurs_upsample)):
        combined_raw.extend(fleurs_train_rows)
    combined_raw.extend(en_train_rows)
    combined_raw.extend(yodas_rows)

    combined_clean, dropped_collisions = dedup_train_against_eval(combined_raw, eval_texts)
    final_overlap = sum(1 for r in combined_clean if str(r.get("text") or "").strip() in eval_texts)
    assert final_overlap == 0, f"Leakage check failed: text_overlap={final_overlap}"
    print(
        f"[leakage] text_overlap=0 | collisions_dropped={dropped_collisions}",
        flush=True,
    )

    train_manifest = manifests_dir / "train_v5_bucketed.json"
    train_total = build_bucketed_manifest(
        combined_clean,
        train_manifest,
        bucket_size=args.bucket_size,
        seed=args.seed,
    )
    if train_total == 0:
        raise RuntimeError("No training rows survived filtering and deduplication.")

    val_combined_manifest = manifests_dir / "val_v5_combined.json"
    write_jsonl_atomic(val_id_rows + val_en_rows, val_combined_manifest)

    counts = {
        "gs2_id": len(gs2_rows),
        "gs2_dropped": gs2_drops,
        "cv11_id": len(cv11_rows),
        "fleurs_id_train_base": len(fleurs_train_rows),
        "fleurs_id_train_upsampled": len(fleurs_train_rows) * max(0, args.fleurs_upsample),
        "libri_en_train": len(en_train_rows),
        "yodas3_id": len(yodas_rows),
        "yodas3_stats": yodas_stats,
        "leakage_collisions_dropped": dropped_collisions,
        "leakage_text_overlap": final_overlap,
        "train_total": train_total,
        "val_id": len(val_id_rows),
        "val_en": len(val_en_rows),
    }
    print(f"[manifest] Summary: {json.dumps(counts)}", flush=True)
    return {
        "train_manifest": train_manifest,
        "val_id_manifest": fleurs_val_manifest,
        "val_en_manifest": en_val_manifest,
        "val_combined_manifest": val_combined_manifest,
        "counts": counts,
    }


# ---------------------------------------------------------------------------
# NeMo Init, Strict Invariants, Pure-CTC Overrides, & Callbacks
# ---------------------------------------------------------------------------


def _stub_missing_nemo_modules() -> None:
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
            raise AssertionError(f"tstt preprocessor mismatch for '{key}': expected {expected!r}, got {actual!r}")

    for key, expected in REQUIRED_ENCODER_CFG.items():
        actual = enc.get(key, optional_defaults.get(key))
        if actual is None and key in optional_defaults:
            actual = optional_defaults[key]
        if actual != expected:
            raise AssertionError(f"tstt encoder mismatch for '{key}': expected {expected!r}, got {actual!r}")

    aux_ctc = cfg.get("aux_ctc")
    if not isinstance(aux_ctc, dict) or not list((aux_ctc.get("decoder") or {}).get("vocabulary") or []):
        raise AssertionError("tstt CTC export requires non-empty aux_ctc.decoder.vocabulary")


def _apply_freeze_bn(pl_module: Any) -> int:
    import torch

    frozen = 0
    for sub in pl_module.modules():
        if isinstance(sub, torch.nn.modules.batchnorm._BatchNorm):
            sub.eval()
            for param in sub.parameters(recurse=False):
                param.requires_grad_(False)
            frozen += 1
    return frozen


def check_tokenizer_unk_rate(
    model: Any,
    train_manifest: Path,
    *,
    sample_size: int = 2000,
    max_unk_rate: float = MAX_UNK_RATE,
) -> dict[str, Any]:
    """Check tokenizer <unk> rate on up to sample_size train rows and abort if above threshold."""
    rows = read_jsonl_rows(train_manifest)[:sample_size]
    tok = model.tokenizer
    unk_id = None
    if hasattr(tok, "unk_id"):
        unk_id = tok.unk_id
    elif hasattr(tok, "tokenizer") and hasattr(tok.tokenizer, "unk_id"):
        unk_id = tok.tokenizer.unk_id() if callable(tok.tokenizer.unk_id) else tok.tokenizer.unk_id

    total_tokens = 0
    unk_tokens = 0
    samples_with_unk: list[str] = []
    for row in rows:
        text = str(row.get("text") or "")
        ids = tok.text_to_ids(text)
        total_tokens += len(ids)
        if unk_id is not None and unk_id >= 0:
            row_unks = sum(1 for i in ids if i == unk_id)
            unk_tokens += row_unks
            if row_unks > 0 and len(samples_with_unk) < 5:
                samples_with_unk.append(text[:80])

    unk_rate = (unk_tokens / total_tokens) if total_tokens else 0.0
    stats = {
        "rows_checked": len(rows),
        "total_tokens": total_tokens,
        "unk_tokens": unk_tokens,
        "unk_id": unk_id,
        "unk_rate": round(unk_rate, 6),
        "samples_with_unk": samples_with_unk,
    }
    print(f"[tokenizer:unk] {json.dumps(stats)}", flush=True)
    if unk_rate > max_unk_rate:
        raise RuntimeError(
            f"[tokenizer:unk] ABORT unk_rate={unk_rate:.5f} exceeds max_unk_rate={max_unk_rate:.5f} "
            f"(samples={samples_with_unk})"
        )
    return stats


def attach_pure_ctc_overrides(
    model: Any,
    epoch_offset: int = 0,
    on_epoch_recorded: Callable[[Any, dict[str, Any]], None] | None = None,
) -> None:
    import torch

    model._val_outputs = []
    model._epoch_history = []
    model._epoch_t0 = time.time()
    model._epoch_steps = 0
    model._epoch_clips = 0
    model._epoch_offset = epoch_offset
    model._on_epoch_recorded = on_epoch_recorded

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
            total_den = torch.stack([o["val_wer_denom"].float().to(self.device) for o in outputs]).sum()
            val_wer = total_num / torch.clamp(total_den, min=1.0)

        self.log("val_wer", val_wer, prog_bar=True, sync_dist=False)
        self.log("val_loss", val_loss, prog_bar=True, sync_dist=False)

        now = time.time()
        epoch_t0 = float(getattr(self, "_epoch_t0", now))
        epoch_steps = int(getattr(self, "_epoch_steps", 0))
        epoch_clips = int(getattr(self, "_epoch_clips", 0))
        epoch_sec = max(0.0, now - epoch_t0)
        it_per_s = (epoch_steps / epoch_sec) if epoch_sec > 0 and epoch_steps > 0 else 0.0
        clips_per_s = (epoch_clips / epoch_sec) if epoch_sec > 0 and epoch_clips > 0 else 0.0
        peak_vram = (
            float(torch.cuda.max_memory_allocated() / (1024 * 1024))
            if torch.cuda.is_available()
            else 0.0
        )
        reserved_vram = (
            float(torch.cuda.max_memory_reserved() / (1024 * 1024))
            if torch.cuda.is_available()
            else 0.0
        )

        is_sanity = bool(self.trainer is not None and getattr(self.trainer, "sanity_checking", False))
        global_epoch = int(getattr(self, "current_epoch", 0)) + int(getattr(self, "_epoch_offset", 0))
        wer_f = float(val_wer.detach().item())
        loss_f = float(val_loss.detach().item())

        if is_sanity:
            print(
                f"[sanity] val_wer={wer_f:.4f} val_loss={loss_f:.4f} | "
                f"peak_vram={peak_vram:.0f} MiB | reserved_vram={reserved_vram:.0f} MiB",
                flush=True,
            )
        else:
            print(
                f"[epoch {global_epoch:02d}] val_wer={wer_f:.4f} val_loss={loss_f:.4f} | "
                f"epoch_sec={epoch_sec:.1f} | it/s={it_per_s:.2f} | clips/s={clips_per_s:.1f} | "
                f"peak_vram={peak_vram:.0f} MiB | reserved_vram={reserved_vram:.0f} MiB",
                flush=True,
            )
            rec = {
                "epoch": global_epoch,
                "val_wer": round(wer_f, 4),
                "val_loss": round(loss_f, 4),
                "epoch_sec": round(epoch_sec, 1),
                "steps": epoch_steps,
                "clips": epoch_clips,
                "it_per_s": round(it_per_s, 2),
                "clips_per_s": round(clips_per_s, 1),
                "peak_vram_mib": round(peak_vram, 1),
                "gpu_mem_reserved_mib": round(reserved_vram, 1),
            }
            self._epoch_history.append(rec)
            # Invoke backup directly here because Lightning 2.x fires callback
            # on_validation_epoch_end BEFORE pl_module.on_validation_epoch_end.
            hook = getattr(self, "_on_epoch_recorded", None)
            if callable(hook):
                hook(self, dict(rec))

        if hasattr(self, "ctc_wer"):
            self.ctc_wer.reset()
        self._val_outputs = []

    model.training_step = types.MethodType(_pure_ctc_training_step, model)
    model.validation_step = types.MethodType(_pure_ctc_validation_step, model)
    model.on_validation_epoch_end = types.MethodType(_pure_ctc_on_validation_epoch_end, model)


def resolve_init_nemo(
    args: argparse.Namespace,
    preflight: PreflightResult,
    hf_token: str,
) -> Path:
    from huggingface_hub import hf_hub_download

    if preflight.resume_nemo_name:
        print(f"[init] Downloading resume checkpoint {args.hf_ckpt_repo}/{preflight.resume_nemo_name}...", flush=True)
        return Path(
            hf_hub_download(
                repo_id=args.hf_ckpt_repo,
                filename=preflight.resume_nemo_name,
                repo_type="model",
                token=hf_token,
            )
        )
    if args.init_nemo is not None:
        print(f"[init] Using local init NeMo archive: {args.init_nemo}", flush=True)
        return args.init_nemo

    print(f"[init] Downloading {args.hf_ckpt_repo}/{args.init_hf_file}...", flush=True)
    return Path(
        hf_hub_download(
            repo_id=args.hf_ckpt_repo,
            filename=args.init_hf_file,
            repo_type="model",
            token=hf_token,
        )
    )


def _setup_optimization_with_fused(model: Any, open_dict_fn: Any) -> bool:
    """Use standard AdamW so Lightning AMP gradient_clip_val=1.0 stays enabled."""
    with open_dict_fn(model.cfg):
        if "fused" in model.cfg.optim:
            del model.cfg.optim["fused"]
    model.setup_optimization(model.cfg.optim)
    print("[optim] Using standard AdamW (compatible with AMP gradient clipping).", flush=True)
    return False


def train_v5_pure_ctc(
    *,
    init_nemo: Path,
    train_manifest: Path,
    val_manifest: Path,
    args: argparse.Namespace,
    preflight: PreflightResult,
    hf_token: str,
    progress: ProgressState,
    progress_path: Path,
    t_start: float,
) -> tuple[Path, dict[str, Any]]:
    import lightning.pytorch as pl
    import torch
    from hydra.utils import instantiate
    from lightning.pytorch.callbacks import Callback
    from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel
    from omegaconf import OmegaConf, open_dict

    class FreezeBatchNormCallback(Callback):
        def __init__(self) -> None:
            self._bn_modules: list[Any] | None = None

        def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
            del trainer
            _apply_freeze_bn(pl_module)
            self._bn_modules = [
                sub
                for sub in pl_module.modules()
                if isinstance(sub, torch.nn.modules.batchnorm._BatchNorm)
            ]

        def on_train_batch_start(
            self,
            trainer: pl.Trainer,
            pl_module: pl.LightningModule,
            batch: Any,
            batch_idx: int,
        ) -> None:
            del trainer, batch, batch_idx
            if self._bn_modules is None:
                _apply_freeze_bn(pl_module)
                return
            for sub in self._bn_modules:
                if sub.training:
                    sub.eval()

    class EpochTimingCallback(Callback):
        def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
            del trainer
            pl_module._epoch_t0 = time.time()
            pl_module._epoch_steps = 0
            pl_module._epoch_clips = 0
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
            del trainer, outputs, batch_idx
            pl_module._epoch_steps = int(getattr(pl_module, "_epoch_steps", 0)) + 1
            if isinstance(batch, (tuple, list)) and batch and hasattr(batch[0], "shape") and len(batch[0].shape) > 0:
                pl_module._epoch_clips = int(getattr(pl_module, "_epoch_clips", 0)) + int(batch[0].shape[0])

    class NaNLossAbortCallback(Callback):
        def __init__(self, initial_steps: int = 10, every_n: int = 200) -> None:
            self._initial_steps = initial_steps
            self._every_n = every_n
            self._batch_counter = 0

        def on_train_batch_end(
            self,
            trainer: pl.Trainer,
            pl_module: pl.LightningModule,
            outputs: Any,
            batch: Any,
            batch_idx: int,
        ) -> None:
            del trainer, pl_module, batch, batch_idx
            step = self._batch_counter
            self._batch_counter += 1
            if not should_check_step(step, self._initial_steps, self._every_n):
                return
            loss_obj = outputs.get("loss") if isinstance(outputs, dict) else outputs
            if loss_obj is not None:
                loss_val = float(loss_obj.detach().item())
                check_finite_value(loss_val, step, label="loss")

        def on_before_optimizer_step(
            self,
            trainer: pl.Trainer,
            pl_module: pl.LightningModule,
            optimizer: Any,
        ) -> None:
            del optimizer
            step = int(getattr(trainer, "global_step", 0))
            if not should_check_step(step, self._initial_steps, self._every_n):
                return
            sq_sum = 0.0
            for p in pl_module.parameters():
                if p.grad is None:
                    continue
                g_norm = float(p.grad.detach().float().norm(2).item())
                check_finite_value(g_norm, step, label="grad_norm")
                sq_sum += g_norm * g_norm
            check_finite_value(math.sqrt(sq_sum), step, label="total_grad_norm")

    class EpochBackupRecorder:
        def __init__(self, ckpt_dir: Path) -> None:
            self._ckpt_dir = ckpt_dir
            self._ckpt_dir.mkdir(parents=True, exist_ok=True)
            self._last_saved: Path | None = None

        def record(self, pl_module: Any, rec: dict[str, Any]) -> None:
            ep = int(rec["epoch"])
            val_wer = float(rec["val_wer"])
            nemo_name = f"v5_ep{ep:02d}.nemo"
            nemo_path = self._ckpt_dir / nemo_name

            pl_module.save_to(str(nemo_path))
            rec["nemo_name"] = nemo_name
            progress.last_epoch = ep
            progress.epochs.append(rec)
            if progress.best_val_wer is None or val_wer <= progress.best_val_wer:
                prev_best_name = progress.best_nemo_name
                progress.best_val_wer = val_wer
                progress.best_epoch = ep
                progress.best_nemo_name = nemo_name
                if prev_best_name and prev_best_name != nemo_name:
                    old_best = self._ckpt_dir / prev_best_name
                    if old_best.is_file() and old_best != self._last_saved:
                        old_best.unlink(missing_ok=True)
            elif self._last_saved and self._last_saved.name != progress.best_nemo_name:
                self._last_saved.unlink(missing_ok=True)
            self._last_saved = nemo_path

            progress.touch(t_start)
            write_json_atomic(progress.to_dict(), progress_path)

            upload_file_with_retry(
                local_path=nemo_path,
                repo_id=args.hf_ckpt_repo,
                path_in_repo=_join_hf_path(args.hf_prefix, nemo_name),
                token=hf_token,
            )
            upload_file_with_retry(
                local_path=progress_path,
                repo_id=args.hf_ckpt_repo,
                path_in_repo=_join_hf_path(args.hf_prefix, "progress.json"),
                token=hf_token,
            )

    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    _stub_missing_nemo_modules()
    model = EncDecHybridRNNTCTCBPEModel.restore_from(str(init_nemo), map_location="cpu")
    assert_tstt_ctc_compatible(model.cfg)

    unk_stats = check_tokenizer_unk_rate(model, train_manifest, sample_size=2000, max_unk_rate=MAX_UNK_RATE)

    start_epoch = max(0, progress.last_epoch + 1)
    remaining_epochs = max(0, args.epochs - start_epoch)
    if remaining_epochs == 0:
        raise RuntimeError(
            f"Resume progress already reached last_epoch={progress.last_epoch} >= target epochs={args.epochs}."
        )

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
        model.cfg.train_ds.batch_size = preflight.batch_size
        model.cfg.train_ds.num_workers = args.num_workers
        model.cfg.train_ds.shuffle = False
        model.cfg.train_ds.pin_memory = True
        model.cfg.train_ds.min_duration = MIN_CLIP_SEC
        model.cfg.train_ds.max_duration = MAX_CLIP_SEC

        model.cfg.validation_ds.manifest_filepath = str(val_manifest)
        model.cfg.validation_ds.is_tarred = False
        model.cfg.validation_ds.tarred_audio_filepaths = None
        if "use_lhotse" in model.cfg.validation_ds:
            model.cfg.validation_ds.use_lhotse = False
        model.cfg.validation_ds.batch_size = preflight.batch_size
        model.cfg.validation_ds.num_workers = args.num_workers
        model.cfg.validation_ds.shuffle = False
        model.cfg.validation_ds.pin_memory = True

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

    model.spec_augmentation = instantiate(model.cfg.spec_augment)
    if hasattr(model, "ctc_loss_weight"):
        model.ctc_loss_weight = 1.0

    ckpt_dir = args.out_dir / "checkpoints"
    backup_recorder = EpochBackupRecorder(ckpt_dir)
    attach_pure_ctc_overrides(
        model,
        epoch_offset=start_epoch,
        on_epoch_recorded=backup_recorder.record,
    )
    model.setup_training_data(model.cfg.train_ds)
    model.setup_validation_data(model.cfg.validation_ds)
    n_bn_frozen = _apply_freeze_bn(model)
    used_fused = _setup_optimization_with_fused(model, open_dict)
    print(
        f"[train] Frozen {n_bn_frozen} BatchNorm modules before setup_optimization | "
        f"pure-CTC | fused_adamw={used_fused} | lr={args.lr}->{args.min_lr} | warmup={args.warmup_steps} | "
        f"start_epoch={start_epoch} remaining={remaining_epochs}",
        flush=True,
    )

    callbacks = [
        EpochTimingCallback(),
        FreezeBatchNormCallback(),
        NaNLossAbortCallback(initial_steps=10, every_n=200),
    ]
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,
        precision=preflight.precision,
        max_epochs=remaining_epochs,
        accumulate_grad_batches=preflight.grad_accum,
        val_check_interval=1.0,
        gradient_clip_val=1.0,
        log_every_n_steps=25,
        enable_checkpointing=False,
        default_root_dir=str(args.out_dir / "pl_logs"),
        callbacks=callbacks,
    )
    model.set_trainer(trainer)
    trainer.fit(model)

    best_nemo_name = progress.best_nemo_name
    best_nemo_path = (ckpt_dir / best_nemo_name) if best_nemo_name else None
    if best_nemo_path is None or not best_nemo_path.is_file():
        best_nemo_path = args.out_dir / f"{MODEL_NAME}.nemo"
        model.cpu().save_to(str(best_nemo_path))

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return best_nemo_path, unk_stats


# ---------------------------------------------------------------------------
# spelabs-ai/tstt Export & 4-Thread Eval
# ---------------------------------------------------------------------------


def _ensure_tstt_repo(tstt_src: Path) -> str | None:
    if not (tstt_src / "tools" / "convert.py").is_file():
        if tstt_src.exists():
            shutil.rmtree(tstt_src)
        tstt_src.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", TSTT_REPO_URL, str(tstt_src)], check=True)
    res = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(tstt_src),
        capture_output=True,
        text=True,
        check=False,
    )
    commit = res.stdout.strip() if res.returncode == 0 else None
    print(f"[tstt] Using {tstt_src} (commit={commit})", flush=True)
    return commit


def _locate_tstt_binary(tstt_bin: Path, tstt_src: Path) -> Path | None:
    for cand in (tstt_bin, tstt_src / "tstt", tstt_src / "build" / "tstt"):
        if cand.is_file():
            return cand
    if (tstt_src / "Makefile").is_file():
        try:
            subprocess.run(["make", "-j"], cwd=str(tstt_src), check=True)
            for cand in (tstt_src / "tstt", tstt_src / "build" / "tstt"):
                if cand.is_file():
                    return cand
        except Exception as exc:
            print(f"[tstt] WARNING failed building tstt binary: {exc}", flush=True)
    return None


def _convert_ctc_flags(convert_py: Path) -> list[str]:
    flags = ["--fold-ln"]
    res = subprocess.run(
        [sys.executable, str(convert_py), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    if "--ctc-only" in (res.stdout + res.stderr):
        flags.insert(0, "--ctc-only")
    return flags


def convert_to_tstt_ctc(
    nemo_path: Path,
    out_dir: Path,
    tstt_src: Path,
    tstt_bin_pref: Path,
) -> tuple[str | None, Path | None, Path, Path | None, Path | None]:
    commit = _ensure_tstt_repo(tstt_src)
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
    ctc_flags = _convert_ctc_flags(convert_py)
    q8_path = out_dir / f"{MODEL_NAME}.q8.tstt"
    q8rs_path: Path | None = out_dir / f"{MODEL_NAME}.q8rs.tstt"
    q4_path: Path | None = out_dir / f"{MODEL_NAME}.q4.tstt"

    subprocess.run(
        [sys.executable, str(convert_py), str(extracted_dir), str(q8_path), "--quant", "q8", *ctc_flags],
        check=True,
    )
    add_rowsums_py = tstt_src / "tools" / "add_rowsums.py"
    if add_rowsums_py.is_file():
        try:
            subprocess.run([sys.executable, str(add_rowsums_py), str(q8_path), str(q8rs_path)], check=True)
        except Exception as exc:
            print(f"[tstt] WARNING add_rowsums.py failed: {exc}", flush=True)
            q8rs_path.unlink(missing_ok=True)
            q8rs_path = None
    else:
        q8rs_path = None

    try:
        subprocess.run(
            [sys.executable, str(convert_py), str(extracted_dir), str(q4_path), "--quant", "q4", *ctc_flags],
            check=True,
        )
    except Exception as exc:
        print(f"[tstt] WARNING q4 conversion failed: {exc}", flush=True)
        q4_path.unlink(missing_ok=True)
        q4_path = None

    shutil.rmtree(extracted_dir, ignore_errors=True)
    tstt_bin = _locate_tstt_binary(tstt_bin_pref, tstt_src)
    return commit, tstt_bin, q8_path, q8rs_path, q4_path


def _benchmark_rows(
    tstt_bin: Path,
    model_path: Path,
    rows: Sequence[dict[str, Any]],
    *,
    normalizer: Callable[[str], str],
    threads: int = 4,
    chunk_size: int = 128,
) -> dict[str, Any]:
    if not rows:
        return {"clips": 0, "error": "empty eval rows"}
    refs: list[str] = []
    hyps: list[str] = []
    total_audio_s = 0.0
    total_compute_s = 0.0

    with tempfile.TemporaryDirectory(prefix="tstt_eval_wav_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for start in range(0, len(rows), chunk_size):
            chunk = rows[start : start + chunk_size]
            paths: list[str] = []
            for idx, r in enumerate(chunk):
                orig_p = Path(str(r["audio_filepath"]))
                if orig_p.suffix.lower() == ".wav":
                    paths.append(str(orig_p))
                else:
                    import soundfile as sf

                    wav_p = tmp_root / f"eval_{start + idx:06d}.wav"
                    data, sr = sf.read(str(orig_p), dtype="float32")
                    sf.write(str(wav_p), data, sr, subtype="PCM_16", format="WAV")
                    paths.append(str(wav_p))
            t0 = time.perf_counter()
            proc = subprocess.run(
                [str(tstt_bin), "-m", str(model_path), "-t", str(threads), *paths],
                capture_output=True,
                text=True,
                check=True,
            )
            wall_s = time.perf_counter() - t0
            out_lines = proc.stdout.splitlines()
            if len(out_lines) < len(chunk):
                out_lines.extend([""] * (len(chunk) - len(out_lines)))

            m = _RTF_RE.search(proc.stderr)
            if m:
                total_audio_s += float(m.group(1))
                total_compute_s += float(m.group(2))
            else:
                total_audio_s += sum(float(r.get("duration", 0.0)) for r in chunk)
                total_compute_s += wall_s

            for row, hyp_raw in zip(chunk, out_lines):
                refs.append(normalizer(str(row.get("text") or "")))
                hyps.append(normalizer(hyp_raw))

    metrics = compute_wer_cer(refs, hyps)
    rtf = (total_compute_s / total_audio_s) if total_audio_s > 0 else 0.0
    return {
        "clips": len(rows),
        "audio_sec": round(total_audio_s, 3),
        "compute_sec": round(total_compute_s, 4),
        "rtf": round(rtf, 5),
        "realtime_x": round(1.0 / rtf, 1) if rtf > 0 else 0.0,
        "wer": round(metrics["wer"], 4),
        "cer": round(metrics["cer"], 4),
        "samples": [{"ref": r, "hyp": h} for r, h in zip(refs[:5], hyps[:5])],
    }


def evaluate_model_suites(
    *,
    tstt_bin: Path | None,
    model_path: Path | None,
    label: str,
    val_id_rows: Sequence[dict[str, Any]],
    val_en_rows: Sequence[dict[str, Any]],
    threads: int,
) -> dict[str, Any]:
    if tstt_bin is None or not tstt_bin.is_file():
        return {"error": "tstt binary unavailable"}
    if model_path is None or not model_path.is_file():
        return {"error": f"{label} model unavailable"}

    val_id_nodigit_rows = [r for r in val_id_rows if not r.get("has_digit", False)]
    print(f"[eval:{label}] Benchmarking {model_path.name} (-t {threads})...", flush=True)
    return {
        "model_file": model_path.name,
        "val_id_numwords": _benchmark_rows(
            tstt_bin, model_path, val_id_rows, normalizer=normalize_id_text, threads=threads
        ),
        "val_id_no_digit": _benchmark_rows(
            tstt_bin, model_path, val_id_nodigit_rows, normalizer=normalize_id_no_digit, threads=threads
        ),
        "val_en_200": _benchmark_rows(
            tstt_bin, model_path, val_en_rows, normalizer=normalize_en_text, threads=threads
        ),
    }


# ---------------------------------------------------------------------------
# CLI & Main Entrypoint
# ---------------------------------------------------------------------------


def _parse_yodas_shards(raw: str) -> list[int]:
    if not raw.strip():
        return []
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Bulletproof Colab A100 pure-CTC v5 scaling trainer for arbo-tstt-id-en-accurate-v5 "
            "with preflight checks, zero-waste GS2 streaming, optional SDPA Whisper YODAS cache, "
            "fused AdamW, NaN abort, per-epoch private HF checkpointing, and tstt conversion/eval."
        )
    )
    p.add_argument("--hf-token-env", type=str, default="HF_TOKEN")
    p.add_argument("--hf-ckpt-repo", type=str, default=HF_PRIVATE_REPO)
    p.add_argument("--hf-prefix", type=str, default=HF_DEFAULT_PREFIX)
    p.add_argument("--init-hf-file", type=str, default=HF_INIT_FILENAME)
    p.add_argument("--init-nemo", type=Path, default=None)
    p.add_argument("--resume-from-hf", action="store_true")

    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--tstt-src", type=Path, default=DEFAULT_TSTT_SRC)
    p.add_argument("--tstt-bin", type=Path, default=DEFAULT_TSTT_BIN)

    p.add_argument("--max-gs2", type=int, default=750000)
    p.add_argument("--max-cv11", type=int, default=22906)
    p.add_argument("--max-en", type=int, default=25000)
    p.add_argument("--val-en-clips", type=int, default=200)
    p.add_argument("--fleurs-upsample", type=int, default=3)

    p.add_argument("--yodas-shards", type=str, default="1,2")
    p.add_argument("--no-yodas", action="store_true")
    p.add_argument("--max-yodas", type=int, default=30000)
    p.add_argument("--save-yodas-hf", action="store_true")
    p.add_argument("--whisper-batch-size", type=int, default=128)
    p.add_argument("--malay-min-ratio", type=float, default=0.15)

    p.add_argument("--bucket-size", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=192)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--precision", type=str, default="bf16-mixed")
    p.add_argument("--num-workers", type=int, default=8)

    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=3.5e-5)
    p.add_argument("--min-lr", type=float, default=1.5e-6)
    p.add_argument("--warmup-steps", type=int, default=400)
    p.add_argument("--tstt-threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--force-rebuild", action="store_true")
    p.add_argument("--skip-baseline-eval", action="store_true")
    p.add_argument("--skip-export", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args(argv)
    args.yodas_shards = [] if args.no_yodas else _parse_yodas_shards(args.yodas_shards)
    return args


def _file_size_or_none(path: Path | None) -> int | None:
    return path.stat().st_size if (path is not None and path.is_file()) else None


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(raw_argv)
    t_start = time.time()

    args.smoke_fleurs = 64
    args.smoke_val = 32
    if args.smoke_test:
        args.max_gs2 = min(args.max_gs2, 64)
        args.max_cv11 = min(args.max_cv11, 32)
        args.max_en = min(args.max_en, 32)
        args.max_yodas = min(args.max_yodas, 16)
        args.fleurs_upsample = 1
        args.bucket_size = min(args.bucket_size, 32)
        args.epochs = 1
        args.warmup_steps = 5

    preflight, hf_token = preflight_check(args, raw_argv)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = args.out_dir / "progress.json"

    if preflight.resume_progress:
        progress = ProgressState.from_dict(preflight.resume_progress)
        progress.status = "running"
        progress.error = None
    else:
        progress = ProgressState(hf_prefix=args.hf_prefix, status="running")
    progress.touch(t_start)
    write_json_atomic(progress.to_dict(), progress_path)

    uploaded_final_status = False
    try:
        init_nemo = resolve_init_nemo(args, preflight, hf_token)
        prep = prepare_datasets(args, hf_token)
        progress.dataset_counts = prep["counts"]
        progress.touch(t_start)
        write_json_atomic(progress.to_dict(), progress_path)

        best_nemo_path, unk_stats = train_v5_pure_ctc(
            init_nemo=init_nemo,
            train_manifest=prep["train_manifest"],
            val_manifest=prep["val_combined_manifest"],
            args=args,
            preflight=preflight,
            hf_token=hf_token,
            progress=progress,
            progress_path=progress_path,
            t_start=t_start,
        )

        eval_results: dict[str, Any] = {}
        tstt_commit: str | None = None
        q8_path: Path | None = None
        q8rs_path: Path | None = None
        q4_path: Path | None = None

        if not args.skip_export:
            tstt_commit, tstt_bin, q8_path, q8rs_path, q4_path = convert_to_tstt_ctc(
                best_nemo_path,
                args.out_dir,
                args.tstt_src,
                args.tstt_bin,
            )
            val_id_rows = read_jsonl_rows(prep["val_id_manifest"])
            val_en_rows = read_jsonl_rows(prep["val_en_manifest"])

            if not args.skip_baseline_eval:
                try:
                    from huggingface_hub import hf_hub_download

                    baseline_path = Path(
                        hf_hub_download(
                            repo_id=HF_PUBLIC_BASELINE_REPO,
                            filename=HF_PUBLIC_BASELINE_FILE,
                            repo_type="model",
                        )
                    )
                    eval_results["baseline_v4_q8rs"] = evaluate_model_suites(
                        tstt_bin=tstt_bin,
                        model_path=baseline_path,
                        label="baseline_v4_q8rs",
                        val_id_rows=val_id_rows,
                        val_en_rows=val_en_rows,
                        threads=args.tstt_threads,
                    )
                except Exception as exc:
                    print(f"[eval:baseline] WARNING baseline unavailable: {exc}", flush=True)

            q8rs_target = q8rs_path if (q8rs_path and q8rs_path.is_file()) else q8_path
            eval_results["after_q8rs"] = evaluate_model_suites(
                tstt_bin=tstt_bin,
                model_path=q8rs_target,
                label="after_q8rs",
                val_id_rows=val_id_rows,
                val_en_rows=val_en_rows,
                threads=args.tstt_threads,
            )
            if q4_path is not None and q4_path.is_file():
                eval_results["after_q4"] = evaluate_model_suites(
                    tstt_bin=tstt_bin,
                    model_path=q4_path,
                    label="after_q4",
                    val_id_rows=val_id_rows,
                    val_en_rows=val_en_rows,
                    threads=args.tstt_threads,
                )

            report = {
                "model": MODEL_NAME,
                "tstt_commit": tstt_commit,
                "preflight": asdict(preflight),
                "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                "tokenizer_unk": unk_stats,
                "dataset_counts": prep["counts"],
                "epoch_history": progress.epochs,
                "best_epoch": progress.best_epoch,
                "best_val_wer": progress.best_val_wer,
                "artifacts": {
                    "best_nemo": str(best_nemo_path),
                    "q8_bytes": _file_size_or_none(q8_path),
                    "q8rs_bytes": _file_size_or_none(q8rs_path),
                    "q4_bytes": _file_size_or_none(q4_path),
                },
                "eval": eval_results,
                "elapsed_sec": round(time.time() - t_start, 1),
            }
            report_path = args.out_dir / "eval_report_v5.json"
            write_json_atomic(report, report_path)

            if q8rs_target is not None and q8rs_target.is_file():
                upload_file_with_retry(
                    local_path=q8rs_target,
                    repo_id=args.hf_ckpt_repo,
                    path_in_repo=_join_hf_path(args.hf_prefix, q8rs_target.name),
                    token=hf_token,
                )
            if q4_path is not None and q4_path.is_file():
                upload_file_with_retry(
                    local_path=q4_path,
                    repo_id=args.hf_ckpt_repo,
                    path_in_repo=_join_hf_path(args.hf_prefix, q4_path.name),
                    token=hf_token,
                )
            upload_file_with_retry(
                local_path=report_path,
                repo_id=args.hf_ckpt_repo,
                path_in_repo=_join_hf_path(args.hf_prefix, report_path.name),
                token=hf_token,
            )

        progress.status = "completed"
        progress.touch(t_start)
        write_json_atomic(progress.to_dict(), progress_path)
        upload_file_with_retry(
            local_path=progress_path,
            repo_id=args.hf_ckpt_repo,
            path_in_repo=_join_hf_path(args.hf_prefix, "progress.json"),
            token=hf_token,
        )
        uploaded_final_status = True
        print(f"[done] Completed {MODEL_NAME} in {progress.elapsed_sec:.1f}s.", flush=True)
        return 0
    except KeyboardInterrupt:
        progress.status = "interrupted"
        progress.error = "KeyboardInterrupt"
        raise
    except Exception as exc:
        msg = str(exc)
        progress.status = "aborted_nan" if "[nan_abort]" in msg else "failed"
        progress.error = msg[:1000]
        raise
    finally:
        if not uploaded_final_status:
            progress.touch(t_start)
            write_json_atomic(progress.to_dict(), progress_path)
            try:
                upload_file_with_retry(
                    local_path=progress_path,
                    repo_id=args.hf_ckpt_repo,
                    path_in_repo=_join_hf_path(args.hf_prefix, "progress.json"),
                    token=hf_token,
                )
            except Exception as upload_exc:
                print(
                    f"[finally] WARNING failed uploading final progress.json: {upload_exc}",
                    flush=True,
                )


if __name__ == "__main__":
    raise SystemExit(main())
