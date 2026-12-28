#!/usr/bin/env python3
"""Commercial-safe v6 hybrid TDT+CTC bilingual (ID+EN) trainer with digit-preserving BPE.

Initializes nvidia/parakeet-tdt_ctc-110m with a fresh lowercase 1,024-token SentencePiece BPE
tokenizer (nmt_nfkc, character_coverage=1.0, split_digits=True) preserving ASCII digits 0-9
and apostrophes, grafts encoder.* weights from v5_scale/v5_ep01.nemo (or --init-encoder-nemo),
trains the full hybrid TDT+CTC model with optional encoder head warmup, uploads every epoch
checkpoint (v6_epXX.nemo) and progress.json to private HF arbo-team/arbo-tstt-id-ckpts/v6_tdt/,
and exports/evaluates both TDT v2 and CTC v1 .tstt variants.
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

MODEL_NAME = "arbo-tstt-id-en-tdt-v6"
BASE_MODEL_NAME = "nvidia/parakeet-tdt_ctc-110m"
HF_PRIVATE_REPO = "arbo-team/arbo-tstt-id-ckpts"
HF_INIT_ENCODER_FILE = "v5_scale/v5_ep01.nemo"
HF_DEFAULT_PREFIX = "v6_tdt"
HF_PUBLIC_BASELINE_REPO = "arbo-team/arbo-tstt-id"
HF_PUBLIC_BASELINE_FILE = "arbo-tstt-id-en-accurate-v4.q8rs.tstt"

YODAS_HF_TAR_DEFAULT = "datasets/yodas3_s12_20k.tar"
YODAS_HF_MANIFEST_DEFAULT = "datasets/yodas3_id.jsonl"

GS2_REPO_ID = "speechcolab/gigaspeech2"
GS2_TSV_PATH = "data/id/train_refined.tsv"
FLEURS_REPO_ID = "google/fleurs"
CV11_REPO_ID = "evanarlian/common_voice_11_0_id_filtered"
LIBRI_REPO_ID = "openslr/librispeech_asr"
YODAS_REPO_ID = "espnet/yodas3"
WHISPER_MODEL_ID = "openai/whisper-large-v3-turbo"
TSTT_REPO_URL = "https://github.com/spelabs-ai/tstt"

DEFAULT_WORK_DIR = Path("/content/arbo-v6-work")
DEFAULT_OUT_DIR = Path("/content/arbo-v6-out")
DEFAULT_TSTT_REPO = Path("/content/tstt-v6")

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
HF_UPLOAD_RETRIES = 3
REQUIRED_TDT_DURATIONS = [0, 1, 2, 3, 4]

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
_V6_ALLOWED_RE = re.compile(r"[^a-z0-9'\s]+")
_ALPHA_ALLOWED_RE = re.compile(r"[^a-z'\s]+")
_SPACE_RE = re.compile(r"\s+")
_EDGE_APOS_RE = re.compile(r"(?:(?<=^)|(?<=\s))'+|'+(?=\s|$)")
_CV11_TRAIN_SHARD_RE = re.compile(r"^data/train-.*\.parquet$")
_EP_NEMO_RE = re.compile(r"^v6_ep(\d+)\.nemo$")
_RTF_RE = re.compile(r"audio\s+([0-9.]+)\s+s,\s+compute\s+([0-9.]+)\s+s")

_SUBTITLE_CREDITS = (
    "sub indo",
    "subtitle",
    "subscribe",
    "amara.org",
)

_MALAY_WORD_MARKERS = frozenset(
    {
        "kerana", "faham", "bahawa", "cikgu", "encik", "puan", "ringgit", "malaysia",
        "kitorang", "korang", "hampa", "hangpa", "depa", "takde", "takda", "takleh",
        "takkanlah", "syok", "seronok", "kelakar", "sempoi", "pegi", "stesen",
        "universiti", "syarikat", "basikal", "lori", "budak", "awak", "mahu", "hendak",
        "tengok", "cakap", "jom", "sahaja", "elok", "bandaraya", "selangor", "johor",
        "penang", "kelantan", "terengganu", "kedah", "perlis", "melaka", "sarawak",
        "sabah", "putrajaya", "pahang", "perak", "seremban", "ipoh", "petaling",
        "subang", "klang", "berhad", "sdn", "bhd", "bumbung", "tingkap", "bilik",
        "pejabat", "pasaraya", "tandas", "telefon", "televisyen", "khabar", "bising",
        "degil", "senyap", "sekejap", "laju", "perlahan",
    }
)

_MALAY_PHRASE_MARKERS = (
    "macam mana", "apa khabar", "kat sini", "kat situ", "kat mana", "tak nak",
    "tak boleh", "tak ada", "macam ni", "macam tu", "nak pergi", "sdn bhd",
    "kuala lumpur", "pulau pinang", "negeri sembilan", "selamat petang",
)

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
        return cls(**{k: v for k, v in data.items() if k in valid_keys})


@dataclass(frozen=True)
class PreflightResult:
    token_source: str
    gpu_name: str
    vram_gb: float
    free_disk_gb: float
    batch_size: int
    grad_accum: int
    num_workers: int
    precision: str
    resume_nemo_name: str | None = None
    resume_progress: dict[str, Any] | None = None


@dataclass(frozen=True)
class TsttVariantArtifacts:
    variant: str
    q8_path: Path | None
    q8rs_path: Path | None
    q4_path: Path | None

    def preferred_q8(self) -> Path | None:
        if self.q8rs_path is not None and self.q8rs_path.is_file():
            return self.q8rs_path
        if self.q8_path is not None and self.q8_path.is_file():
            return self.q8_path
        return None


@dataclass(frozen=True)
class ExportBundle:
    tstt_bin: Path | None
    tstt_commit: str | None
    tdt: TsttVariantArtifacts
    ctc: TsttVariantArtifacts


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


def has_subtitle_credit(text: str) -> bool:
    low = text.lower()
    return any(marker in low for marker in _SUBTITLE_CREDITS)


def has_repeated_word_loop(text: str, ngram_size: int = 4) -> bool:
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


def filter_transcript_v6(
    raw_text: str,
    duration: float | None = None,
    *,
    min_sec: float = MIN_CLIP_SEC,
    max_sec: float = MAX_CLIP_SEC,
    min_cps: float = MIN_CPS,
    max_cps: float = MAX_CPS,
) -> tuple[str | None, str | None]:
    """Filter transcript for v6 while preserving ASCII digits 0-9 and contractions."""
    if duration is not None and not (min_sec <= duration <= max_sec):
        return None, "duration"
    if not raw_text or not raw_text.strip():
        return None, "empty"
    if has_subtitle_credit(raw_text):
        return None, "subtitle_credit"

    norm = normalize_v6_text(raw_text)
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


def compute_digit_coverage(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    with_digit = sum(1 for r in rows if _DIGIT_RE.search(str(r.get("text") or "")))
    pct = round(100.0 * with_digit / total, 2) if total else 0.0
    return {"rows": total, "with_digit": with_digit, "digit_pct": pct}


def is_malay_text(text: str) -> bool:
    low = text.lower()
    if any(phrase in low for phrase in _MALAY_PHRASE_MARKERS):
        return True
    tokens = set(low.split())
    return any(tok in _MALAY_WORD_MARKERS for tok in tokens)


def is_malay_video(transcripts: Sequence[str], min_ratio: float = 0.15) -> tuple[bool, float]:
    non_empty = [t for t in transcripts if t and t.strip()]
    if not non_empty:
        return False, 0.0
    hits = sum(1 for t in non_empty if is_malay_text(t))
    ratio = hits / len(non_empty)
    return ratio >= min_ratio, round(ratio, 4)


def check_finite_value(value: float, step: int, label: str = "loss") -> None:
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


def _safe_extract_tar(tf: tarfile.TarFile, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    try:
        tf.extractall(path=dest, filter="data")
    except TypeError:
        tf.extractall(path=dest)


def upload_file_with_retry(
    *,
    local_path: Path,
    repo_id: str,
    path_in_repo: str,
    token: str,
    repo_type: str = "model",
    max_retries: int = HF_UPLOAD_RETRIES,
) -> None:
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
    with path.open("r", encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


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


def _has_cli_flag(argv: Sequence[str], flag: str) -> bool:
    return any(a == flag or a.startswith(f"{flag}=") for a in argv)


def _resolve_batch_config(
    args: argparse.Namespace,
    vram_gb: float,
    argv: Sequence[str],
) -> tuple[int, int, int]:
    user_bs = _has_cli_flag(argv, "--batch-size")
    user_ga = _has_cli_flag(argv, "--grad-accum")
    user_nw = _has_cli_flag(argv, "--num-workers")

    if vram_gb >= 35.0:
        auto_bs, auto_ga, auto_nw = 64, 3, 8
    elif vram_gb >= 20.0:
        auto_bs, auto_ga, auto_nw = 24, 8, 8
    else:
        auto_bs, auto_ga, auto_nw = 12, 16, 4

    bs = int(args.batch_size) if (user_bs and args.batch_size is not None) else auto_bs
    ga = int(args.grad_accum) if (user_ga and args.grad_accum is not None) else auto_ga
    nw = int(args.num_workers) if (user_nw and args.num_workers is not None) else auto_nw
    return bs, ga, nw


def preflight_check(args: argparse.Namespace, argv: Sequence[str]) -> tuple[PreflightResult, str]:
    t0 = time.time()
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "12")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "12")

    required_pkgs = ["torch", "nemo", "soundfile", "pyarrow", "sentencepiece", "huggingface_hub"]
    if not args.use_hf_yodas and args.yodas_shards:
        required_pkgs.append("transformers")
    missing_pkgs: list[str] = []
    for pkg in required_pkgs:
        try:
            __import__(pkg)
        except Exception:
            missing_pkgs.append(pkg)
    if missing_pkgs:
        raise RuntimeError(
            f"[preflight] Missing required Python packages: {missing_pkgs}."
        )

    token, token_source = resolve_hf_token(args.hf_token_env)
    if not token:
        raise RuntimeError(
            f"[preflight] HF token not found (checked env:{args.hf_token_env}, "
            "/root/.cache/huggingface/token, and colab userdata HF_TOKEN)."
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
            f"[preflight] Cannot access gated dataset {GS2_REPO_ID}/{GS2_TSV_PATH}: {exc}."
        ) from exc
    print(f"[preflight] Verified access to gated {GS2_REPO_ID}/{GS2_TSV_PATH}.", flush=True)

    resume_nemo_name: str | None = None
    resume_progress: dict[str, Any] | None = None
    try:
        repo_info = api.model_info(args.hf_ckpt_repo, token=token)
        repo_files = [s.rfilename for s in (repo_info.siblings or [])]
        repo_file_set = set(repo_files)
    except Exception as exc:
        raise RuntimeError(
            f"[preflight] Cannot access private checkpoint repo {args.hf_ckpt_repo}: {exc}."
        ) from exc
    print(f"[preflight] Verified access to private {args.hf_ckpt_repo} ({len(repo_files)} files).", flush=True)

    if args.resume_from_hf:
        latest = _find_latest_hf_epoch_nemo(repo_files, args.hf_prefix)
        if latest is None:
            raise RuntimeError(
                f"[preflight] --resume-from-hf set, but no v6_epXX.nemo found under "
                f"{args.hf_ckpt_repo}/{args.hf_prefix}."
            )
        resume_nemo_name = latest[1]
        prog_repo_path = _join_hf_path(args.hf_prefix, "progress.json")
        if prog_repo_path in repo_file_set:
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
    elif args.init_encoder_nemo:
        local_enc = Path(args.init_encoder_nemo)
        if not local_enc.is_file() and args.init_encoder_nemo not in repo_file_set:
            raise RuntimeError(
                f"[preflight] --init-encoder-nemo '{args.init_encoder_nemo}' not found locally "
                f"or in {args.hf_ckpt_repo}."
            )

    if args.use_hf_yodas and not args.no_yodas:
        if args.yodas_hf_tar not in repo_file_set:
            raise RuntimeError(
                f"[preflight] --use-hf-yodas set, but {args.yodas_hf_tar} not found in "
                f"{args.hf_ckpt_repo}. Pass --no-use-hf-yodas or --no-yodas."
            )
        has_yodas_manifest = args.yodas_hf_manifest in repo_file_set
        print(
            f"[preflight] Verified HF YODAS archive {args.yodas_hf_tar} "
            f"(external manifest={has_yodas_manifest}).",
            flush=True,
        )

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("[preflight] CUDA GPU is required for v6 training, but none detected.")
    props = torch.cuda.get_device_properties(0)
    gpu_name = props.name
    vram_gb = props.total_memory / (1024**3)
    batch_size, grad_accum, num_workers = _resolve_batch_config(args, vram_gb, argv)
    precision = args.precision
    if precision == "bf16-mixed" and not torch.cuda.is_bf16_supported():
        print("[preflight] WARNING bf16 unsupported; falling back to 16-mixed.", flush=True)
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
        num_workers=num_workers,
        precision=precision,
        resume_nemo_name=resume_nemo_name,
        resume_progress=resume_progress,
    )
    print(
        f"[preflight] OK in {time.time() - t0:.1f}s | GPU={gpu_name} ({vram_gb:.1f} GB) | "
        f"disk={free_disk_gb:.1f} GB free | bs={batch_size}x{grad_accum} (eff={batch_size * grad_accum}) | "
        f"nw={num_workers} | precision={precision}",
        flush=True,
    )
    return res, token


# ---------------------------------------------------------------------------
# Audio Decoding & Dataset Collectors
# ---------------------------------------------------------------------------


def _decode_audio_bytes(raw: bytes) -> tuple[Any, int] | tuple[None, None]:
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
            "ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0",
            "-ac", "1", "-ar", str(TARGET_SR), "-f", "f32le", "pipe:1",
        ]
        try:
            proc = subprocess.run(cmd, input=raw, capture_output=True, check=False, timeout=30)
            if proc.returncode == 0 and proc.stdout:
                samples = np.frombuffer(proc.stdout, dtype=np.float32).copy()
                if samples.size > 0:
                    return samples, TARGET_SR
        except Exception:
            pass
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
    sf.write(str(out_flac), np.clip(arr, -1.0, 1.0), TARGET_SR, format="FLAC", subtype="PCM_16")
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
                norm_text, reason = filter_transcript_v6(raw_text, duration=None)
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
                    _, reason = filter_transcript_v6(norm_text, duration=dur)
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
                    _, reason = filter_transcript_v6(norm_text, duration=dur)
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


def collect_gigaspeech2_wav(
    *,
    out_manifest: Path,
    audio_dir: Path,
    max_clips: int,
    hf_token: str,
    force_rebuild: bool = False,
) -> tuple[int, dict[str, int]]:
    if max_clips <= 0:
        return 0, {}
    if not force_rebuild and manifest_is_live(out_manifest):
        existing = count_jsonl_rows(out_manifest)
        if existing >= max_clips:
            print(f"[data:gs2_id] Reusing manifest ({existing} clips): {out_manifest}", flush=True)
            return existing, {"reused": existing}

    from concurrent.futures import ProcessPoolExecutor, as_completed
    from huggingface_hub import hf_hub_download
    import multiprocessing as mp

    t0 = time.time()
    print(f"[data:gs2_id] Downloading {GS2_REPO_ID}/{GS2_TSV_PATH}...", flush=True)
    tsv_path = hf_hub_download(
        repo_id=GS2_REPO_ID,
        filename=GS2_TSV_PATH,
        repo_type="dataset",
        token=hf_token,
    )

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

    n_workers = min(10, max(2, (os.cpu_count() or 2) - 2))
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
                batch_n = min(n_workers, need_est, 128 - next_shard)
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
        f"[data:gs2_id] Saved {kept} clips -> {out_manifest} (dropped={drop_counts}, {time.time() - t0:.1f}s)",
        flush=True,
    )
    return kept, drop_counts


def _extract_row_text_digit_preferred(row: dict[str, Any]) -> str:
    for key in ("raw_transcription", "transcription", "sentence", "text", "transcript"):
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
            raw_text = _extract_row_text_digit_preferred(row)
            text_v6 = normalize_v6_text(raw_text)
            if not text_v6:
                skipped += 1
                continue
            samples, sr = _extract_audio_array(_extract_row_audio(row))
            if samples is None or sr is None:
                skipped += 1
                continue
            flac_path = audio_dir / f"{tag}_{kept:07d}.flac"
            dur = write_pcm16_flac(samples, sr, flac_path, enforce_duration=enforce_duration)
            if dur is None:
                skipped += 1
                continue
            entry: dict[str, Any] = {
                "audio_filepath": str(flac_path.resolve()),
                "duration": dur,
                "text": text_v6,
                "text_numwords": normalize_id_numwords(raw_text),
                "text_no_digit": normalize_id_no_digit(raw_text),
                "has_digit": bool(_DIGIT_RE.search(text_v6)),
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
                text = normalize_v6_text(_extract_row_text_digit_preferred(row))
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
        if fn.endswith(".parquet") and (fn.startswith(slash) or fn.startswith(dash) or fn == exact)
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
                text = normalize_v6_text(_extract_row_text_digit_preferred(row))
                if not text:
                    skipped += 1
                    continue
                samples, sr = _extract_audio_array(_extract_row_audio(row))
                if samples is None or sr is None:
                    skipped += 1
                    continue
                flac_path = audio_dir / f"{tag}_{kept:07d}.flac"
                dur = write_pcm16_flac(samples, sr, flac_path, enforce_duration=enforce_duration)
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


def collect_yodas3_from_hf_tar(
    *,
    hf_ckpt_repo: str,
    tar_in_repo: str,
    manifest_in_repo: str,
    out_manifest: Path,
    audio_root: Path,
    max_clips: int | None,
    hf_token: str,
    force_rebuild: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Reuse archived YODAS3 tar + manifest from private HF with zero Whisper CU cost."""
    if not force_rebuild and manifest_is_live(out_manifest):
        existing = count_jsonl_rows(out_manifest)
        print(f"[data:yodas3:hf] Reusing manifest ({existing} clips): {out_manifest}", flush=True)
        return existing, {"reused": existing, "source": "hf_archive", "whisper_cu_cost": 0.0}

    from huggingface_hub import hf_hub_download

    t0 = time.time()
    print(f"[data:yodas3:hf] Downloading {hf_ckpt_repo}/{tar_in_repo}...", flush=True)
    tar_local = hf_hub_download(
        repo_id=hf_ckpt_repo,
        filename=tar_in_repo,
        repo_type="model",
        token=hf_token,
    )
    audio_root.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(tar_local, "r:*") as tf:
            _safe_extract_tar(tf, audio_root)
    finally:
        _delete_hf_cached_file(tar_local)

    extracted_manifest = audio_root / "yodas3_id.jsonl"
    raw_manifest_path = extracted_manifest if extracted_manifest.is_file() else None
    if raw_manifest_path is None:
        print(
            f"[data:yodas3:hf] Manifest not at tar root; downloading {hf_ckpt_repo}/{manifest_in_repo}...",
            flush=True,
        )
        raw_manifest_path = Path(
            hf_hub_download(
                repo_id=hf_ckpt_repo,
                filename=manifest_in_repo,
                repo_type="model",
                token=hf_token,
            )
        )

    yodas_audio_dir = audio_root / "yodas3_id"
    raw_rows = read_jsonl_rows(raw_manifest_path)
    kept_rows: list[dict[str, Any]] = []
    missing_audio = 0
    for row in raw_rows:
        if max_clips is not None and max_clips > 0 and len(kept_rows) >= max_clips:
            break
        old_fp = str(row.get("audio_filepath") or "")
        fname = Path(old_fp).name
        cand = yodas_audio_dir / fname
        if not cand.is_file():
            cand = audio_root / fname
        if not cand.is_file():
            missing_audio += 1
            continue
        text_v6 = normalize_v6_text(str(row.get("text") or ""))
        dur = float(row.get("duration") or 0.0)
        if not text_v6 or not (MIN_CLIP_SEC <= dur <= MAX_CLIP_SEC):
            continue
        kept_rows.append(
            {
                "audio_filepath": str(cand.resolve()),
                "duration": round(dur, 4),
                "text": text_v6,
                "source": "yodas3_id",
            }
        )

    if not kept_rows:
        raise RuntimeError(
            f"[data:yodas3:hf] 0 usable clips found after extracting {tar_in_repo} (missing_audio={missing_audio})."
        )
    write_jsonl_atomic(kept_rows, out_manifest)
    stats = {
        "source": "hf_archive",
        "tar_in_repo": tar_in_repo,
        "kept": len(kept_rows),
        "missing_audio": missing_audio,
        "whisper_cu_cost": 0.0,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"[data:yodas3:hf] Ready: {json.dumps(stats)}", flush=True)
    return len(kept_rows), stats


def _extract_yodas_segments(meta_row: dict[str, Any] | None, total_dur: float) -> list[tuple[float, float]]:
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
                e_f = float(end) if end is not None else s_f + float(dur)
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
    meta_row: dict[str, Any] | None,
) -> tuple[str, list[tuple[Any, float]], bool]:
    samples, sr = _decode_audio_bytes(raw_bytes)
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
    def __init__(
        self,
        *,
        processor: Any,
        whisper: Any,
        dtype: Any,
        device: str = "cuda",
        batch_size: int = 32,
        malay_min_ratio: float = 0.15,
        max_new_tokens: int = 128,
    ) -> None:
        self.processor = processor
        self.whisper = whisper
        self.dtype = dtype
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.malay_min_ratio = malay_min_ratio
        self.max_new_tokens = int(max_new_tokens)
        gen_cfg = getattr(self.whisper, "generation_config", None)
        if gen_cfg is not None and getattr(gen_cfg, "max_length", None) is not None:
            gen_cfg.max_length = None
        self._pending: list[tuple[int, Any, float]] = []
        self._videos: dict[int, list[Any]] = {}
        self._next_job_id = 0
        self.dropped_malay_videos = 0
        self.dropped_clips = 0

    def clear(self) -> None:
        self._pending.clear()
        self._videos.clear()

    def _finalize_video(self, video_id: str, results: list[tuple[Any, float, str]]) -> list[tuple[str, Any, float, str]]:
        if not results:
            return []
        malay_flag, malay_ratio = is_malay_video([hyp for _, _, hyp in results], min_ratio=self.malay_min_ratio)
        if malay_flag:
            self.dropped_malay_videos += 1
            self.dropped_clips += len(results)
            print(f"[data:yodas3] Dropped Malay video {video_id} (ratio={malay_ratio:.2f}, clips={len(results)})", flush=True)
            return []
        accepted: list[tuple[str, Any, float, str]] = []
        for seg_arr, seg_dur, hyp in results:
            norm, _ = filter_transcript_v6(hyp, duration=seg_dur)
            if norm is None:
                self.dropped_clips += 1
                continue
            accepted.append((video_id, seg_arr, seg_dur, norm))
        return accepted

    def enqueue_video(self, video_id: str, segs: Sequence[tuple[Any, float]]) -> list[tuple[str, Any, float, str]]:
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
            feats = self.processor([seg_arr for _, seg_arr, _ in chunk], sampling_rate=TARGET_SR, return_tensors="pt")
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


def collect_yodas3_whisper_wav(
    *,
    shards: Sequence[int],
    out_manifest: Path,
    audio_dir: Path,
    max_clips: int,
    hf_token: str,
    whisper_batch_size: int = 48,
    malay_min_ratio: float = 0.15,
    force_rebuild: bool = False,
) -> tuple[int, dict[str, Any]]:
    if not shards or max_clips <= 0:
        return 0, {"enabled": False}
    if not force_rebuild and manifest_is_live(out_manifest):
        existing = count_jsonl_rows(out_manifest)
        print(f"[data:yodas3] Reusing manifest ({existing} clips): {out_manifest}", flush=True)
        return existing, {"reused": existing, "source": "whisper_live"}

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
    )

    audio_dir.mkdir(parents=True, exist_ok=True)
    tmp_manifest = out_manifest.with_suffix(".tmp.jsonl")
    kept = 0
    decode_dropped = 0
    n_workers = min(6, max(2, os.cpu_count() or 2))
    max_inflight = n_workers * 2
    prev_tf_verbosity = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        with tmp_manifest.open("w", encoding="utf-8", newline="\n") as fh:
            def _write_accepted(items: list[tuple[str, Any, float, str]]) -> None:
                nonlocal kept, decode_dropped
                for vid, seg_arr, _, norm in items:
                    if kept >= max_clips:
                        break
                    wav_path = audio_dir / f"yodas_{kept:07d}.wav"
                    saved_dur = write_pcm16_wav(seg_arr, TARGET_SR, wav_path)
                    if saved_dur is None:
                        decode_dropped += 1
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

            for shard in shards:
                if kept >= max_clips:
                    break
                tar_rel = f"data/id/audio/{shard:04d}.tar"
                meta_rel = f"data/id/metadata/{shard:04d}.parquet"
                if tar_rel not in repo_files:
                    continue
                tar_local = hf_hub_download(repo_id=YODAS_REPO_ID, filename=tar_rel, repo_type="dataset", token=hf_token)
                meta_map: dict[str, dict[str, Any]] = {}
                if meta_rel in repo_files:
                    meta_local = hf_hub_download(repo_id=YODAS_REPO_ID, filename=meta_rel, repo_type="dataset", token=hf_token)
                    try:
                        for row in pq.read_table(meta_local).to_pylist():
                            rid = str(row.get("id") or "")
                            if rid:
                                meta_map[rid] = row
                    finally:
                        _delete_hf_cached_file(meta_local)

                inflight: set[Any] = set()
                pool = ThreadPoolExecutor(max_workers=n_workers)
                try:
                    def _drain(wait_all: bool = False) -> None:
                        nonlocal decode_dropped
                        while inflight and kept < max_clips:
                            done, _ = wait(inflight, return_when=ALL_COMPLETED if wait_all else FIRST_COMPLETED)
                            inflight.difference_update(done)
                            for fut in done:
                                stem, segs, failed = fut.result()
                                if failed:
                                    decode_dropped += 1
                                    continue
                                if segs:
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
                                _drain(wait_all=False)
                            if kept >= max_clips:
                                break
                            inflight.add(pool.submit(_decode_yodas_member, stem, raw_bytes, meta_map.get(stem)))

                    if kept < max_clips and inflight:
                        _drain(wait_all=True)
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
        dropped_malay = batcher.dropped_malay_videos
        dropped_clips = decode_dropped + batcher.dropped_clips
        del batcher, processor, whisper
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if kept == 0:
        tmp_manifest.unlink(missing_ok=True)
        return 0, {"source": "whisper_live", "kept": 0, "malay_videos_dropped": dropped_malay, "clips_dropped": dropped_clips}
    tmp_manifest.replace(out_manifest)
    return kept, {
        "source": "whisper_live",
        "kept": kept,
        "malay_videos_dropped": dropped_malay,
        "clips_dropped": dropped_clips,
        "elapsed_sec": round(time.time() - t0, 1),
    }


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
        f"[manifest] Wrote {len(ordered)} duration-bucketed rows ({len(buckets)} buckets of {bucket_size}) -> {out_manifest}",
        flush=True,
    )
    return len(ordered)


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

    _, gs2_drops = collect_gigaspeech2_wav(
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
    if not args.no_yodas:
        if args.use_hf_yodas:
            _, yodas_stats = collect_yodas3_from_hf_tar(
                hf_ckpt_repo=args.hf_ckpt_repo,
                tar_in_repo=args.yodas_hf_tar,
                manifest_in_repo=args.yodas_hf_manifest,
                out_manifest=yodas_manifest,
                audio_root=audio_root,
                max_clips=args.max_yodas,
                hf_token=hf_token,
                force_rebuild=args.force_rebuild,
            )
        elif args.yodas_shards:
            _, yodas_stats = collect_yodas3_whisper_wav(
                shards=args.yodas_shards,
                out_manifest=yodas_manifest,
                audio_dir=audio_root / "yodas3_id",
                max_clips=args.max_yodas,
                hf_token=hf_token,
                whisper_batch_size=args.whisper_batch_size,
                malay_min_ratio=args.malay_min_ratio,
                force_rebuild=args.force_rebuild,
            )

    gs2_rows = read_jsonl_rows(gs2_manifest) if gs2_manifest.is_file() else []
    fleurs_train_rows = read_jsonl_rows(fleurs_train_manifest)
    cv11_rows = read_jsonl_rows(cv11_manifest) if cv11_manifest.is_file() else []
    en_train_rows = read_jsonl_rows(en_train_manifest) if en_train_manifest.is_file() else []
    yodas_rows = read_jsonl_rows(yodas_manifest) if (not args.no_yodas and yodas_manifest.is_file()) else []
    val_id_rows = read_jsonl_rows(fleurs_val_manifest)
    val_en_rows = read_jsonl_rows(en_val_manifest)

    digit_coverage = {
        "gs2_id": compute_digit_coverage(gs2_rows),
        "fleurs_id_train": compute_digit_coverage(fleurs_train_rows),
        "cv11_id": compute_digit_coverage(cv11_rows),
        "libri_en_train": compute_digit_coverage(en_train_rows),
        "yodas3_id": compute_digit_coverage(yodas_rows),
        "val_id": compute_digit_coverage(val_id_rows),
        "val_en": compute_digit_coverage(val_en_rows),
    }
    print(f"[digits] Per-source digit coverage: {json.dumps(digit_coverage)}", flush=True)

    eval_texts: set[str] = set()
    for r in val_id_rows + val_en_rows:
        for key in ("text", "text_numwords", "text_no_digit"):
            val = str(r.get(key) or "").strip()
            if val:
                eval_texts.add(val)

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
    print(f"[leakage] text_overlap=0 | collisions_dropped={dropped_collisions}", flush=True)

    train_manifest = manifests_dir / "train_v6_bucketed.json"
    train_total = build_bucketed_manifest(
        combined_clean,
        train_manifest,
        bucket_size=args.bucket_size,
        seed=args.seed,
    )
    if train_total == 0:
        raise RuntimeError("No training rows survived filtering and deduplication.")

    val_combined_manifest = manifests_dir / "val_v6_combined.json"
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
        "digit_coverage": digit_coverage,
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
# Digit-Preserving Lowercase 1,024-token SentencePiece BPE Tokenizer
# ---------------------------------------------------------------------------


def build_v6_bpe_tokenizer(
    train_manifest: Path,
    tok_dir: Path,
    *,
    vocab_size: int = 1024,
    sample_size: int = 2000,
    max_unk_rate: float = MAX_UNK_RATE,
) -> tuple[Path, dict[str, Any]]:
    """Train lowercase digit-preserving SentencePiece BPE with split_digits=True."""
    import sentencepiece as spm

    tok_dir.mkdir(parents=True, exist_ok=True)
    model_file = tok_dir / "tokenizer.model"
    vocab_file = tok_dir / "tokenizer.vocab"
    vocab_txt = tok_dir / "vocab.txt"

    if not (model_file.is_file() and vocab_file.is_file() and vocab_txt.is_file()):
        corpus_path = tok_dir / "corpus.txt"
        n_lines = 0
        with train_manifest.open("r", encoding="utf-8") as fin, corpus_path.open("w", encoding="utf-8") as fout:
            for line in fin:
                if not line.strip():
                    continue
                txt = normalize_v6_text(str(json.loads(line).get("text", "")))
                if txt:
                    fout.write(txt + "\n")
                    n_lines += 1
        if n_lines == 0:
            raise RuntimeError(f"[tokenizer] Empty corpus generated from {train_manifest}")

        spm.SentencePieceTrainer.train(
            input=str(corpus_path),
            model_prefix=str(tok_dir / "tokenizer"),
            vocab_size=vocab_size,
            model_type="bpe",
            character_coverage=1.0,
            split_digits=True,
            required_chars="0123456789",
            pad_id=-1,
            bos_id=-1,
            eos_id=-1,
            unk_id=0,
            hard_vocab_limit=False,
            remove_extra_whitespaces=True,
            normalization_rule_name="nmt_nfkc",
        )

        pieces: list[str] = []
        with vocab_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    pieces.append(line.split("\t", 1)[0])
        vocab_txt.write_text("\n".join(pieces) + "\n", encoding="utf-8")
        print(f"[tokenizer] Trained lowercase digit-preserving BPE ({len(pieces)} pieces) -> {tok_dir}", flush=True)
    else:
        print(f"[tokenizer] Reusing existing BPE tokenizer in {tok_dir}", flush=True)

    sp = spm.SentencePieceProcessor(model_file=str(model_file))
    unk_id = sp.unk_id()
    digit_ids: dict[str, int] = {}
    for d in "0123456789":
        pid = sp.piece_to_id(d)
        assert pid != unk_id and pid >= 0, f"Tokenizer maps digit {d!r} to <unk> (id={pid})"
        digit_ids[d] = pid

    rows = read_jsonl_rows(train_manifest)[:sample_size]
    total_tokens = 0
    unk_tokens = 0
    samples_with_unk: list[str] = []
    for row in rows:
        text = normalize_v6_text(str(row.get("text") or ""))
        ids = sp.encode(text, out_type=int)
        total_tokens += len(ids)
        row_unks = sum(1 for i in ids if i == unk_id)
        unk_tokens += row_unks
        if row_unks > 0 and len(samples_with_unk) < 5:
            samples_with_unk.append(text[:80])

    unk_rate = (unk_tokens / total_tokens) if total_tokens else 0.0
    stats = {
        "vocab_size": sp.get_piece_size(),
        "unk_id": unk_id,
        "digit_ids": digit_ids,
        "rows_checked": len(rows),
        "total_tokens": total_tokens,
        "unk_tokens": unk_tokens,
        "unk_rate": round(unk_rate, 6),
        "samples_with_unk": samples_with_unk,
    }
    print(f"[tokenizer:check] {json.dumps(stats)}", flush=True)
    if unk_rate > max_unk_rate:
        raise RuntimeError(
            f"[tokenizer:unk] ABORT unk_rate={unk_rate:.5f} exceeds max_unk_rate={max_unk_rate:.5f} "
            f"(samples={samples_with_unk})"
        )
    return tok_dir, stats


# ---------------------------------------------------------------------------
# NeMo Init, Hybrid TDT+CTC Compatibility, Encoder Grafting & Training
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


def assert_tstt_tdt_compatible(model_cfg: Any) -> None:
    """Assert every invariant checked by spelabs-ai/tstt tools/convert.py (--tdt and CTC)."""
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
    if not isinstance(aux_ctc, dict):
        raise AssertionError("tstt export requires 'aux_ctc' in hybrid model config")
    joint = cfg.get("joint")
    if not isinstance(joint, dict):
        raise AssertionError("tstt --tdt export requires 'joint' in hybrid model config")

    joint_vocab = list(joint.get("vocabulary") or [])
    aux_ctc_vocab = list((aux_ctc.get("decoder") or {}).get("vocabulary") or [])
    if not joint_vocab or joint_vocab != aux_ctc_vocab:
        raise AssertionError(
            f"tstt --tdt vocabulary mismatch between joint ({len(joint_vocab)}) and aux_ctc.decoder ({len(aux_ctc_vocab)})"
        )

    decoder_cfg = cfg.get("decoder") or {}
    if decoder_cfg.get("blank_as_pad", True) is not True:
        raise AssertionError(f"tstt --tdt requires decoder.blank_as_pad=True, got {decoder_cfg.get('blank_as_pad')!r}")

    prednet_cfg = decoder_cfg.get("prednet") or {}
    if prednet_cfg.get("pred_rnn_layers", 1) != 1:
        raise AssertionError(f"tstt --tdt requires pred_rnn_layers=1, got {prednet_cfg.get('pred_rnn_layers')!r}")

    jointnet_cfg = joint.get("jointnet") or {}
    if jointnet_cfg.get("activation") != "relu":
        raise AssertionError(f"tstt --tdt requires joint.jointnet.activation='relu', got {jointnet_cfg.get('activation')!r}")

    decoding_cfg = cfg.get("decoding") or {}
    if decoding_cfg.get("model_type") != "tdt":
        raise AssertionError(f"tstt --tdt requires decoding.model_type='tdt', got {decoding_cfg.get('model_type')!r}")

    durs = [int(x) for x in (decoding_cfg.get("durations") or [])]
    if not durs or not all(0 <= x <= 255 for x in durs):
        raise AssertionError(f"tstt --tdt invalid decoding.durations={durs!r}")
    model_defaults_durs = (cfg.get("model_defaults") or {}).get("tdt_durations")
    if model_defaults_durs is not None and [int(x) for x in model_defaults_durs] != durs:
        raise AssertionError(
            f"tstt --tdt durations mismatch: decoding.durations={durs!r} vs model_defaults.tdt_durations={model_defaults_durs!r}"
        )

    max_symbols = (decoding_cfg.get("greedy") or {}).get("max_symbols")
    if max_symbols is None or int(max_symbols) <= 0:
        raise AssertionError(f"tstt --tdt requires positive decoding.greedy.max_symbols, got {max_symbols!r}")


def _extract_donor_state_dict(donor_nemo: Path) -> dict[str, Any]:
    """Load donor model_weights.ckpt directly from a .nemo archive without instantiating a second model."""
    import torch

    with tempfile.TemporaryDirectory(prefix="arbo_v6_donor_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        with tarfile.open(donor_nemo, "r:*") as tf:
            member = next((m for m in tf.getmembers() if m.isfile() and Path(m.name).name == "model_weights.ckpt"), None)
            if member is None:
                raise RuntimeError(f"model_weights.ckpt not found inside donor archive {donor_nemo}")
            extracted = tf.extractfile(member)
            if extracted is None:
                raise RuntimeError(f"Cannot read {member.name} from {donor_nemo}")
            ckpt_path = tmp_root / "model_weights.ckpt"
            ckpt_path.write_bytes(extracted.read())
        payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        return payload.get("state_dict", payload) if isinstance(payload, dict) else payload


def graft_encoder_weights(target_model: Any, donor_nemo: Path) -> dict[str, Any]:
    """Graft all matching encoder.* tensors from donor .nemo into target_model with strict shape checks."""
    import torch

    donor_sd = _extract_donor_state_dict(donor_nemo)
    target_sd = target_model.state_dict()

    donor_enc_keys = {k for k in donor_sd if k.startswith("encoder.")}
    target_enc_keys = {k for k in target_sd if k.startswith("encoder.")}
    matched_keys = sorted(donor_enc_keys & target_enc_keys)

    mismatches: list[str] = []
    to_load: dict[str, Any] = {}
    for key in matched_keys:
        src_t = donor_sd[key]
        dst_t = target_sd[key]
        if tuple(src_t.shape) != tuple(dst_t.shape):
            mismatches.append(f"{key}: donor={tuple(src_t.shape)} vs target={tuple(dst_t.shape)}")
            continue
        to_load[key] = src_t.to(dtype=dst_t.dtype)

    if mismatches:
        raise RuntimeError(
            f"[graft] ABORT {len(mismatches)} encoder shape mismatch(es): {mismatches[:8]}"
        )
    if not to_load:
        raise RuntimeError(f"[graft] ABORT 0 matching encoder.* tensors found between {donor_nemo} and target model.")

    with torch.no_grad():
        target_model.load_state_dict(to_load, strict=False)

    report = {
        "donor_nemo": str(donor_nemo),
        "grafted_count": len(to_load),
        "donor_encoder_keys": len(donor_enc_keys),
        "target_encoder_keys": len(target_enc_keys),
        "donor_only_count": len(donor_enc_keys - target_enc_keys),
        "target_only_count": len(target_enc_keys - donor_enc_keys),
        "shape_mismatches": 0,
    }
    print(f"[graft] {json.dumps(report)}", flush=True)
    return report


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


def _setup_standard_adamw(model: Any, open_dict_fn: Any) -> None:
    with open_dict_fn(model.cfg):
        if "fused" in model.cfg.optim:
            del model.cfg.optim["fused"]
    model.setup_optimization(model.cfg.optim)
    print("[optim] Using standard AdamW (compatible with Lightning AMP gradient_clip_val=1.0).", flush=True)


def _extract_val_metric(trainer: Any, keys: Sequence[str]) -> float | None:
    for container_name in ("callback_metrics", "logged_metrics"):
        metrics = getattr(trainer, container_name, None) or {}
        for key in keys:
            if key in metrics and metrics[key] is not None:
                val = metrics[key]
                try:
                    return float(val.detach().item() if hasattr(val, "detach") else val)
                except (TypeError, ValueError):
                    continue
    return None


def _resolve_donor_or_resume_nemo(
    args: argparse.Namespace,
    preflight: PreflightResult,
    hf_token: str,
) -> tuple[Path | None, bool]:
    from huggingface_hub import hf_hub_download

    if preflight.resume_nemo_name:
        print(f"[init] Downloading resume checkpoint {args.hf_ckpt_repo}/{preflight.resume_nemo_name}...", flush=True)
        return (
            Path(
                hf_hub_download(
                    repo_id=args.hf_ckpt_repo,
                    filename=preflight.resume_nemo_name,
                    repo_type="model",
                    token=hf_token,
                )
            ),
            True,
        )

    enc_spec = args.init_encoder_nemo
    if not enc_spec:
        return None, False
    local_path = Path(enc_spec)
    if local_path.is_file():
        print(f"[init] Using local encoder donor: {local_path}", flush=True)
        return local_path, False

    print(f"[init] Downloading encoder donor {args.hf_ckpt_repo}/{enc_spec}...", flush=True)
    return (
        Path(
            hf_hub_download(
                repo_id=args.hf_ckpt_repo,
                filename=enc_spec,
                repo_type="model",
                token=hf_token,
            )
        ),
        False,
    )


def train_v6_hybrid_tdt(
    *,
    donor_or_resume_nemo: Path | None,
    is_resume: bool,
    train_manifest: Path,
    val_manifest: Path,
    args: argparse.Namespace,
    preflight: PreflightResult,
    hf_token: str,
    progress: ProgressState,
    progress_path: Path,
    t_start: float,
) -> tuple[Path, dict[str, Any], dict[str, Any] | None]:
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
                sub for sub in pl_module.modules() if isinstance(sub, torch.nn.modules.batchnorm._BatchNorm)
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

    class HeadWarmupCallback(Callback):
        """Freeze encoder for the first N optimizer steps while warming up TDT+joint+CTC heads."""

        def __init__(self, warmup_steps: int, keep_bn_frozen: bool) -> None:
            self._warmup_steps = max(0, int(warmup_steps))
            self._keep_bn_frozen = keep_bn_frozen
            self._encoder_trainable: list[Any] = []
            self._frozen = False

        def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
            del trainer
            if self._warmup_steps <= 0 or not hasattr(pl_module, "encoder"):
                return
            self._encoder_trainable = [p for p in pl_module.encoder.parameters() if p.requires_grad]
            for p in self._encoder_trainable:
                p.requires_grad_(False)
            pl_module.encoder.eval()
            self._frozen = True
            print(
                f"[head_warmup] Frozen {len(self._encoder_trainable)} encoder tensors "
                f"for first {self._warmup_steps} optimizer steps.",
                flush=True,
            )

        def on_train_batch_start(
            self,
            trainer: pl.Trainer,
            pl_module: pl.LightningModule,
            batch: Any,
            batch_idx: int,
        ) -> None:
            del batch, batch_idx
            if not self._frozen:
                return
            if int(getattr(trainer, "global_step", 0)) >= self._warmup_steps:
                for p in self._encoder_trainable:
                    p.requires_grad_(True)
                pl_module.encoder.train()
                if self._keep_bn_frozen:
                    _apply_freeze_bn(pl_module)
                self._frozen = False
                print(
                    f"[head_warmup] Unfroze {len(self._encoder_trainable)} encoder tensors "
                    f"at global_step={trainer.global_step} (freeze_bn={self._keep_bn_frozen}).",
                    flush=True,
                )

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
                check_finite_value(float(loss_obj.detach().item()), step, label="loss")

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
            nemo_name = f"v6_ep{ep:02d}.nemo"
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

    graft_report: dict[str, Any] | None = None
    if is_resume:
        assert donor_or_resume_nemo is not None
        print(f"[train] Resuming hybrid TDT+CTC model from {donor_or_resume_nemo}...", flush=True)
        model = EncDecHybridRNNTCTCBPEModel.restore_from(str(donor_or_resume_nemo), map_location="cpu")
        tok_stats = {"reused_from_resume": True}
    else:
        tok_dir, tok_stats = build_v6_bpe_tokenizer(
            train_manifest,
            args.work_dir / f"tokenizer_v6_bpe_{args.vocab_size}",
            vocab_size=args.vocab_size,
            sample_size=2000,
            max_unk_rate=MAX_UNK_RATE,
        )
        print(f"[train] Loading base hybrid model {BASE_MODEL_NAME}...", flush=True)
        model = EncDecHybridRNNTCTCBPEModel.from_pretrained(model_name=BASE_MODEL_NAME)
        model.change_vocabulary(new_tokenizer_dir=str(tok_dir), new_tokenizer_type="bpe")
        with open_dict(model.cfg):
            model.cfg.decoding.durations = list(REQUIRED_TDT_DURATIONS)
            if "model_defaults" in model.cfg and model.cfg.model_defaults is not None:
                model.cfg.model_defaults.tdt_durations = list(REQUIRED_TDT_DURATIONS)
            if "greedy" not in model.cfg.decoding or model.cfg.decoding.greedy is None:
                model.cfg.decoding.greedy = OmegaConf.create({"max_symbols": 10})
            elif model.cfg.decoding.greedy.get("max_symbols") is None:
                model.cfg.decoding.greedy.max_symbols = 10
        if donor_or_resume_nemo is not None:
            graft_report = graft_encoder_weights(model, donor_or_resume_nemo)

    # Ensure blank/pad embedding row remains exact zero as asserted by convert.py --tdt.
    emb_w = model.decoder.prediction.embed.weight
    if emb_w[-1].any().item():
        with torch.no_grad():
            emb_w[-1].zero_()
        print("[compat] Zeroed decoder.prediction.embed.weight[-1] blank/pad row.", flush=True)

    assert_tstt_tdt_compatible(model.cfg)

    start_epoch = max(0, progress.last_epoch + 1)
    remaining_epochs = max(0, args.epochs - start_epoch)
    if remaining_epochs == 0:
        raise RuntimeError(
            f"Resume progress already reached last_epoch={progress.last_epoch} >= target epochs={args.epochs}."
        )

    with open_dict(model.cfg):
        if getattr(model.cfg, "aux_ctc", None) is not None:
            model.cfg.aux_ctc.ctc_loss_weight = float(args.ctc_loss_weight)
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
        model.cfg.train_ds.num_workers = preflight.num_workers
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
        model.cfg.validation_ds.num_workers = preflight.num_workers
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
        model.ctc_loss_weight = float(args.ctc_loss_weight)

    model._epoch_history = []
    model._epoch_t0 = time.time()
    model._epoch_steps = 0
    model._epoch_clips = 0

    ckpt_dir = args.out_dir / "checkpoints"
    backup_recorder = EpochBackupRecorder(ckpt_dir)
    orig_val_epoch_end = model.on_validation_epoch_end

    def _wrapped_on_validation_epoch_end(self: Any) -> Any:
        out = orig_val_epoch_end()
        is_sanity = bool(self.trainer is not None and getattr(self.trainer, "sanity_checking", False))
        if is_sanity:
            return out

        val_wer = _extract_val_metric(self.trainer, ("val_wer", "val_wer_rnnt", "val_wer_ctc"))
        val_loss = _extract_val_metric(self.trainer, ("val_loss", "val_rnnt_loss"))
        val_wer_ctc = _extract_val_metric(self.trainer, ("val_wer_ctc",))
        wer_f = float(val_wer) if val_wer is not None else 1.0
        loss_f = float(val_loss) if val_loss is not None else 0.0

        now = time.time()
        epoch_t0 = float(getattr(self, "_epoch_t0", now))
        epoch_steps = int(getattr(self, "_epoch_steps", 0))
        epoch_clips = int(getattr(self, "_epoch_clips", 0))
        epoch_sec = max(0.0, now - epoch_t0)
        it_per_s = (epoch_steps / epoch_sec) if epoch_sec > 0 and epoch_steps > 0 else 0.0
        clips_per_s = (epoch_clips / epoch_sec) if epoch_sec > 0 and epoch_clips > 0 else 0.0
        peak_vram = (
            float(torch.cuda.max_memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else 0.0
        )
        global_epoch = int(getattr(self, "current_epoch", 0)) + start_epoch

        rec: dict[str, Any] = {
            "epoch": global_epoch,
            "val_wer": round(wer_f, 4),
            "val_wer_ctc": round(float(val_wer_ctc), 4) if val_wer_ctc is not None else None,
            "val_loss": round(loss_f, 4),
            "epoch_sec": round(epoch_sec, 1),
            "steps": epoch_steps,
            "clips": epoch_clips,
            "it_per_s": round(it_per_s, 2),
            "clips_per_s": round(clips_per_s, 1),
            "peak_vram_mib": round(peak_vram, 1),
        }
        print(
            f"[epoch {global_epoch:02d}] val_wer={rec['val_wer']:.4f} "
            f"val_wer_ctc={rec['val_wer_ctc']} val_loss={rec['val_loss']:.4f} | "
            f"epoch_sec={epoch_sec:.1f} | it/s={it_per_s:.2f} | clips/s={clips_per_s:.1f} | "
            f"peak_vram={peak_vram:.0f} MiB",
            flush=True,
        )
        self._epoch_history.append(rec)
        # Lightning 2.x fires callback on_validation_epoch_end BEFORE pl_module.on_validation_epoch_end.
        backup_recorder.record(self, dict(rec))
        return out

    model.on_validation_epoch_end = types.MethodType(_wrapped_on_validation_epoch_end, model)

    model.setup_training_data(model.cfg.train_ds)
    model.setup_validation_data(model.cfg.validation_ds)
    n_bn_frozen = _apply_freeze_bn(model) if args.freeze_bn else 0
    _setup_standard_adamw(model, open_dict)

    head_warmup = 0 if is_resume else int(args.head_warmup_steps)
    print(
        f"[train] Hybrid TDT+CTC (ctc_weight={args.ctc_loss_weight}) | freeze_bn={args.freeze_bn} ({n_bn_frozen} BN) | "
        f"head_warmup_steps={head_warmup} | lr={args.lr}->{args.min_lr} | warmup={args.warmup_steps} | "
        f"start_epoch={start_epoch} remaining={remaining_epochs}",
        flush=True,
    )

    callbacks: list[Callback] = [EpochTimingCallback(), NaNLossAbortCallback(initial_steps=10, every_n=200)]
    if args.freeze_bn:
        callbacks.append(FreezeBatchNormCallback())
    if head_warmup > 0:
        callbacks.append(HeadWarmupCallback(head_warmup, keep_bn_frozen=args.freeze_bn))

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

    return best_nemo_path, tok_stats, graft_report


# ---------------------------------------------------------------------------
# spelabs-ai/tstt Dual Export (TDT v2 + CTC v1) & Evaluation
# ---------------------------------------------------------------------------


def _ensure_tstt_repo(tstt_repo: Path) -> str | None:
    """Clone spelabs-ai/tstt only if missing; never wipe or overwrite an existing git repo."""
    if not (tstt_repo / "tools" / "convert.py").is_file():
        if (tstt_repo / ".git").exists():
            raise RuntimeError(
                f"[tstt] Refusing to overwrite existing git repo at {tstt_repo} (tools/convert.py missing)."
            )
        if tstt_repo.exists() and any(tstt_repo.iterdir()):
            raise RuntimeError(
                f"[tstt] Refusing to wipe non-empty directory {tstt_repo}; pass a clean --tstt-repo path."
            )
        tstt_repo.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", TSTT_REPO_URL, str(tstt_repo)], check=True)
    res = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(tstt_repo),
        capture_output=True,
        text=True,
        check=False,
    )
    commit = res.stdout.strip() if res.returncode == 0 else None
    print(f"[tstt] Using {tstt_repo} (commit={commit})", flush=True)
    return commit


def _locate_tstt_binary(tstt_bin: Path | None, tstt_repo: Path) -> Path | None:
    candidates = ([tstt_bin] if tstt_bin is not None else []) + [tstt_repo / "tstt", tstt_repo / "build" / "tstt"]
    for cand in candidates:
        if cand.is_file():
            return cand
    if (tstt_repo / "Makefile").is_file():
        try:
            subprocess.run(["make", "-j"], cwd=str(tstt_repo), check=True)
            for cand in (tstt_repo / "tstt", tstt_repo / "build" / "tstt"):
                if cand.is_file():
                    return cand
        except Exception as exc:
            print(f"[tstt] WARNING failed building tstt binary: {exc}", flush=True)
    return None


def _export_tstt_variant(
    *,
    tstt_repo: Path,
    extracted_dir: Path,
    out_dir: Path,
    variant: str,
    use_tdt: bool,
) -> TsttVariantArtifacts:
    base = f"{MODEL_NAME}-{variant}"
    q8_path = out_dir / f"{base}.q8.tstt"
    q8rs_path: Path | None = out_dir / f"{base}.q8rs.tstt"
    q4_path: Path | None = out_dir / f"{base}.q4.tstt"

    convert_py = tstt_repo / "tools" / "convert.py"
    extra_flags = ["--tdt"] if use_tdt else []
    subprocess.run(
        [sys.executable, str(convert_py), str(extracted_dir), str(q8_path), "--quant", "q8", "--fold-ln", *extra_flags],
        check=True,
    )

    add_rowsums_py = tstt_repo / "tools" / "add_rowsums.py"
    if add_rowsums_py.is_file():
        try:
            subprocess.run([sys.executable, str(add_rowsums_py), str(q8_path), str(q8rs_path)], check=True)
        except Exception as exc:
            print(f"[tstt:{variant}] WARNING add_rowsums.py failed: {exc}", flush=True)
            q8rs_path.unlink(missing_ok=True)
            q8rs_path = None
    else:
        q8rs_path = None

    try:
        subprocess.run(
            [sys.executable, str(convert_py), str(extracted_dir), str(q4_path), "--quant", "q4", "--fold-ln", *extra_flags],
            check=True,
        )
    except Exception as exc:
        print(f"[tstt:{variant}] WARNING q4 conversion failed: {exc}", flush=True)
        q4_path.unlink(missing_ok=True)
        q4_path = None

    q8rs_str = f"{q8rs_path.stat().st_size / 1e6:.2f} MB" if (q8rs_path and q8rs_path.is_file()) else "skipped"
    q4_str = f"{q4_path.stat().st_size / 1e6:.2f} MB" if (q4_path and q4_path.is_file()) else "skipped"
    print(
        f"[tstt:{variant}] Exported q8={q8_path.stat().st_size / 1e6:.2f} MB | q8rs={q8rs_str} | q4={q4_str}",
        flush=True,
    )
    return TsttVariantArtifacts(variant=variant, q8_path=q8_path, q8rs_path=q8rs_path, q4_path=q4_path)


def convert_both_tstt_variants(
    nemo_path: Path,
    out_dir: Path,
    tstt_repo: Path,
    tstt_bin_pref: Path | None,
) -> ExportBundle:
    commit = _ensure_tstt_repo(tstt_repo)
    extracted_dir = out_dir / "extracted_nemo"
    if extracted_dir.exists():
        shutil.rmtree(extracted_dir)
    with tarfile.open(nemo_path, "r:*") as tar:
        _safe_extract_tar(tar, extracted_dir)
    try:
        tdt_art = _export_tstt_variant(
            tstt_repo=tstt_repo, extracted_dir=extracted_dir, out_dir=out_dir, variant="tdt", use_tdt=True
        )
        ctc_art = _export_tstt_variant(
            tstt_repo=tstt_repo, extracted_dir=extracted_dir, out_dir=out_dir, variant="ctc", use_tdt=False
        )
    finally:
        shutil.rmtree(extracted_dir, ignore_errors=True)
    tstt_bin = _locate_tstt_binary(tstt_bin_pref, tstt_repo)
    return ExportBundle(tstt_bin=tstt_bin, tstt_commit=commit, tdt=tdt_art, ctc=ctc_art)


def _benchmark_rows(
    tstt_bin: Path,
    model_path: Path,
    rows: Sequence[dict[str, Any]],
    *,
    normalizer: Callable[[str], str],
    ref_field: str = "text",
    threads: int = 4,
    chunk_size: int = 128,
) -> dict[str, Any]:
    if not rows:
        return {"clips": 0, "error": "empty eval rows"}
    refs: list[str] = []
    hyps: list[str] = []
    total_audio_s = 0.0
    total_compute_s = 0.0

    with tempfile.TemporaryDirectory(prefix="tstt_v6_eval_") as tmp_dir:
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
                refs.append(normalizer(str(row.get(ref_field) or row.get("text") or "")))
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
        "val_id_digits": _benchmark_rows(
            tstt_bin, model_path, val_id_rows, normalizer=normalize_v6_text, ref_field="text", threads=threads
        ),
        "val_id_numwords": _benchmark_rows(
            tstt_bin, model_path, val_id_rows, normalizer=normalize_id_numwords, ref_field="text_numwords", threads=threads
        ),
        "val_id_no_digit": _benchmark_rows(
            tstt_bin, model_path, val_id_nodigit_rows, normalizer=normalize_id_no_digit, ref_field="text_no_digit", threads=threads
        ),
        "val_en_200": _benchmark_rows(
            tstt_bin, model_path, val_en_rows, normalizer=normalize_v6_text, ref_field="text", threads=threads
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
            "Commercial-safe v6 hybrid TDT+CTC bilingual (ID+EN) trainer with a digit-preserving "
            "lowercase 1,024-token SentencePiece BPE tokenizer (split_digits=True), encoder grafting "
            "from v5_ep01.nemo, HF YODAS3 archive reuse, per-epoch private HF uploads, and dual "
            "TDT v2 + CTC v1 .tstt export/evaluation."
        )
    )
    p.add_argument("--hf-token-env", type=str, default="HF_TOKEN")
    p.add_argument("--hf-ckpt-repo", type=str, default=HF_PRIVATE_REPO)
    p.add_argument("--hf-prefix", type=str, default=HF_DEFAULT_PREFIX)
    p.add_argument(
        "--init-encoder-nemo",
        type=str,
        default=HF_INIT_ENCODER_FILE,
        help="Local path or private HF filename for encoder.* grafting (default: v5_scale/v5_ep01.nemo).",
    )
    p.add_argument("--resume-from-hf", action="store_true")

    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--tstt-repo", type=Path, default=DEFAULT_TSTT_REPO)
    p.add_argument("--tstt-bin", type=Path, default=None)

    p.add_argument("--max-gs2", type=int, default=750000)
    p.add_argument("--max-cv11", type=int, default=22906)
    p.add_argument("--max-en", type=int, default=25000)
    p.add_argument("--val-en-clips", type=int, default=200)
    p.add_argument("--fleurs-upsample", type=int, default=3)

    p.add_argument(
        "--use-hf-yodas",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse archived YODAS3 tar+manifest from private HF with zero Whisper CU cost (default: True).",
    )
    p.add_argument("--yodas-hf-tar", type=str, default=YODAS_HF_TAR_DEFAULT)
    p.add_argument("--yodas-hf-manifest", type=str, default=YODAS_HF_MANIFEST_DEFAULT)
    p.add_argument("--yodas-shards", type=str, default="1,2")
    p.add_argument("--no-yodas", action="store_true")
    p.add_argument("--max-yodas", type=int, default=20000)
    p.add_argument("--whisper-batch-size", type=int, default=48)
    p.add_argument("--malay-min-ratio", type=float, default=0.15)

    p.add_argument("--vocab-size", type=int, default=1024)
    p.add_argument("--bucket-size", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=None, help="Auto: L4=24, A100=64, <20GB=12.")
    p.add_argument("--grad-accum", type=int, default=None, help="Auto: L4=8, A100=3, <20GB=16 (eff=192).")
    p.add_argument("--num-workers", type=int, default=None, help="Auto: L4/A100=8, <20GB=4.")
    p.add_argument("--precision", type=str, default="bf16-mixed")

    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min-lr", type=float, default=2e-6)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--head-warmup-steps", type=int, default=500)
    p.add_argument("--ctc-loss-weight", type=float, default=0.3)
    p.add_argument("--freeze-bn", action=argparse.BooleanOptionalAction, default=True)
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
        args.head_warmup_steps = min(args.head_warmup_steps, 5)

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
        donor_or_resume, is_resume = _resolve_donor_or_resume_nemo(args, preflight, hf_token)
        prep = prepare_datasets(args, hf_token)
        progress.dataset_counts = prep["counts"]
        progress.touch(t_start)
        write_json_atomic(progress.to_dict(), progress_path)

        best_nemo_path, tok_stats, graft_report = train_v6_hybrid_tdt(
            donor_or_resume_nemo=donor_or_resume,
            is_resume=is_resume,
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
        if not args.skip_export:
            bundle = convert_both_tstt_variants(best_nemo_path, args.out_dir, args.tstt_repo, args.tstt_bin)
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
                        tstt_bin=bundle.tstt_bin,
                        model_path=baseline_path,
                        label="baseline_v4_q8rs",
                        val_id_rows=val_id_rows,
                        val_en_rows=val_en_rows,
                        threads=args.tstt_threads,
                    )
                except Exception as exc:
                    print(f"[eval:baseline] WARNING baseline unavailable: {exc}", flush=True)

            for label, path in (
                ("tdt_q8rs", bundle.tdt.preferred_q8()),
                ("tdt_q4", bundle.tdt.q4_path),
                ("ctc_q8rs", bundle.ctc.preferred_q8()),
                ("ctc_q4", bundle.ctc.q4_path),
            ):
                if path is not None and path.is_file():
                    eval_results[label] = evaluate_model_suites(
                        tstt_bin=bundle.tstt_bin,
                        model_path=path,
                        label=label,
                        val_id_rows=val_id_rows,
                        val_en_rows=val_en_rows,
                        threads=args.tstt_threads,
                    )

            report = {
                "model": MODEL_NAME,
                "base_model": BASE_MODEL_NAME,
                "tstt_commit": bundle.tstt_commit,
                "preflight": asdict(preflight),
                "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                "tokenizer": tok_stats,
                "encoder_graft": graft_report,
                "dataset_counts": prep["counts"],
                "epoch_history": progress.epochs,
                "best_epoch": progress.best_epoch,
                "best_val_wer": progress.best_val_wer,
                "artifacts": {
                    "best_nemo": str(best_nemo_path),
                    "tdt_q8_bytes": _file_size_or_none(bundle.tdt.q8_path),
                    "tdt_q8rs_bytes": _file_size_or_none(bundle.tdt.q8rs_path),
                    "tdt_q4_bytes": _file_size_or_none(bundle.tdt.q4_path),
                    "ctc_q8_bytes": _file_size_or_none(bundle.ctc.q8_path),
                    "ctc_q8rs_bytes": _file_size_or_none(bundle.ctc.q8rs_path),
                    "ctc_q4_bytes": _file_size_or_none(bundle.ctc.q4_path),
                },
                "eval": eval_results,
                "elapsed_sec": round(time.time() - t_start, 1),
            }
            report_path = args.out_dir / "eval_report_v6.json"
            write_json_atomic(report, report_path)

            for artifact in (
                bundle.tdt.preferred_q8(),
                bundle.tdt.q4_path,
                bundle.ctc.preferred_q8(),
                bundle.ctc.q4_path,
                report_path,
            ):
                if artifact is not None and artifact.is_file():
                    upload_file_with_retry(
                        local_path=artifact,
                        repo_id=args.hf_ckpt_repo,
                        path_in_repo=_join_hf_path(args.hf_prefix, artifact.name),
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
                print(f"[finally] WARNING failed uploading final progress.json: {upload_exc}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
