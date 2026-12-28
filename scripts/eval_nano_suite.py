#!/usr/bin/env python3
"""Pure-Python evaluation harness for Tier 0 Nano .tstt models via spelabs-ai/tstt."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import shlex
import shutil
import subprocess
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable, Sequence

MAX_ID_INT = 999_999_999
DEFAULT_TSTT_BIN = Path("/root/tstt-beam/build/tstt")
DEFAULT_ID100 = Path("/root/tstt-bench/id_rows.json")
DEFAULT_ID291 = Path("/root/arbo-tiny-v3-work/manifests/val_id_manifest.json")
DEFAULT_YOD47 = Path("/root/yodas3-probe/manifests/yodas3_clean_47.jsonl")
DEFAULT_EN = Path("/root/tstt-bench/rows.json")

_BRAND_ALIASES: dict[str, tuple[str, ...]] = {
    "elpiji": ("elpiji", "lpg"),
    "lpg": ("lpg", "elpiji"),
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
_RTF_RE = re.compile(r"audio\s+([0-9.]+)\s+s,\s+compute\s+([0-9.]+)\s+s")
_RSS_KB_RE = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")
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
# Text Normalization & Metrics (exact parity with train_bi_tdt_v6.py)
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
    if not text:
        return ""
    s = _fold_ascii_lower(text)
    s = _V6_ALLOWED_RE.sub(" ", s)
    s = _EDGE_APOS_RE.sub(" ", s)
    return _SPACE_RE.sub(" ", s).strip()


def normalize_id_numwords(text: str) -> str:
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
        "wer": round((word_edits / word_total) if word_total else 0.0, 5),
        "cer": round((char_edits / char_total) if char_total else 0.0, 5),
        "word_edits": word_edits,
        "word_total": word_total,
        "char_edits": char_edits,
        "char_total": char_total,
    }


def brand_matches(hyp_norm: str, brand_kw: str, extra_aliases: Sequence[str] = ()) -> bool:
    kw = normalize_v6_text(brand_kw)
    if not kw:
        return False
    candidates = set(_BRAND_ALIASES.get(kw, (kw,)))
    candidates.add(kw)
    for alias in extra_aliases:
        norm_a = normalize_v6_text(alias)
        if norm_a:
            candidates.add(norm_a)
    for term in candidates:
        if re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", hyp_norm):
            return True
    return False


def compute_brand_recall(rows: Sequence[dict[str, Any]], hyps_raw: Sequence[str]) -> dict[str, Any]:
    hits = total = fp = 0
    misses: list[dict[str, str]] = []
    for row, hyp_raw in zip(rows, hyps_raw):
        kw = str(row.get("brand_kw") or "")
        if not kw:
            continue
        aliases = row.get("aliases") or ()
        hyp_norm = normalize_v6_text(hyp_raw)
        matched = brand_matches(hyp_norm, kw, aliases)
        if row.get("kw_in_ref"):
            total += 1
            if matched:
                hits += 1
            else:
                misses.append({"kw": kw, "ref": str(row.get("text") or ""), "hyp": hyp_raw})
        elif matched:
            fp += 1
    return {
        "hits": hits,
        "total": total,
        "recall": round((hits / total) if total else 0.0, 4),
        "fp": fp,
        "misses": misses[:10],
    }


# ---------------------------------------------------------------------------
# IO, Sizing & Runner
# ---------------------------------------------------------------------------


def load_rows(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    items = json.loads(raw) if raw[0] == "[" else [json.loads(l) for l in raw.splitlines() if l.strip()]
    out: list[dict[str, Any]] = []
    for r in items:
        rec = dict(r)
        rec["_path"] = str(r.get("audio_filepath") or r.get("path") or "")
        rec["_dur"] = float(r.get("duration") if r.get("duration") is not None else r.get("dur", 0.0))
        out.append(rec)
    return out


class _CountingSink:
    def __init__(self) -> None:
        self.count = 0

    def write(self, data: bytes) -> int:
        n = len(data)
        self.count += n
        return n

    def flush(self) -> None:
        pass


def measure_model_sizes(path: Path, *, skip_br11: bool) -> dict[str, Any]:
    raw_bytes = path.stat().st_size
    sink = _CountingSink()
    with gzip.GzipFile(filename="", mode="wb", compresslevel=9, fileobj=sink, mtime=0) as gz:
        with open(path, "rb") as fh:
            shutil.copyfileobj(fh, gz, length=1024 * 1024)
    out: dict[str, Any] = {
        "raw_bytes": raw_bytes,
        "gzip9_bytes": sink.count,
        "br11_bytes": None,
    }
    if not skip_br11:
        try:
            import brotli  # type: ignore

            comp = brotli.Compressor(quality=11)
            total = 0
            with open(path, "rb") as fh:
                while chunk := fh.read(1024 * 1024):
                    total += len(comp.process(chunk))
            total += len(comp.finish())
            out["br11_bytes"] = total
        except ImportError:
            out["br11_note"] = "brotli not installed"
    return out


def _run_tstt(
    tstt_bin: Path,
    model_path: Path,
    rows: Sequence[dict[str, Any]],
    *,
    threads: int,
    chunk_size: int,
    extra_args: Sequence[str],
    time_bin: str | None,
) -> tuple[list[str], dict[str, Any]]:
    hyps: list[str] = []
    audio_s = 0.0
    compute_s = 0.0
    peak_rss_kb = 0

    for start in range(0, len(rows), chunk_size):
        chunk = rows[start : start + chunk_size]
        paths = [r["_path"] for r in chunk]
        cmd = [str(tstt_bin), "-m", str(model_path), "-t", str(threads), *extra_args, *paths]
        if time_bin is not None:
            cmd = [time_bin, "-v", *cmd]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        wall_s = time.perf_counter() - t0

        out_lines = proc.stdout.splitlines()
        if len(out_lines) < len(chunk):
            out_lines.extend([""] * (len(chunk) - len(out_lines)))
        hyps.extend(out_lines[: len(chunk)])

        m_rtf = _RTF_RE.search(proc.stderr)
        if m_rtf:
            audio_s += float(m_rtf.group(1))
            compute_s += float(m_rtf.group(2))
        else:
            audio_s += sum(float(r["_dur"]) for r in chunk)
            compute_s += wall_s

        m_rss = _RSS_KB_RE.search(proc.stderr)
        if m_rss:
            peak_rss_kb = max(peak_rss_kb, int(m_rss.group(1)))

    rtf = (compute_s / audio_s) if audio_s > 0 else 0.0
    timing = {
        "clips": len(rows),
        "audio_sec": round(audio_s, 3),
        "compute_sec": round(compute_s, 4),
        "rtf": round(rtf, 5),
        "realtime_x": round(1.0 / rtf, 1) if rtf > 0 else 0.0,
        "peak_rss_mib": round(peak_rss_kb / 1024.0, 2) if peak_rss_kb > 0 else None,
    }
    return hyps, timing


def _score_id_suite(rows: Sequence[dict[str, Any]], hyps_raw: Sequence[str]) -> dict[str, Any]:
    refs_dig: list[str] = []
    hyps_dig: list[str] = []
    refs_nw: list[str] = []
    hyps_nw: list[str] = []
    refs_nd: list[str] = []
    hyps_nd: list[str] = []
    for row, hyp_raw in zip(rows, hyps_raw):
        ref_raw = str(row.get("text") or "")
        rd = normalize_v6_text(ref_raw)
        refs_dig.append(rd)
        hyps_dig.append(normalize_v6_text(hyp_raw))
        refs_nw.append(normalize_id_numwords(ref_raw))
        hyps_nw.append(normalize_id_numwords(hyp_raw))
        if not _DIGIT_RE.search(rd):
            refs_nd.append(normalize_id_no_digit(ref_raw))
            hyps_nd.append(normalize_id_no_digit(hyp_raw))
    return {
        "clips": len(rows),
        "no_digit_clips": len(refs_nd),
        "dig": compute_wer_cer(refs_dig, hyps_dig),
        "nw": compute_wer_cer(refs_nw, hyps_nw),
        "nd": compute_wer_cer(refs_nd, hyps_nd),
    }


def _score_simple_suite(
    rows: Sequence[dict[str, Any]], hyps_raw: Sequence[str], normalizer: Callable[[str], str] = normalize_v6_text
) -> dict[str, Any]:
    refs = [normalizer(str(r.get("text") or "")) for r in rows]
    hyps = [normalizer(h) for h in hyps_raw]
    return {"clips": len(rows), **compute_wer_cer(refs, hyps)}


def parse_model_specs(items: Sequence[str]) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"Model spec must be name=path, got {item!r}")
        name, p_str = item.split("=", 1)
        name = name.strip()
        path = Path(p_str.strip())
        if not name:
            raise ValueError(f"Empty model name in {item!r}")
        if not path.is_file():
            raise FileNotFoundError(f"Model file not found: {path}")
        out.append((name, path))
    return out


def _fmt_mb(n: int | None) -> str:
    return f"{n / 1e6:.2f}M" if n is not None else "n/a"


def _fmt_pct(m: dict[str, Any]) -> str:
    return f"{m['wer']*100:.2f}/{m['cer']*100:.2f}"


def print_summary_table(report: dict[str, Any]) -> None:
    threads = report["threads"]
    primary_t = str(threads[0])
    extra_ts = [str(t) for t in threads[1:]]
    extra_hdr = "".join(f" {f'RTx({t}t)':>9}" for t in extra_ts)
    hdr = (
        f"{'Model':<22} {'Raw':>7} {'Gz9':>7} {'Br11':>7} | "
        f"{'ID100 dig':>11} {'ID291 dig':>11} {'ID291 nw':>11} {'ID291 nd':>11} | "
        f"{'YOD47':>11} {'Brand':>6} {'EN':>11} | {f'RTx({primary_t}t)':>9}{extra_hdr} {'RSS MiB':>8}"
    )
    print("\n" + hdr)
    print("-" * len(hdr))
    for entry in report["models"]:
        sz = entry["sizes"]
        acc = entry["accuracy"]
        perf = entry["perf"][primary_t]["id291"]
        rss = f"{perf['peak_rss_mib']:.1f}" if perf["peak_rss_mib"] is not None else "n/a"
        br = acc["yod47"]["brand"]
        br_str = f"{br['hits']}/{br['total']}"
        extra_cols = "".join(f" {entry['perf'][t]['id291']['realtime_x']:>8.1f}x" for t in extra_ts)
        print(
            f"{entry['name']:<22} {_fmt_mb(sz['raw_bytes']):>7} {_fmt_mb(sz['gzip9_bytes']):>7} {_fmt_mb(sz['br11_bytes']):>7} | "
            f"{_fmt_pct(acc['id100']['dig']):>11} {_fmt_pct(acc['id291']['dig']):>11} "
            f"{_fmt_pct(acc['id291']['nw']):>11} {_fmt_pct(acc['id291']['nd']):>11} | "
            f"{_fmt_pct(acc['yod47']):>11} {br_str:>6} {_fmt_pct(acc['en']):>11} | "
            f"{perf['realtime_x']:>8.1f}x{extra_cols} {rss:>8}"
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate .tstt models across ID100/ID291/YOD47/EN.")
    p.add_argument("--models", nargs="+", required=True, help="List of name=path specs.")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=str, default="4,1", help="Comma-separated thread counts (first used for accuracy).")
    p.add_argument("--skip-br11", action="store_true")
    p.add_argument("--tstt-bin", type=Path, default=DEFAULT_TSTT_BIN)
    p.add_argument("--chunk-size", type=int, default=128)
    p.add_argument("--extra-args", type=str, default="", help="Optional extra CLI flags passed to tstt.")
    p.add_argument("--id100", type=Path, default=DEFAULT_ID100)
    p.add_argument("--id291", type=Path, default=DEFAULT_ID291)
    p.add_argument("--yod47", type=Path, default=DEFAULT_YOD47)
    p.add_argument("--en", type=Path, default=DEFAULT_EN)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    models = parse_model_specs(args.models)
    if not args.tstt_bin.is_file():
        raise FileNotFoundError(f"tstt binary not found: {args.tstt_bin}")
    threads = [int(t.strip()) for t in args.threads.split(",") if t.strip()]
    if not threads:
        raise ValueError("Provide at least one thread count in --threads")
    extra_args = shlex.split(args.extra_args) if args.extra_args.strip() else []
    time_bin = "/usr/bin/time" if os.path.isfile("/usr/bin/time") else None

    suites = {
        "id100": load_rows(args.id100),
        "id291": load_rows(args.id291),
        "yod47": load_rows(args.yod47),
        "en": load_rows(args.en),
    }

    report: dict[str, Any] = {
        "tstt_bin": str(args.tstt_bin),
        "threads": threads,
        "extra_args": extra_args,
        "suite_counts": {k: len(v) for k, v in suites.items()},
        "models": [],
    }

    for name, path in models:
        print(f"[eval] {name} ({path})", flush=True)
        sizes = measure_model_sizes(path, skip_br11=args.skip_br11)
        perf: dict[str, dict[str, Any]] = {}
        primary_hyps: dict[str, list[str]] = {}

        for t_idx, t_count in enumerate(threads):
            t_key = str(t_count)
            perf[t_key] = {}
            for s_name, rows in suites.items():
                hyps, timing = _run_tstt(
                    args.tstt_bin,
                    path,
                    rows,
                    threads=t_count,
                    chunk_size=args.chunk_size,
                    extra_args=extra_args,
                    time_bin=time_bin,
                )
                perf[t_key][s_name] = timing
                if t_idx == 0:
                    primary_hyps[s_name] = hyps

        yod_score = _score_simple_suite(suites["yod47"], primary_hyps["yod47"])
        yod_score["brand"] = compute_brand_recall(suites["yod47"], primary_hyps["yod47"])
        accuracy = {
            "id100": _score_id_suite(suites["id100"], primary_hyps["id100"]),
            "id291": _score_id_suite(suites["id291"], primary_hyps["id291"]),
            "yod47": yod_score,
            "en": _score_simple_suite(suites["en"], primary_hyps["en"]),
        }
        report["models"].append(
            {
                "name": name,
                "path": str(path),
                "sizes": sizes,
                "accuracy": accuracy,
                "perf": perf,
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print_summary_table(report)
    print(f"\n[eval] Wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
