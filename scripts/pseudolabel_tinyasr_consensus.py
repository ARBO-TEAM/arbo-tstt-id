#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

_NON_ALNUM_RE = re.compile(r"[^\w\s]|_", re.UNICODE)
_LOAD_RE = re.compile(
    r"LOAD_MS=([0-9.]+)\s+COMPUTE_SEC=([0-9.]+)\s+AUDIO_SEC=([0-9.]+)"
)


def normalize_text(text: str) -> str:
    cleaned = _NON_ALNUM_RE.sub(" ", text.lower())
    return " ".join(cleaned.split())


def has_consecutive_repeat(tokens: list[str], min_run: int = 3) -> bool:
    if len(tokens) < min_run:
        return False
    run = 1
    prev = tokens[0]
    for tok in tokens[1:]:
        if tok == prev:
            run += 1
            if run >= min_run:
                return True
        else:
            prev = tok
            run = 1
    return False


def levenshtein_chars(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    start = 0
    end_a = len(a)
    end_b = len(b)
    while start < end_a and start < end_b and a[start] == b[start]:
        start += 1
    while end_a > start and end_b > start and a[end_a - 1] == b[end_b - 1]:
        end_a -= 1
        end_b -= 1
    a = a[start:end_a]
    b = b[start:end_b]
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        curr_append = curr.append
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            ins = curr[j - 1] + 1
            dele = prev[j] + 1
            sub = prev[j - 1] + cost
            curr_append(ins if ins < dele and ins < sub else (dele if dele < sub else sub))
        prev = curr
    return prev[-1]


def _extract_texts(obj: Any, out: list[str]) -> None:
    if isinstance(obj, list):
        for item in obj:
            _extract_texts(item, out)
    elif isinstance(obj, dict) and "text" in obj and obj["text"] is not None:
        piece = str(obj["text"]).strip()
        if piece:
            out.append(piece)


def parse_bench_stdout(stdout: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for line in stdout.splitlines():
        if "\t" not in line:
            continue
        wav_path, payload = line.split("\t", 1)
        wav_path = wav_path.strip()
        if not wav_path:
            continue
        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            parsed[wav_path] = ""
            continue
        parts: list[str] = []
        _extract_texts(data, parts)
        parsed[wav_path] = " ".join(parts).strip()
    return parsed


def classify_consensus(
    whisper_text: str,
    tinyasr_text: str,
    agree_cer: float,
    max_cer: float,
) -> tuple[str | None, str, float | None]:
    whisp_norm = normalize_text(whisper_text)
    tasr_norm = normalize_text(tinyasr_text)
    if not whisp_norm and not tasr_norm:
        return None, "drop_empty_or_halluc", None

    is_tk_halluc = ("terima kasih" in tasr_norm) and ("terima kasih" not in whisp_norm)
    has_repeat = has_consecutive_repeat(tasr_norm.split())
    whisp_has_repeat = has_consecutive_repeat(whisp_norm.split())

    if is_tk_halluc or not tasr_norm:
        if whisp_norm and not whisp_has_repeat:
            cer = levenshtein_chars(tasr_norm, whisp_norm) / max(1, len(whisp_norm))
            return whisper_text, "whisper_only_tasr_halluc", round(cer, 6)
        return None, "drop_empty_or_halluc", None

    if not whisp_norm:
        return None, "drop_empty_or_halluc", None

    cer = levenshtein_chars(tasr_norm, whisp_norm) / max(1, len(whisp_norm))
    cer_rounded = round(cer, 6)

    if cer <= agree_cer and not has_repeat:
        return tinyasr_text, "tinyasr_agree", cer_rounded
    if cer <= max_cer and not has_repeat:
        if len(tasr_norm.split()) >= len(whisp_norm.split()):
            return tinyasr_text, "tinyasr_longer", cer_rounded
        return whisper_text, "whisper_fallback", cer_rounded
    return None, "drop_disagree", cer_rounded


def load_manifest_rows(path: Path, max_clips: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_clips > 0 and len(rows) >= max_clips:
                break
    return rows


def load_raw_rows(path: Path) -> dict[str, dict[str, Any]]:
    by_path: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return by_path
    with path.open("r", encoding="utf-8") as fp:
        for lineno, line in enumerate(fp, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                print(
                    f"[warn] skipping corrupt line {lineno} in {path}",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            ap = row.get("audio_filepath")
            if isinstance(ap, str) and ap:
                by_path[ap] = row
    return by_path


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp_path.open("w", encoding="utf-8") as fp:
        fp.write(content)
    os.replace(tmp_path, path)


def run_chunk(
    chunk_idx: int,
    chunk_rows: list[dict[str, Any]],
    bench_bin: Path,
    model: Path,
    vad: Path,
    lang: str,
    threads_per_worker: int,
    beam: int,
) -> tuple[int, list[dict[str, Any]], float, float, float]:
    wav_paths = [str(r["audio_filepath"]) for r in chunk_rows]
    cmd = [
        str(bench_bin),
        str(model),
        str(vad),
        lang,
        str(threads_per_worker),
        str(beam),
        *wav_paths,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        err_tail = (proc.stderr or "").strip()[-800:]
        raise RuntimeError(
            f"bench_tinyasr chunk {chunk_idx} exited with code {proc.returncode}: {err_tail}"
        )

    parsed = parse_bench_stdout(proc.stdout)
    raw_rows: list[dict[str, Any]] = []
    chunk_dur = 0.0
    for row in chunk_rows:
        ap = str(row["audio_filepath"])
        dur = float(row.get("duration", 0.0) or 0.0)
        chunk_dur += dur
        raw_rows.append(
            {
                "audio_filepath": ap,
                "duration": dur,
                "whisper_text": str(row.get("text", "") or "").strip(),
                "tinyasr_text": parsed.get(ap, ""),
            }
        )

    compute_sec = 0.0
    audio_sec = 0.0
    match = _LOAD_RE.search(proc.stderr or "")
    if match:
        compute_sec = float(match.group(2))
        audio_sec = float(match.group(3))

    return chunk_idx, raw_rows, chunk_dur, compute_sec, audio_sec


def build_consensus_and_stats(
    out_raw: Path,
    out_consensus: Path,
    out_stats: Path | None,
    args: argparse.Namespace,
    run_meta: dict[str, Any],
) -> dict[str, Any]:
    raw_by_path = load_raw_rows(out_raw)
    counts: Counter[str] = Counter()
    consensus_lines: list[str] = []
    sample_diffs: list[dict[str, Any]] = []
    raw_audio_sec = 0.0
    kept_audio_sec = 0.0

    for row in raw_by_path.values():
        ap = str(row["audio_filepath"])
        dur = float(row.get("duration", 0.0) or 0.0)
        whisper_text = str(row.get("whisper_text", "") or "")
        tinyasr_text = str(row.get("tinyasr_text", "") or "")
        raw_audio_sec += dur

        chosen, label_source, cer = classify_consensus(
            whisper_text=whisper_text,
            tinyasr_text=tinyasr_text,
            agree_cer=args.agree_cer,
            max_cer=args.max_cer,
        )
        counts[label_source] += 1

        if len(sample_diffs) < 10 and normalize_text(whisper_text) != normalize_text(tinyasr_text):
            sample_diffs.append(
                {
                    "audio_filepath": ap,
                    "duration": dur,
                    "label_source": label_source,
                    "cer": cer,
                    "whisper_text": whisper_text,
                    "tinyasr_text": tinyasr_text,
                }
            )

        if chosen is not None:
            kept_audio_sec += dur
            consensus_lines.append(
                json.dumps(
                    {
                        "audio_filepath": ap,
                        "duration": dur,
                        "text": chosen,
                        "whisper_text": whisper_text,
                        "tinyasr_text": tinyasr_text,
                        "label_source": label_source,
                        "cer": cer,
                    },
                    ensure_ascii=False,
                )
            )

    consensus_content = ("\n".join(consensus_lines) + "\n") if consensus_lines else ""
    atomic_write_text(out_consensus, consensus_content)

    dropped_total = counts["drop_empty_or_halluc"] + counts["drop_disagree"]
    stats = {
        "raw_total": len(raw_by_path),
        "consensus_kept": len(consensus_lines),
        "dropped_total": dropped_total,
        "by_label_source": dict(sorted(counts.items())),
        "raw_audio_hours": round(raw_audio_sec / 3600.0, 4),
        "kept_audio_hours": round(kept_audio_sec / 3600.0, 4),
        **run_meta,
        "params": {
            "bench_bin": str(args.bench_bin),
            "model": str(args.model),
            "vad": str(args.vad),
            "lang": args.lang,
            "beam": args.beam,
            "workers": args.workers,
            "threads_per_worker": args.threads_per_worker,
            "chunk_size": args.chunk_size,
            "max_clips": args.max_clips,
            "agree_cer": args.agree_cer,
            "max_cer": args.max_cer,
        },
        "sample_diffs": sample_diffs,
    }
    if out_stats is not None:
        atomic_write_text(out_stats, json.dumps(stats, ensure_ascii=False, indent=2) + "\n")
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parallel TinyASR CPU pseudo-labeling with Whisper v3 Turbo consensus."
    )
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--out-raw", type=Path, required=True)
    parser.add_argument("--out-consensus", type=Path, required=True)
    parser.add_argument("--out-stats", type=Path, default=None)
    parser.add_argument("--bench-bin", type=Path, default=Path("/root/tinyasr-bench/bench_tinyasr"))
    parser.add_argument("--model", type=Path, default=Path("/root/tinyasr-bench/models/id-ms.tzf"))
    parser.add_argument("--vad", type=Path, default=Path("/root/tinyasr-bench/models/silero_vad.onnx"))
    parser.add_argument("--lang", type=str, default="id")
    parser.add_argument("--beam", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads-per-worker", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--max-clips", type=int, default=0)
    parser.add_argument("--agree-cer", type=float, default=0.25)
    parser.add_argument("--max-cer", type=float, default=0.45)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.workers < 1 or args.threads_per_worker < 1 or args.chunk_size < 1:
        print("workers, threads-per-worker, and chunk-size must be >= 1", file=sys.stderr)
        return 2

    input_rows = load_manifest_rows(args.input_manifest, args.max_clips)
    existing = load_raw_rows(args.out_raw)

    pending: list[dict[str, Any]] = []
    seen_pending: set[str] = set()
    skipped_existing = 0
    missing_wavs = 0

    for row in input_rows:
        ap = str(row.get("audio_filepath", "") or "")
        if not ap:
            missing_wavs += 1
            continue
        if ap in existing:
            skipped_existing += 1
            continue
        if ap in seen_pending:
            continue
        if not Path(ap).is_file():
            missing_wavs += 1
            continue
        seen_pending.add(ap)
        pending.append(row)

    args.out_raw.parent.mkdir(parents=True, exist_ok=True)
    if not args.out_raw.exists():
        args.out_raw.touch()

    chunks = [
        pending[i : i + args.chunk_size]
        for i in range(0, len(pending), args.chunk_size)
    ]

    print(
        f"[start] input={len(input_rows)} skipped_existing={skipped_existing} "
        f"missing_wavs={missing_wavs} pending={len(pending)} chunks={len(chunks)} "
        f"workers={args.workers} threads={args.threads_per_worker} beam={args.beam}",
        flush=True,
    )

    t0 = time.monotonic()
    clips_done = 0
    chunks_done = 0
    processed_audio_sec = 0.0
    bench_compute_sec = 0.0
    bench_audio_sec = 0.0

    if chunks:
        report_every = max(1, min(10, len(chunks) // 10 if len(chunks) >= 10 else 1))
        with args.out_raw.open("a", encoding="utf-8") as raw_fp:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = {
                    pool.submit(
                        run_chunk,
                        idx,
                        chunk,
                        args.bench_bin,
                        args.model,
                        args.vad,
                        args.lang,
                        args.threads_per_worker,
                        args.beam,
                    ): idx
                    for idx, chunk in enumerate(chunks)
                }
                for fut in as_completed(futures):
                    _, raw_rows, chunk_dur, c_sec, a_sec = fut.result()
                    for r in raw_rows:
                        raw_fp.write(json.dumps(r, ensure_ascii=False) + "\n")
                    raw_fp.flush()

                    clips_done += len(raw_rows)
                    chunks_done += 1
                    processed_audio_sec += chunk_dur
                    bench_compute_sec += c_sec
                    bench_audio_sec += a_sec

                    if chunks_done % report_every == 0 or chunks_done == len(chunks):
                        elapsed = max(1e-6, time.monotonic() - t0)
                        xrt = processed_audio_sec / elapsed
                        rate = clips_done / elapsed
                        remaining = len(pending) - clips_done
                        eta = remaining / rate if rate > 0 else 0.0
                        print(
                            f"[progress] chunks={chunks_done}/{len(chunks)} "
                            f"clips={clips_done}/{len(pending)} "
                            f"audio_h={processed_audio_sec / 3600.0:.3f} "
                            f"elapsed={elapsed:.1f}s xRT={xrt:.2f} ETA={eta:.1f}s",
                            flush=True,
                        )

    elapsed_sec = time.monotonic() - t0
    xrt_wall = (processed_audio_sec / elapsed_sec) if elapsed_sec > 0 and processed_audio_sec > 0 else 0.0
    xrt_compute = (bench_audio_sec / bench_compute_sec) if bench_compute_sec > 0 else 0.0

    run_meta = {
        "input_clips": len(input_rows),
        "skipped_existing": skipped_existing,
        "missing_wavs": missing_wavs,
        "pending_processed": clips_done,
        "chunks_run": chunks_done,
        "elapsed_sec": round(elapsed_sec, 3),
        "processed_audio_hours": round(processed_audio_sec / 3600.0, 4),
        "throughput_xrt": round(xrt_wall, 3),
        "bench_compute_sec": round(bench_compute_sec, 3),
        "bench_audio_sec": round(bench_audio_sec, 3),
        "bench_compute_xrt": round(xrt_compute, 3),
    }

    stats = build_consensus_and_stats(
        out_raw=args.out_raw,
        out_consensus=args.out_consensus,
        out_stats=args.out_stats,
        args=args,
        run_meta=run_meta,
    )
    print(
        f"[done] raw_total={stats['raw_total']} consensus_kept={stats['consensus_kept']} "
        f"dropped_total={stats['dropped_total']} chunks_run={stats['chunks_run']} "
        f"elapsed={stats['elapsed_sec']:.2f}s xRT={stats['throughput_xrt']:.2f} "
        f"by_source={stats['by_label_source']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
