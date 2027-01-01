#!/usr/bin/env python3
"""Pure-stdlib evaluator for short game commands & negative false triggers via tstt."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

DEFAULT_TSTT_BIN = Path("/root/tstt-beam/build/tstt")
DEFAULT_COMMANDS_FILE = Path("/mnt/e/test/arbo-tstt-id/data/game_commands_id_v1.txt")
DEFAULT_EVAL_DIR = Path("/root/arbo-tiny-game-work/manifests")
DEFAULT_BEAM_CONFIGS = "greedy,b8:1.5,b8:2.0,b8:2.5"

_APOS_TABLE = str.maketrans(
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
    }
)
_PUNCT_RE = re.compile(r"[^\w'\s]+", re.UNICODE)
_EDGE_APOS_RE = re.compile(r"(?:(?<=^)|(?<=\s))'+|'+(?=\s|$)")
_SPACE_RE = re.compile(r"\s+")
_RTF_RE = re.compile(r"audio\s+([0-9.]+)\s+s,\s+compute\s+([0-9.]+)\s+s")


GAME_WORD_ALIASES: dict[str, str] = {
    "ez": "es",
    "ev": "es",
}


@dataclass(frozen=True)
class BeamConfig:
    label: str
    beam: int
    bonus: float


@dataclass(frozen=True)
class Lexicon:
    phrases: tuple[str, ...]
    phrase_to_cat: dict[str, str]
    phrase_set: frozenset[str]
    single_words: frozenset[str]
    nospace_to_phrases: dict[str, tuple[str, ...]]
    by_word_count: dict[int, tuple[str, ...]]
    categories: tuple[str, ...]
    hotwords_csv: str


@dataclass(frozen=True)
class EvalSet:
    name: str
    manifest_name: str
    is_neg: bool = False
    optional: bool = False


EVAL_SETS: tuple[EvalSet, ...] = (
    EvalSet("clean", "eval_game_pos_news_clean.jsonl"),
    EvalSet("raw", "eval_game_pos_news_raw.jsonl"),
    EvalSet("noisy", "eval_game_pos_news_noisy.jsonl"),
    EvalSet("phonetic", "eval_game_pos_news_phonetic.jsonl", optional=True),
    EvalSet("neg", "eval_game_neg_news.jsonl", is_neg=True),
)


def normalize_game_text(text: str) -> str:
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", text).translate(_APOS_TABLE)
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if unicodedata.category(ch) != "Mn")
    s = s.lower().replace("_", " ")
    s = _PUNCT_RE.sub(" ", s)
    s = _EDGE_APOS_RE.sub(" ", s)
    return _SPACE_RE.sub(" ", s).strip()


def load_lexicon(path: Path) -> Lexicon:
    phrases: list[str] = []
    phrase_to_cat: dict[str, str] = {}
    categories: list[str] = []
    seen_cats: set[str] = set()
    nospace_map: dict[str, list[str]] = {}
    wcount_map: dict[int, list[str]] = {}
    for raw in path.read_text(encoding="utf-8").lstrip("\ufeff").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "|" not in line:
            raise ValueError(f"Expected category|phrase in lexicon, got {raw!r}")
        cat, phrase = line.split("|", 1)
        cat_clean = cat.strip()
        norm = normalize_game_text(phrase)
        if not cat_clean or not norm or norm in phrase_to_cat:
            continue
        phrases.append(norm)
        phrase_to_cat[norm] = cat_clean
        nospace_map.setdefault(norm.replace(" ", ""), []).append(norm)
        wcount_map.setdefault(len(norm.split()), []).append(norm)
        if cat_clean not in seen_cats:
            seen_cats.add(cat_clean)
            categories.append(cat_clean)
    single_words = frozenset(p for p in phrases if len(p.split()) == 1)
    return Lexicon(
        phrases=tuple(phrases),
        phrase_to_cat=phrase_to_cat,
        phrase_set=frozenset(phrases),
        single_words=single_words,
        nospace_to_phrases={k: tuple(v) for k, v in nospace_map.items()},
        by_word_count={k: tuple(v) for k, v in wcount_map.items()},
        categories=tuple(categories),
        hotwords_csv=",".join(phrases),
    )


def parse_model_specs(items: Sequence[str]) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"Model spec must be name=path, got {item!r}")
        name, path_s = item.split("=", 1)
        name = name.strip()
        path = Path(path_s.strip())
        if not name:
            raise ValueError(f"Empty model name in {item!r}")
        if not path.is_file():
            raise FileNotFoundError(f"Model file not found: {path}")
        out.append((name, path))
    return out


def parse_beam_configs(spec: str) -> list[BeamConfig]:
    configs: list[BeamConfig] = []
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok:
            continue
        if tok == "greedy":
            configs.append(BeamConfig("greedy", 1, 0.0))
            continue
        m = re.fullmatch(r"b(\d+)(?::([0-9]+(?:\.[0-9]+)?))?", tok)
        if not m:
            raise ValueError(f"Invalid beam config {tok!r}; expected 'greedy', 'b8', or 'b8:2.0'")
        beam = int(m.group(1))
        bonus = float(m.group(2)) if m.group(2) is not None else 0.0
        if beam < 1:
            raise ValueError(f"Beam width must be >= 1 in {tok!r}")
        configs.append(BeamConfig(tok, beam, bonus))
    if not configs:
        raise ValueError("No valid beam configs provided")
    return configs


def load_manifest(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8").lstrip("\ufeff").strip()
    if not raw:
        return []
    items = json.loads(raw) if raw[0] == "[" else [json.loads(line) for line in raw.splitlines() if line.strip()]
    return [dict(item) for item in items]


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


def _run_tstt(
    tstt_bin: Path,
    model_path: Path,
    rows: Sequence[dict[str, Any]],
    *,
    threads: int,
    beam_cfg: BeamConfig,
    hotwords_csv: str,
) -> tuple[list[str], dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="tstt_game_eval_") as tmp:
        tsv = Path(tmp) / "list.tsv"
        with open(tsv, "w", encoding="utf-8") as fh:
            for idx, row in enumerate(rows):
                fh.write(f"{idx}\t{row['audio_filepath']}\n")

        cmd = [str(tstt_bin), "-m", str(model_path), "-t", str(threads)]
        if beam_cfg.beam > 1:
            cmd.extend(["--beam", str(beam_cfg.beam)])
        if beam_cfg.bonus > 0.0:
            if beam_cfg.beam <= 1:
                raise ValueError(f"Hotword bonus requires beam > 1, got {beam_cfg.label!r}")
            cmd.extend(["--hotwords", hotwords_csv, "--hotword-bonus", str(beam_cfg.bonus)])
        cmd.extend(["-l", str(tsv)])

        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        wall_s = time.perf_counter() - t0

    # tstt -l expects id<TAB>path and emits id<TAB>transcript lines on stdout.
    out_by_idx: dict[int, str] = {}
    for line in proc.stdout.splitlines():
        if "\t" not in line:
            continue
        idx_s, text = line.split("\t", 1)
        if idx_s.isdigit():
            out_by_idx[int(idx_s)] = text
    hyps = [out_by_idx.get(i, "") for i in range(len(rows))]

    m_rtf = _RTF_RE.search(proc.stderr)
    if m_rtf:
        audio_s = float(m_rtf.group(1))
        compute_s = float(m_rtf.group(2))
    else:
        audio_s = sum(float(r.get("duration") or 0.0) for r in rows)
        compute_s = wall_s
    rtf = (compute_s / audio_s) if audio_s > 0 else 0.0
    timing = {
        "clips": len(rows),
        "audio_sec": round(audio_s, 3),
        "compute_sec": round(compute_s, 4),
        "rtf": round(rtf, 5),
        "realtime_x": round(1.0 / rtf, 1) if rtf > 0 else 0.0,
        "avg_ms_per_clip": round((compute_s * 1000.0) / len(rows), 2) if rows else 0.0,
    }
    return hyps, timing


def _token_fuzzy1_eq(h_tok: str, c_tok: str) -> bool:
    if h_tok == c_tok or GAME_WORD_ALIASES.get(h_tok) == c_tok:
        return True
    if len(h_tok) >= 4 and len(c_tok) >= 4:
        return _levenshtein(list(h_tok), list(c_tok)) <= 1
    return False


def fuzzy1_resolve(hyp_norm: str, lexicon: Lexicon) -> str | None:
    if not hyp_norm:
        return None
    if hyp_norm in lexicon.phrase_set:
        return hyp_norm
    nospace_hits = lexicon.nospace_to_phrases.get(hyp_norm.replace(" ", ""))
    if nospace_hits:
        return nospace_hits[0] if len(nospace_hits) == 1 else None
    h_words = hyp_norm.split()
    cands = lexicon.by_word_count.get(len(h_words))
    if not cands:
        return None
    best_dist = 10**9
    best_cmd: str | None = None
    tied = False
    for cand in cands:
        c_words = cand.split()
        if all(_token_fuzzy1_eq(hw, cw) for hw, cw in zip(h_words, c_words)):
            dist = _levenshtein(list(hyp_norm), list(cand))
            if dist < best_dist:
                best_dist = dist
                best_cmd = cand
                tied = False
            elif dist == best_dist:
                tied = True
    return None if tied else best_cmd


def _score_positive(
    rows: Sequence[dict[str, Any]],
    hyps_raw: Sequence[str],
    lexicon: Lexicon,
    max_fails: int,
) -> dict[str, Any]:
    exact_hits = 0
    fuzzy1_hits = 0
    one_w_hits = 0
    one_w_total = 0
    word_edits = 0
    word_total = 0
    char_edits = 0
    char_total = 0
    cat_stats: dict[str, list[int]] = {c: [0, 0] for c in lexicon.categories}
    fails: list[dict[str, str]] = []

    for row, hyp_raw in zip(rows, hyps_raw):
        ref = normalize_game_text(str(row.get("text") or ""))
        hyp = normalize_game_text(hyp_raw)
        cat = str(row.get("category") or lexicon.phrase_to_cat.get(ref, "other"))
        if cat not in cat_stats:
            cat_stats[cat] = [0, 0]
        cat_stats[cat][1] += 1

        ok = ref == hyp
        if ok:
            exact_hits += 1
            fuzzy1_hits += 1
            cat_stats[cat][0] += 1
        else:
            if fuzzy1_resolve(hyp, lexicon) == ref:
                fuzzy1_hits += 1
            if len(fails) < max_fails:
                fails.append({"category": cat, "ref": ref, "hyp": hyp, "raw_hyp": hyp_raw})

        r_words = ref.split()
        h_words = hyp.split()
        if len(r_words) == 1:
            one_w_total += 1
            if ok:
                one_w_hits += 1

        word_edits += _levenshtein(r_words, h_words)
        word_total += len(r_words)
        char_edits += _levenshtein(list(ref), list(hyp))
        char_total += len(ref)

    n = len(rows)
    per_cat = {
        cat: {
            "hits": hits,
            "total": total,
            "exact_pct": round((100.0 * hits / total) if total else 0.0, 2),
        }
        for cat, (hits, total) in cat_stats.items()
        if total > 0
    }
    return {
        "clips": n,
        "exact_hits": exact_hits,
        "exact_pct": round((100.0 * exact_hits / n) if n else 0.0, 2),
        "fuzzy1_hits": fuzzy1_hits,
        "fuzzy1_pct": round((100.0 * fuzzy1_hits / n) if n else 0.0, 2),
        "one_word_hits": one_w_hits,
        "one_word_total": one_w_total,
        "one_word_exact_pct": round((100.0 * one_w_hits / one_w_total) if one_w_total else 0.0, 2),
        "wer_pct": round((100.0 * word_edits / word_total) if word_total else 0.0, 2),
        "cer_pct": round((100.0 * char_edits / char_total) if char_total else 0.0, 2),
        "per_category": per_cat,
        "failures": fails,
    }


def _score_negative(
    rows: Sequence[dict[str, Any]],
    hyps_raw: Sequence[str],
    lexicon: Lexicon,
    max_fails: int,
) -> dict[str, Any]:
    exact_fps: list[dict[str, str]] = []
    word_fps: list[dict[str, Any]] = []
    fuzzy1_fps: list[dict[str, str]] = []
    exact_fp_count = 0
    word_fp_count = 0
    fuzzy1_fp_count = 0

    for row, hyp_raw in zip(rows, hyps_raw):
        ref = normalize_game_text(str(row.get("text") or ""))
        hyp = normalize_game_text(hyp_raw)
        if hyp in lexicon.phrase_set:
            exact_fp_count += 1
            if len(exact_fps) < max_fails:
                exact_fps.append({"ref": ref, "hyp": hyp})
        matched_words = sorted({w for w in hyp.split() if w in lexicon.single_words})
        if matched_words:
            word_fp_count += 1
            if len(word_fps) < max_fails:
                word_fps.append({"ref": ref, "hyp": hyp, "matched": matched_words})
        resolved = fuzzy1_resolve(hyp, lexicon)
        if resolved is not None:
            fuzzy1_fp_count += 1
            if len(fuzzy1_fps) < max_fails:
                fuzzy1_fps.append({"ref": ref, "hyp": hyp, "matched": resolved})

    n = len(rows)
    return {
        "clips": n,
        "exact_fp": exact_fp_count,
        "exact_fp_pct": round((100.0 * exact_fp_count / n) if n else 0.0, 2),
        "word_fp": word_fp_count,
        "word_fp_pct": round((100.0 * word_fp_count / n) if n else 0.0, 2),
        "fuzzy1_fp": fuzzy1_fp_count,
        "fuzzy1_fp_pct": round((100.0 * fuzzy1_fp_count / n) if n else 0.0, 2),
        "sample_exact_fps": exact_fps,
        "sample_word_fps": word_fps,
        "sample_fuzzy1_fps": fuzzy1_fps,
    }


def _print_report(results: Sequence[dict[str, Any]], max_fails: int) -> None:
    has_phon = any("phonetic" in r["sets"] for r in results)
    phon_hdr = f" {'PHON%':>6}" if has_phon else ""
    header = (
        f"{'MODEL':<22} {'CFG':<8} {'CLEAN%':>7} {'FUZ%':>6} {'1W%':>6} {'RAW%':>6} {'NOISY%':>7}"
        f"{phon_hdr} {'WER/CER':>10} {'NEG ex/wd/fz':>13} {'RTF':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        s = r["sets"]
        cln = s.get("clean", {})
        raw = s.get("raw", {})
        nsy = s.get("noisy", {})
        phn = s.get("phonetic", {})
        neg = s.get("neg", {})
        wer_cer = f"{cln.get('wer_pct', 0.0):.1f}/{cln.get('cer_pct', 0.0):.1f}" if cln else "n/a"
        neg_s = (
            f"{neg.get('exact_fp', 0)}/{neg.get('word_fp', 0)}/{neg.get('fuzzy1_fp', 0)}"
            if neg
            else "n/a"
        )
        rtf = cln.get("timing", {}).get("rtf", 0.0) if cln else 0.0
        phon_col = f" {phn.get('exact_pct', 0.0):5.1f}%" if has_phon else ""
        print(
            f"{r['model']:<22} {r['config']:<8} {cln.get('exact_pct', 0.0):6.2f}% "
            f"{cln.get('fuzzy1_pct', 0.0):5.1f}% {cln.get('one_word_exact_pct', 0.0):5.1f}% "
            f"{raw.get('exact_pct', 0.0):5.1f}% {nsy.get('exact_pct', 0.0):6.2f}%"
            f"{phon_col} {wer_cer:>10} {neg_s:>13} {rtf:8.5f}"
        )
    print(
        "\nNote: CLEAN%/1W%/RAW%/NOISY%/PHON% are strict exact match. "
        "FUZ% and NEG ../fz are app-layer fuzzy-1 (space-strip, ez/ev->es, len>=4 edit<=1, unique min-dist)."
    )

    best = max(
        results,
        key=lambda r: (
            r["sets"].get("clean", {}).get("exact_pct", -1.0),
            -r["sets"].get("clean", {}).get("cer_pct", 999.0),
        ),
    )
    cln_best = best["sets"].get("clean")
    if cln_best and cln_best.get("per_category"):
        print(f"\n=== Per-category exact% (best: {best['model']} [{best['config']}], clean) ===")
        for cat, info in cln_best["per_category"].items():
            print(f"  {cat:<14} {info['hits']:3d}/{info['total']:3d}  {info['exact_pct']:6.2f}%")

    if max_fails > 0 and cln_best and cln_best.get("failures"):
        print(f"\n=== Sample failures (best: {best['model']} [{best['config']}], clean) ===")
        for f in cln_best["failures"][:max_fails]:
            print(f"  [{f['category']}] {f['ref']!r} -> {f['hyp']!r}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate .tstt models on short Indonesian+English game commands.")
    p.add_argument("--models", nargs="+", required=True, help="One or more name=path .tstt specs.")
    p.add_argument("--out", type=Path, required=True, help="Output JSON report path.")
    p.add_argument("--beam-configs", type=str, default=DEFAULT_BEAM_CONFIGS)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--commands-file", type=Path, default=DEFAULT_COMMANDS_FILE)
    p.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    p.add_argument("--max-fails", type=int, default=15)
    p.add_argument("--tstt-bin", type=Path, default=DEFAULT_TSTT_BIN)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.tstt_bin.is_file():
        raise FileNotFoundError(f"tstt binary not found: {args.tstt_bin}")
    model_specs = parse_model_specs(args.models)
    beam_configs = parse_beam_configs(args.beam_configs)
    lexicon = load_lexicon(args.commands_file)

    loaded_sets: list[tuple[EvalSet, list[dict[str, Any]]]] = []
    for es in EVAL_SETS:
        m_path = args.eval_dir / es.manifest_name
        if not m_path.is_file():
            if es.optional:
                continue
            raise FileNotFoundError(f"Eval manifest not found: {m_path}")
        loaded_sets.append((es, load_manifest(m_path)))

    results: list[dict[str, Any]] = []
    for model_name, model_path in model_specs:
        for bcfg in beam_configs:
            set_scores: dict[str, Any] = {}
            for es, rows in loaded_sets:
                if not rows:
                    continue
                hyps, timing = _run_tstt(
                    args.tstt_bin,
                    model_path,
                    rows,
                    threads=args.threads,
                    beam_cfg=bcfg,
                    hotwords_csv=lexicon.hotwords_csv,
                )
                scored = (
                    _score_negative(rows, hyps, lexicon, args.max_fails)
                    if es.is_neg
                    else _score_positive(rows, hyps, lexicon, args.max_fails)
                )
                scored["timing"] = timing
                set_scores[es.name] = scored
            results.append(
                {
                    "model": model_name,
                    "model_path": str(model_path),
                    "config": bcfg.label,
                    "beam": bcfg.beam,
                    "hotword_bonus": bcfg.bonus,
                    "sets": set_scores,
                }
            )

    report = {
        "commands_file": str(args.commands_file),
        "lexicon_phrases": len(lexicon.phrases),
        "lexicon_single_words": len(lexicon.single_words),
        "eval_dir": str(args.eval_dir),
        "threads": args.threads,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _print_report(results, args.max_fails)
    print(f"\n[report] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
