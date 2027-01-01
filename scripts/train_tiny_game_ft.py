#!/usr/bin/env python3
"""Fine-tune arbo-tstt-id-tiny-v0.3.1 (13M Conformer-CTC) on short game commands with real replay."""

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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

TARGET_SR = 16000
DEFAULT_INIT_EXT_DIR = Path("/root/arbo-tiny-v3-soup-sweep/ext_soup_50_gs50")
DEFAULT_WORK_DIR = Path("/root/arbo-tiny-game-work")
DEFAULT_VAL_ID_MANIFEST = Path("/root/arbo-tiny-v3-work/manifests/val_id_manifest.json")
DEFAULT_GS2_MANIFEST = Path("/root/arbo-tiny-v3-work/manifests/gs2_id_whisper_v3_turbo_punct.jsonl")
DEFAULT_CV11_MANIFEST = Path("/root/arbo-tiny-v3-work/manifests/cv11_id_train.jsonl")
DEFAULT_YODAS3_MANIFEST = Path("/root/yodas3-probe/manifests/yodas3_pure_tiny_noleak.jsonl")
DEFAULT_FLEURS_MANIFEST = Path("/root/arbo-tiny-v3-work/manifests/fleurs_id_train.jsonl")
DEFAULT_TSTT_REPO = Path("/root/tstt-src")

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
_GAME_PUNCT_RE = re.compile(r"[^\w'\s]+", re.UNICODE)
_ID_ALLOWED_RE = re.compile(r"[^a-z0-9'\s]+")
_EDGE_APOS_RE = re.compile(r"(?:(?<=^)|(?<=\s))'+|'+(?=\s|$)")
_SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class Sample:
    audio_filepath: str
    duration: float
    text: str
    source: str


def _fold_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", text).translate(_APOS_TABLE)
    return "".join(ch for ch in unicodedata.normalize("NFKD", s) if unicodedata.category(ch) != "Mn").lower()


def normalize_game_text(text: str) -> str:
    if not text:
        return ""
    s = _GAME_PUNCT_RE.sub(" ", _fold_text(text).replace("_", " "))
    return _SPACE_RE.sub(" ", _EDGE_APOS_RE.sub(" ", s)).strip()


def normalize_id_text(text: str) -> str:
    if not text:
        return ""
    s = _ID_ALLOWED_RE.sub(" ", _fold_text(text))
    return _SPACE_RE.sub(" ", _EDGE_APOS_RE.sub(" ", s)).strip()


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


def compute_wer_cer(refs: Sequence[str], hyps: Sequence[str]) -> dict[str, float]:
    w_edits = w_total = c_edits = c_total = 0
    for ref, hyp in zip(refs, hyps):
        rw, hw = ref.split(), hyp.split()
        w_edits += _levenshtein(rw, hw)
        w_total += len(rw)
        c_edits += _levenshtein(list(ref), list(hyp))
        c_total += len(ref)
    return {
        "wer": (w_edits / w_total) if w_total else 0.0,
        "cer": (c_edits / c_total) if c_total else 0.0,
    }


def ctc_greedy_collapse(ids: Sequence[int], blank_id: int) -> list[int]:
    out: list[int] = []
    prev = -1
    for tok in ids:
        if tok != blank_id and tok != prev:
            out.append(tok)
        prev = tok
    return out


def read_manifest(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    items = json.loads(raw) if raw[0] == "[" else [json.loads(l) for l in raw.splitlines() if l.strip()]
    return [dict(item) for item in items]


def _rows_to_samples(rows: Sequence[dict[str, Any]], source: str, *, clean_lower: bool) -> list[Sample]:
    out: list[Sample] = []
    for r in rows:
        fp = str(r.get("audio_filepath") or r.get("path") or "")
        text = str(r.get("text") or "").strip()
        if clean_lower:
            text = normalize_game_text(text)
        dur = float(r.get("duration") if r.get("duration") is not None else r.get("dur", 0.0))
        if fp and text:
            out.append(Sample(fp, dur, text, source))
    return out


def load_commands_file(path: Path) -> set[str]:
    phrases: set[str] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        phrase = line.split("|", 1)[1] if "|" in line else line
        norm = normalize_game_text(phrase)
        if norm:
            phrases.add(norm)
    return phrases


def _load_mswc_train(path: Path, *, aug: bool) -> tuple[list[Sample], list[Sample]]:
    pos: list[Sample] = []
    neg: list[Sample] = []
    pad_dur = 0.25 if aug else 0.0
    for r in read_manifest(path):
        fp = str(r.get("audio_filepath") or r.get("path") or "")
        text = normalize_game_text(str(r.get("text") or ""))
        if not fp or not text or not os.path.isfile(fp):
            continue
        dur = float(r.get("duration") if r.get("duration") is not None else r.get("dur", 0.0)) + pad_dur
        if str(r.get("category") or "").strip():
            pos.append(Sample(fp, dur, text, "mswc_pos"))
        else:
            neg.append(Sample(fp, dur, text, "mswc_neg"))
    return pos, neg


def _collision_extras(
    rows: Sequence[Sample],
    target_words: set[str],
    upsample: int,
) -> tuple[list[Sample], set[str]]:
    if not target_words or upsample <= 0:
        return [], set()
    matched = [s for s in rows if s.text in target_words]
    return matched * upsample, {s.text for s in matched}


def build_train_samples(args: argparse.Namespace) -> tuple[list[Sample], dict[str, int]]:
    rng = random.Random(args.seed)
    manifest_dir = args.work_dir / "manifests"
    game_pos_path = args.game_pos_manifest or (manifest_dir / "train_game_pos.jsonl")
    game_neg_path = args.game_neg_manifest or (manifest_dir / "train_game_neg.jsonl")
    game_pos = _rows_to_samples(read_manifest(game_pos_path), "game_pos", clean_lower=True)
    game_neg = _rows_to_samples(read_manifest(game_neg_path), "game_neg", clean_lower=True)

    samples: list[Sample] = []
    stats: dict[str, int] = {}

    samples.extend(game_pos * args.game_upsample)
    stats["game_pos"] = len(game_pos) * args.game_upsample
    samples.extend(game_neg * args.neg_upsample)
    stats["game_neg"] = len(game_neg) * args.neg_upsample

    collision_words = {
        w for w in (normalize_game_text(tok) for tok in args.collision_words.split(",")) if w
    }
    if collision_words and args.collision_upsample > 0:
        pos_extra, pos_uniq = _collision_extras(game_pos, collision_words, args.collision_upsample)
        neg_extra, neg_uniq = _collision_extras(game_neg, collision_words, args.collision_upsample)
        samples.extend(pos_extra)
        samples.extend(neg_extra)
        stats["collision_pos_extra"] = len(pos_extra)
        stats["collision_neg_extra"] = len(neg_extra)
        print(
            f"[collision] targets={len(collision_words)} "
            f"pos_unique={len(pos_uniq)} pos_extra={len(pos_extra)} "
            f"neg_unique={len(neg_uniq)} neg_extra={len(neg_extra)}",
            flush=True,
        )

    if args.mswc_train_manifest is not None:
        if not args.mswc_train_manifest.is_file():
            raise FileNotFoundError(f"MSWC train manifest not found: {args.mswc_train_manifest}")
        mswc_pos, mswc_neg = _load_mswc_train(args.mswc_train_manifest, aug=args.mswc_aug)
        pos_factor = args.mswc_pos_upsample if args.mswc_pos_upsample > 0 else 1
        mswc_pos_out = mswc_pos * pos_factor
        rng.shuffle(mswc_neg)
        mswc_neg_out = mswc_neg[: args.mswc_neg_cap] if args.mswc_neg_cap > 0 else mswc_neg
        samples.extend(mswc_pos_out)
        samples.extend(mswc_neg_out)
        stats["mswc_pos"] = len(mswc_pos_out)
        stats["mswc_neg"] = len(mswc_neg_out)

    replay_specs = (
        ("gs2", args.gs2_manifest, args.replay_gs2),
        ("cv11", args.cv11_manifest, args.replay_cv11),
        ("yodas3", args.yodas3_manifest, args.replay_yodas3),
        ("fleurs", args.fleurs_manifest, args.replay_fleurs),
    )
    for name, path, max_n in replay_specs:
        if max_n <= 0:
            stats[name] = 0
            continue
        if not path.is_file():
            raise FileNotFoundError(f"Replay manifest not found: {path}")
        pool = [
            s
            for s in _rows_to_samples(read_manifest(path), name, clean_lower=False)
            if args.min_replay_dur <= s.duration <= args.max_replay_dur and os.path.isfile(s.audio_filepath)
        ]
        rng.shuffle(pool)
        picked = pool[:max_n]
        samples.extend(picked)
        stats[name] = len(picked)

    return samples, stats


def restore_from_ext_dir(ext_dir: Path, model_cls: Any, init_nemo_path: Path) -> Any:
    if not (ext_dir / "model_config.yaml").is_file() or not (ext_dir / "model_weights.ckpt").is_file():
        raise FileNotFoundError(f"Expected model_config.yaml and model_weights.ckpt in {ext_dir}")
    # NeMo reads artifact files from the restored .nemo path during later save_to() calls.
    init_nemo_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(init_nemo_path, "w") as tar:
        for item in sorted(ext_dir.iterdir()):
            if item.is_file():
                tar.add(item, arcname=item.name)
    return model_cls.restore_from(str(init_nemo_path), map_location="cpu")


def log_unk_audit(samples: Sequence[Sample], tokenizer: Any) -> None:
    unk_id = getattr(tokenizer, "unk_id", 0)
    for src in ("game_pos", "game_neg", "mswc_pos", "mswc_neg"):
        seen: set[str] = set()
        unk_tokens = 0
        affected: list[str] = []
        for s in samples:
            if s.source != src or s.text in seen:
                continue
            seen.add(s.text)
            ids = tokenizer.text_to_ids(s.text)
            cnt = sum(1 for t in ids if t == unk_id)
            if cnt > 0:
                unk_tokens += cnt
                if len(affected) < 10:
                    affected.append(s.text)
        if not seen and src.startswith("mswc_"):
            continue
        print(
            f"[unk-audit] {src}: unique={len(seen)} unk_tokens={unk_tokens} "
            f"affected_examples={affected}",
            flush=True,
        )


def _extract_ctc_logits(ctc_module: Any, encoded: Any) -> Any:
    layers = getattr(ctc_module, "decoder_layers", None)
    if layers is not None:
        return layers(encoded).transpose(1, 2).float()
    return ctc_module(encoder_output=encoded).float()


def _make_loader(
    samples: Sequence[Sample],
    tokenizer: Any,
    *,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    shuffle_buckets: bool,
    seed: int,
    is_val: bool = False,
    mswc_aug: bool = False,
) -> tuple[Any, Any]:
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
            if not is_val and mswc_aug and s.source in ("mswc_pos", "mswc_neg"):
                np_rng = np.random.default_rng()
                gain = float(np_rng.uniform(0.65, 1.30))
                mono = mono * gain
                rms = float(np.sqrt(np.mean(mono * mono)))
                pad_l = int(np_rng.uniform(0.0, 0.25) * TARGET_SR)
                pad_r = int(np_rng.uniform(0.0, 0.25) * TARGET_SR)
                if pad_l or pad_r:
                    mono = np.pad(mono, (pad_l, pad_r), mode="constant")
                if rms > 1e-6 and float(np_rng.random()) < 0.35:
                    snr_db = float(np_rng.uniform(10.0, 24.0))
                    noise_std = rms / (10.0 ** (snr_db / 20.0))
                    mono = mono + np_rng.normal(0.0, noise_std, size=mono.shape).astype(np.float32)
                mono = np.clip(mono, -1.0, 1.0).astype(np.float32, copy=False)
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


def _decode_loader(model: Any, loader: Any, *, device: Any, blank_id: int, amp_enabled: bool) -> tuple[list[str], list[str]]:
    import torch

    refs: list[str] = []
    hyps: list[str] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            if batch["empty"]:
                continue
            wavs = batch["wavs"].to(device, non_blocking=True)
            wav_lens = batch["wav_lens"].to(device, non_blocking=True)
            mel, mel_len = model.preprocessor(input_signal=wavs, length=wav_lens)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                enc, enc_len = model.encoder(audio_signal=mel, length=mel_len)
                logits = _extract_ctc_logits(model.decoder, enc)
            pred_ids = logits.argmax(dim=-1).cpu().tolist()
            lens = enc_len.cpu().tolist()
            for row_ids, t_len, ref_raw in zip(pred_ids, lens, batch["texts"]):
                hyp_raw = model.tokenizer.ids_to_text(ctc_greedy_collapse(row_ids[:t_len], blank_id))
                refs.append(ref_raw)
                hyps.append(hyp_raw)
    model.train()
    return refs, hyps


def evaluate_both(
    model: Any,
    game_loader: Any,
    id_loader: Any,
    *,
    device: Any,
    blank_id: int,
    amp_enabled: bool,
    mswc_pos_loader: Any = None,
    mswc_neg_loader: Any = None,
    cmd_phrase_set: set[str] | None = None,
) -> dict[str, Any]:
    g_refs_raw, g_hyps_raw = _decode_loader(model, game_loader, device=device, blank_id=blank_id, amp_enabled=amp_enabled)
    g_refs = [normalize_game_text(r) for r in g_refs_raw]
    g_hyps = [normalize_game_text(h) for h in g_hyps_raw]
    g_exact = sum(1 for r, h in zip(g_refs, g_hyps) if r == h)
    g_1w_tot = sum(1 for r in g_refs if len(r.split()) == 1)
    g_1w_hit = sum(1 for r, h in zip(g_refs, g_hyps) if len(r.split()) == 1 and r == h)
    g_wc = compute_wer_cer(g_refs, g_hyps)

    id_refs_raw, id_hyps_raw = _decode_loader(model, id_loader, device=device, blank_id=blank_id, amp_enabled=amp_enabled)
    id_refs = [normalize_id_text(r) for r in id_refs_raw]
    id_hyps = [normalize_id_text(h) for h in id_hyps_raw]
    id_wc = compute_wer_cer(id_refs, id_hyps)

    result: dict[str, Any] = {
        "game_clean": {
            "clips": len(g_refs),
            "exact_pct": round((100.0 * g_exact / len(g_refs)) if g_refs else 0.0, 2),
            "one_word_pct": round((100.0 * g_1w_hit / g_1w_tot) if g_1w_tot else 0.0, 2),
            "wer": round(g_wc["wer"], 5),
            "cer": round(g_wc["cer"], 5),
        },
        "id291": {
            "clips": len(id_refs),
            "norm_wer": round(id_wc["wer"], 5),
            "norm_cer": round(id_wc["cer"], 5),
        },
    }

    if mswc_pos_loader is not None:
        mp_refs_raw, mp_hyps_raw = _decode_loader(
            model, mswc_pos_loader, device=device, blank_id=blank_id, amp_enabled=amp_enabled
        )
        mp_refs = [normalize_game_text(r) for r in mp_refs_raw]
        mp_hyps = [normalize_game_text(h) for h in mp_hyps_raw]
        mp_exact = sum(1 for r, h in zip(mp_refs, mp_hyps) if r == h)
        mp_wc = compute_wer_cer(mp_refs, mp_hyps)
        result["mswc_pos"] = {
            "clips": len(mp_refs),
            "exact_pct": round((100.0 * mp_exact / len(mp_refs)) if mp_refs else 0.0, 2),
            "wer": round(mp_wc["wer"], 5),
            "cer": round(mp_wc["cer"], 5),
        }

    if mswc_neg_loader is not None:
        mn_refs_raw, mn_hyps_raw = _decode_loader(
            model, mswc_neg_loader, device=device, blank_id=blank_id, amp_enabled=amp_enabled
        )
        mn_refs = [normalize_game_text(r) for r in mn_refs_raw]
        mn_hyps = [normalize_game_text(h) for h in mn_hyps_raw]
        mn_exact = sum(1 for r, h in zip(mn_refs, mn_hyps) if r == h)
        fp_set = cmd_phrase_set or set()
        fp_count = sum(1 for h in mn_hyps if h in fp_set)
        mn_wc = compute_wer_cer(mn_refs, mn_hyps)
        result["mswc_neg"] = {
            "clips": len(mn_refs),
            "exact_pct": round((100.0 * mn_exact / len(mn_refs)) if mn_refs else 0.0, 2),
            "fp_count": fp_count,
            "fp_pct": round((100.0 * fp_count / len(mn_hyps)) if mn_hyps else 0.0, 2),
            "cer": round(mn_wc["cer"], 5),
        }

    return result


def _selection_key(metrics: dict[str, Any], select_by: str) -> tuple[float, float, float]:
    g_exact = metrics["game_clean"]["exact_pct"]
    g_cer = metrics["game_clean"]["cer"]
    id_wer = metrics["id291"]["norm_wer"]
    if select_by == "game" or "mswc_pos" not in metrics:
        return (g_exact, -g_cer, -id_wer)
    m_pos = metrics["mswc_pos"]["exact_pct"]
    m_fp = metrics.get("mswc_neg", {}).get("fp_pct", 0.0)
    if select_by == "balanced":
        return (0.55 * m_pos + 0.45 * g_exact - 2.0 * m_fp, -id_wer, -g_cer)
    return (m_pos - 2.5 * m_fp, g_exact, -id_wer)


def _fmt_metrics(metrics: dict[str, Any]) -> str:
    g = metrics["game_clean"]
    i = metrics["id291"]
    parts = [
        f"game_exact={g['exact_pct']:.2f}%",
        f"1w={g['one_word_pct']:.2f}%",
        f"game_wer/cer={g['wer']*100:.2f}/{g['cer']*100:.2f}%",
    ]
    if "mswc_pos" in metrics:
        parts.append(f"mswc_pos={metrics['mswc_pos']['exact_pct']:.2f}%")
    if "mswc_neg" in metrics:
        mn = metrics["mswc_neg"]
        parts.append(f"mswc_neg_fp={mn['fp_pct']:.2f}%({mn['fp_count']}/{mn['clips']})")
    parts.append(f"id291={i['norm_wer']*100:.2f}/{i['norm_cer']*100:.2f}%")
    return " ".join(parts)


def _safe_extract_tar(tar: tarfile.TarFile, dest: Path) -> None:
    root = dest.resolve()
    for member in tar.getmembers():
        target = (root / member.name).resolve()
        if not target.is_relative_to(root):
            raise RuntimeError(f"Blocked unsafe tar member: {member.name!r}")
    tar.extractall(root)


def export_tstt_variants(nemo_path: Path, out_dir: Path, tstt_repo: Path, prefix: str) -> dict[str, Any]:
    convert_py = tstt_repo / "tools" / "convert.py"
    add_rowsums_py = tstt_repo / "tools" / "add_rowsums.py"
    if not convert_py.is_file():
        raise FileNotFoundError(f"convert.py not found: {convert_py}")
    out_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="tiny_game_ext_") as tmp:
        ext_dir = Path(tmp)
        with tarfile.open(nemo_path, "r:*") as tar:
            _safe_extract_tar(tar, ext_dir)

        q8 = out_dir / f"{prefix}.q8.tstt"
        subprocess.run([sys.executable, str(convert_py), str(ext_dir), str(q8), "--quant", "q8", "--fold-ln"], check=True)
        exported["q8"] = str(q8)
        exported["q8_bytes"] = q8.stat().st_size

        if add_rowsums_py.is_file():
            q8rs = out_dir / f"{prefix}.q8rs.tstt"
            subprocess.run([sys.executable, str(add_rowsums_py), str(q8), str(q8rs)], check=True)
            exported["q8rs"] = str(q8rs)
            exported["q8rs_bytes"] = q8rs.stat().st_size

        q4 = out_dir / f"{prefix}.q4.tstt"
        subprocess.run(
            [sys.executable, str(convert_py), str(ext_dir), str(q4), "--quant", "q4", "--group", "16", "--fold-ln"],
            check=True,
        )
        exported["q4"] = str(q4)
        exported["q4_bytes"] = q4.stat().st_size
    return exported


def parse_soup_alphas(spec: str) -> list[float]:
    alphas: list[float] = []
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok:
            continue
        val = float(tok)
        if not (0.0 < val <= 1.0):
            raise ValueError(f"Soup alpha must be in (0, 1], got {val}")
        alphas.append(val)
    return alphas


def _blend_state_dict(base_sd: dict[str, Any], best_sd: dict[str, Any], alpha: float) -> dict[str, Any]:
    blended: dict[str, Any] = {}
    for k, best_t in best_sd.items():
        base_t = base_sd[k]
        if best_t.is_floating_point():
            blended[k] = (alpha * best_t.float() + (1.0 - alpha) * base_t.float()).to(best_t.dtype)
        else:
            blended[k] = best_t.clone()
    return blended


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune arbo-tstt-id-tiny-v0.3.1 on short game commands.")
    p.add_argument("--init-ext-dir", type=Path, default=DEFAULT_INIT_EXT_DIR)
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--game-pos-manifest", type=Path, default=None)
    p.add_argument("--game-neg-manifest", type=Path, default=None)
    p.add_argument("--eval-game-clean", type=Path, default=None)
    p.add_argument("--mswc-train-manifest", type=Path, default=None)
    p.add_argument("--mswc-pos-upsample", type=int, default=0)
    p.add_argument("--mswc-neg-cap", type=int, default=0)
    p.add_argument("--mswc-aug", action="store_true")
    p.add_argument("--collision-words", type=str, default="")
    p.add_argument("--collision-upsample", type=int, default=0)
    p.add_argument("--val-mswc-pos", type=Path, default=None)
    p.add_argument("--val-mswc-neg", type=Path, default=None)
    p.add_argument("--commands-file", type=Path, default=None)
    p.add_argument("--select-by", choices=["game", "balanced", "mswc"], default="game")
    p.add_argument("--val-id-manifest", type=Path, default=DEFAULT_VAL_ID_MANIFEST)
    p.add_argument("--gs2-manifest", type=Path, default=DEFAULT_GS2_MANIFEST)
    p.add_argument("--cv11-manifest", type=Path, default=DEFAULT_CV11_MANIFEST)
    p.add_argument("--yodas3-manifest", type=Path, default=DEFAULT_YODAS3_MANIFEST)
    p.add_argument("--fleurs-manifest", type=Path, default=DEFAULT_FLEURS_MANIFEST)

    p.add_argument("--game-upsample", type=int, default=2)
    p.add_argument("--neg-upsample", type=int, default=2)
    p.add_argument("--replay-gs2", type=int, default=3000)
    p.add_argument("--replay-cv11", type=int, default=2000)
    p.add_argument("--replay-yodas3", type=int, default=800)
    p.add_argument("--replay-fleurs", type=int, default=600)
    p.add_argument("--min-replay-dur", type=float, default=0.5)
    p.add_argument("--max-replay-dur", type=float, default=16.0)

    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--val-batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--warmup-ratio", type=float, default=0.08)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--max-id-wer-reg-pp", type=float, default=1.5)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--pin-memory", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=40)
    p.add_argument("--smoke-steps", type=int, default=0)

    p.add_argument("--soup-alphas", type=str, default="0.5,0.7,1.0")
    p.add_argument("--tstt-repo", type=Path, default=DEFAULT_TSTT_REPO)
    p.add_argument("--export-prefix", type=str, default="tiny-game")
    p.add_argument("--no-export", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    soup_alphas = parse_soup_alphas(args.soup_alphas) if args.soup_alphas.strip() else []

    import torch
    import torch.nn.functional as F
    from nemo.collections.asr.models import EncDecCTCModelBPE

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    if amp_enabled:
        torch.cuda.manual_seed_all(args.seed)

    out_dir = args.out_dir if args.out_dir is not None else (args.work_dir / "ft_run")
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_game_path = args.eval_game_clean if args.eval_game_clean is not None else (args.work_dir / "manifests" / "eval_game_pos_news_clean.jsonl")

    train_samples, data_stats = build_train_samples(args)
    game_val_samples = _rows_to_samples(read_manifest(eval_game_path), "eval_game_clean", clean_lower=True)
    id_val_samples = _rows_to_samples(read_manifest(args.val_id_manifest), "val_id", clean_lower=False)
    mswc_pos_val_samples = (
        _rows_to_samples(read_manifest(args.val_mswc_pos), "eval_mswc_pos", clean_lower=True)
        if args.val_mswc_pos is not None
        else []
    )
    mswc_neg_val_samples = (
        _rows_to_samples(read_manifest(args.val_mswc_neg), "eval_mswc_neg", clean_lower=True)
        if args.val_mswc_neg is not None
        else []
    )
    if args.commands_file is not None:
        if not args.commands_file.is_file():
            raise FileNotFoundError(f"Commands file not found: {args.commands_file}")
        cmd_phrase_set = load_commands_file(args.commands_file)
    else:
        cmd_phrase_set = {s.text for s in train_samples if s.source == "game_pos"} | {
            s.text for s in mswc_pos_val_samples
        }
    print(f"[data] total={len(train_samples)} stats={json.dumps(data_stats)}", flush=True)

    print(f"[model] restoring from {args.init_ext_dir}...", flush=True)
    init_nemo_path = out_dir / "_init_tiny_v031.nemo"
    model = restore_from_ext_dir(args.init_ext_dir, EncDecCTCModelBPE, init_nemo_path)
    base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    blank_id = int(model.decoder.num_classes_with_blank) - 1
    log_unk_audit(train_samples, model.tokenizer)
    model.to(device)

    train_loader, train_sampler = _make_loader(
        train_samples,
        model.tokenizer,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory and amp_enabled,
        shuffle_buckets=True,
        seed=args.seed,
        mswc_aug=args.mswc_aug,
    )
    game_val_loader, _ = _make_loader(
        game_val_samples,
        model.tokenizer,
        batch_size=args.val_batch_size,
        num_workers=min(2, args.num_workers),
        pin_memory=args.pin_memory and amp_enabled,
        shuffle_buckets=False,
        seed=args.seed,
        is_val=True,
    )
    id_val_loader, _ = _make_loader(
        id_val_samples,
        model.tokenizer,
        batch_size=args.val_batch_size,
        num_workers=min(2, args.num_workers),
        pin_memory=args.pin_memory and amp_enabled,
        shuffle_buckets=False,
        seed=args.seed,
        is_val=True,
    )
    mswc_pos_val_loader = (
        _make_loader(
            mswc_pos_val_samples,
            model.tokenizer,
            batch_size=args.val_batch_size,
            num_workers=min(2, args.num_workers),
            pin_memory=args.pin_memory and amp_enabled,
            shuffle_buckets=False,
            seed=args.seed,
            is_val=True,
        )[0]
        if mswc_pos_val_samples
        else None
    )
    mswc_neg_val_loader = (
        _make_loader(
            mswc_neg_val_samples,
            model.tokenizer,
            batch_size=args.val_batch_size,
            num_workers=min(2, args.num_workers),
            pin_memory=args.pin_memory and amp_enabled,
            shuffle_buckets=False,
            seed=args.seed,
            is_val=True,
        )[0]
        if mswc_neg_val_samples
        else None
    )

    steps_per_epoch = max(1, len(train_loader))
    total_steps = args.smoke_steps if args.smoke_steps > 0 else steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio)) if total_steps > 1 else 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
        return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    base_metrics = evaluate_both(
        model,
        game_val_loader,
        id_val_loader,
        device=device,
        blank_id=blank_id,
        amp_enabled=amp_enabled,
        mswc_pos_loader=mswc_pos_val_loader,
        mswc_neg_loader=mswc_neg_val_loader,
        cmd_phrase_set=cmd_phrase_set,
    )
    base_id_wer = base_metrics["id291"]["norm_wer"]
    id_wer_cap = base_id_wer + (args.max_id_wer_reg_pp / 100.0)
    print(f"[base] {_fmt_metrics(base_metrics)} (cap={id_wer_cap*100:.2f}%)", flush=True)

    best_qual_key: tuple[float, float, float] = (-1e9, -1e9, -1e9)
    best_qual_epoch = -1
    best_qual_sd: dict[str, Any] | None = None
    best_any_key: tuple[float, float, float] = (-1e9, -1e9, -1e9)
    best_any_epoch = -1
    best_any_sd: dict[str, Any] | None = None

    summary: dict[str, Any] = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "data_stats": data_stats,
        "base": base_metrics,
        "id_wer_cap": round(id_wer_cap, 5),
        "epochs": [],
    }

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        train_sampler.set_epoch(epoch)
        model.train()
        t_ep = time.perf_counter()
        loss_sum = 0.0
        n_batches = 0

        for batch in train_loader:
            if batch["empty"]:
                continue
            wavs = batch["wavs"].to(device, non_blocking=True)
            wav_lens = batch["wav_lens"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            target_lens = batch["target_lens"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            mel, mel_len = model.preprocessor(input_signal=wavs, length=wav_lens)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                enc, enc_len = model.encoder(audio_signal=mel, length=mel_len)
                logits = _extract_ctc_logits(model.decoder, enc)
            log_probs = F.log_softmax(logits, dim=-1)
            in_lens = enc_len.clamp(min=1, max=log_probs.size(1))
            loss = F.ctc_loss(
                log_probs=log_probs.transpose(0, 1),
                targets=targets,
                input_lengths=in_lens,
                target_lengths=target_lens,
                blank=blank_id,
                reduction="mean",
                zero_infinity=True,
            )
            loss_val = float(loss.detach().item())
            if not math.isfinite(loss_val):
                raise RuntimeError(f"Non-finite loss={loss_val!r} at epoch={epoch} step={global_step}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            global_step += 1
            loss_sum += loss_val
            n_batches += 1

            if global_step % args.log_every == 0 or (args.smoke_steps > 0 and global_step == args.smoke_steps):
                print(
                    f"[ep {epoch:02d} step {global_step}/{total_steps}] "
                    f"loss={loss_sum/n_batches:.4f} lr={scheduler.get_last_lr()[0]:.2e}",
                    flush=True,
                )
            if args.smoke_steps > 0 and global_step >= args.smoke_steps:
                print(f"[smoke] Passed {global_step} finite steps cleanly.", flush=True)
                return 0

        metrics = evaluate_both(
            model,
            game_val_loader,
            id_val_loader,
            device=device,
            blank_id=blank_id,
            amp_enabled=amp_enabled,
            mswc_pos_loader=mswc_pos_val_loader,
            mswc_neg_loader=mswc_neg_val_loader,
            cmd_phrase_set=cmd_phrase_set,
        )
        id_wer = metrics["id291"]["norm_wer"]
        qualified = id_wer <= id_wer_cap
        score_key = _selection_key(metrics, args.select_by)

        if score_key > best_any_key:
            best_any_key = score_key
            best_any_epoch = epoch
            best_any_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if qualified and score_key > best_qual_key:
            best_qual_key = score_key
            best_qual_epoch = epoch
            best_qual_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        ep_rec = {
            "epoch": epoch,
            "train_loss": round(loss_sum / max(1, n_batches), 5),
            "epoch_sec": round(time.perf_counter() - t_ep, 1),
            "qualified": qualified,
            "val": metrics,
        }
        summary["epochs"].append(ep_rec)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"[val ep {epoch:02d}] loss={ep_rec['train_loss']:.4f} {_fmt_metrics(metrics)} "
            f"{'QUAL' if qualified else 'OVER_CAP'}",
            flush=True,
        )

    final_nemo = out_dir / "tiny_game_final.nemo"
    model.save_to(str(final_nemo))

    if best_qual_sd is not None:
        chosen_sd, chosen_epoch, chosen_reason = best_qual_sd, best_qual_epoch, "qualified_best"
    elif best_any_sd is not None:
        chosen_sd, chosen_epoch, chosen_reason = best_any_sd, best_any_epoch, "fallback_overall_best"
    else:
        raise RuntimeError("No training epoch completed.")

    model.load_state_dict(chosen_sd)
    best_nemo = out_dir / "tiny_game_best.nemo"
    model.save_to(str(best_nemo))
    summary["best_qualified_epoch"] = best_qual_epoch
    summary["best_overall_epoch"] = best_any_epoch
    summary["chosen_epoch"] = chosen_epoch
    summary["chosen_reason"] = chosen_reason
    summary["best_nemo"] = str(best_nemo)
    summary["final_nemo"] = str(final_nemo)
    print(f"[save] chosen={chosen_reason} epoch={chosen_epoch} -> {best_nemo}", flush=True)

    exports: dict[str, Any] = {}
    soup_results: list[dict[str, Any]] = []
    if soup_alphas:
        for alpha in soup_alphas:
            tag = f"soup_{int(round(alpha * 100)):03d}"
            blended_sd = chosen_sd if alpha == 1.0 else _blend_state_dict(base_sd, chosen_sd, alpha)
            model.load_state_dict(blended_sd)
            sm = evaluate_both(
                model,
                game_val_loader,
                id_val_loader,
                device=device,
                blank_id=blank_id,
                amp_enabled=amp_enabled,
                mswc_pos_loader=mswc_pos_val_loader,
                mswc_neg_loader=mswc_neg_val_loader,
                cmd_phrase_set=cmd_phrase_set,
            )
            s_nemo = out_dir / f"tiny_game_{tag}.nemo"
            model.save_to(str(s_nemo))
            rec: dict[str, Any] = {"alpha": alpha, "tag": tag, "nemo": str(s_nemo), "val": sm}
            if not args.no_export:
                rec["tstt"] = export_tstt_variants(s_nemo, out_dir / "tstt_out", args.tstt_repo, f"{args.export_prefix}_{tag}")
            soup_results.append(rec)
            print(f"[soup {alpha:.2f}] {_fmt_metrics(sm)}", flush=True)
    elif not args.no_export:
        exports["best"] = export_tstt_variants(best_nemo, out_dir / "tstt_out", args.tstt_repo, f"{args.export_prefix}_best")

    summary["soup"] = soup_results
    summary["exports"] = exports
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    init_nemo_path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
