"""Build a balanced Quranic Ghunnah duration dataset from locally cached mushafs.

Extracts stratified examples across all 10 sustained Tajweed ghunnah types from
`obadx/muaalem-annotated-v3` (locally cached `moshaf_0.0` Al-Husari and
`moshaf_1.0` Al-Minshawi), localizes each ghunnah span with GPU CTC forced
alignment using `obadx/muaalem-model-v3_2`, and synthesizes three duration
variants per base ghunnah inside a short context window (~0.6s before & after):

  - normal   (label=0): [p1, p2, p3, p4]             (first=2, total=4, 1.0x)
  - double_1 (label=1): [(p1+p2) x 2, p3, p4]        (first=4, total=6, 1.5x)
  - first_6  (label=2): [(p1+p2) x 3, p3, p4]        (first=6, total=8, 2.0x)
  - double_2 (label=3): [(p1+p2) x 4, p3, p4]        (first=8, total=10, 2.5x)

Where the aligned ghunnah [p1, p2, p3, p4] is divided into 4 equal parts, the
first 2 parts (p1+p2) are pitch-synchronously crossfade-repeated to avoid splice
clicks or phase discontinuities, and all variants of the same ayah stay in the
same train/val/test split.
"""

from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

# Keep HuggingFace offline so only locally cached models/datasets are used.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# Avoid optional torchvision import issue when transformers inspects vision deps.
import transformers.utils as _tu
import transformers.utils.import_utils as _iu

_iu._torchvision_available = False
_iu.is_torchvision_available = lambda: False
_tu.is_torchvision_available = lambda: False

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
VENV_SITE = REPO_ROOT / ".venv" / "Lib" / "site-packages"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if VENV_SITE.exists() and str(VENV_SITE) not in sys.path:
    sys.path.append(str(VENV_SITE))

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchaudio.functional as F_ta
from transformers import AutoFeatureExtractor

from quran_muaalem.modeling.modeling_multi_level_ctc import (
    Wav2Vec2BertForMultilevelCTC,
)
from quran_muaalem.modeling.multi_level_tokenizer import MultiLevelTokenizer

SAMPLE_RATE = 16000
HARAKAT_STRIP = "\u064e\u064f\u0650"  # fatha, damma, kasra

GHUNNAH_TYPES = [
    "ikhfa_haqiqi",
    "noon_mushaddadah",
    "meem_mushaddadah",
    "idgham_bighunnah_waw",
    "idgham_bighunnah_yaa",
    "idgham_bighunnah_meem",
    "idgham_shafawi",
    "ikhfa_shafawi",
    "iqlab",
    "idgham_bighunnah_noon",
]

VARIANTS = [
    # (label_id, label_name, n_repeats_first_half, first_parts, total_parts)
    (0, "normal", 1, 2, 4),
    (1, "double_1", 2, 4, 6),
    (2, "first_6", 3, 6, 8),
    (3, "double_2", 4, 8, 10),
]

DEFAULT_LOCAL_MOSHAF_DIR = Path(r"D:\mosahf versions")

DEFAULT_HF_SNAPSHOT = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "datasets--obadx--muaalem-annotated-v3"
    / "snapshots"
)


@dataclass
class GhunnahCandidate:
    moshaf_config: str
    parquet_path: str
    row_idx_in_file: int
    segment_index: str
    sura_idx: int
    aya_idx: int
    reciter_english_name: str
    reciter_arabic_name: str
    uthmani: str
    phonemes: str
    ghunnah_type: str
    ghunnah_phonemes: str
    ghunnah_consonant: str
    char_start: int
    char_len: int


def find_dataset_snapshot() -> Path:
    if (DEFAULT_LOCAL_MOSHAF_DIR / "moshaf_0.0").exists():
        return DEFAULT_LOCAL_MOSHAF_DIR
    if not DEFAULT_HF_SNAPSHOT.exists():
        raise FileNotFoundError(
            f"Moshaf directory not found at {DEFAULT_LOCAL_MOSHAF_DIR} or {DEFAULT_HF_SNAPSHOT}"
        )
    snaps = sorted(p for p in DEFAULT_HF_SNAPSHOT.iterdir() if p.is_dir())
    if not snaps:
        raise FileNotFoundError(f"No snapshots inside {DEFAULT_HF_SNAPSHOT}")
    return snaps[-1]


def extract_uthmani_events(uthmani: str) -> dict[str, list[str]]:
    """Classify ambiguous sustained ghunnahs using Uthmani orthography."""
    events: dict[str, list[str]] = {
        "meem_mokhfah": [],
        "noon_long": [],
        "meem_long": [],
    }
    # Iqlab has small high meem (\u06e2) before ب; Ikhfa Shafawi has bare م + space + ب.
    for m in re.finditer(r"(\u06e2\s*ب)|(م\s+ب)", uthmani):
        events["meem_mokhfah"].append("iqlab" if m.group(1) else "ikhfa_shafawi")

    # Noon mushaddadah vs Idgham bighunnah into noon.
    for m in re.finditer(r"([^\s]*)\s+(ن\u0651)|(ن\u0651)", uthmani):
        if m.group(2):
            prev = m.group(1)
            if re.search(r"(?:ن|[\u064b\u064c\u064d\u06ed][اى\u0670]?)$", prev):
                events["noon_long"].append("idgham_bighunnah_noon")
            else:
                events["noon_long"].append("noon_mushaddadah")
        else:
            events["noon_long"].append("noon_mushaddadah")

    # Meem mushaddadah vs Idgham Shafawi vs Idgham bighunnah into meem.
    for m in re.finditer(r"([^\s]*)\s+(م\u0651)|(م\u0651)", uthmani):
        if m.group(2):
            prev = m.group(1)
            if prev.endswith("م"):
                events["meem_long"].append("idgham_shafawi")
            elif re.search(r"(?:ن|[\u064b\u064c\u064d\u06ed][اى\u0670]?)$", prev):
                events["meem_long"].append("idgham_bighunnah_meem")
            else:
                events["meem_long"].append("meem_mushaddadah")
        else:
            events["meem_long"].append("meem_mushaddadah")

    return events


def extract_row_ghunnahs(
    uthmani: str, phonemes_nospace: str, sifat: list[dict]
) -> list[tuple[str, str, str, int, int]]:
    """Return list of (ghunnah_type, sifat_phonemes, consonant_str, char_start, cons_len)."""
    # Verify sifat concatenates exactly to spaceless phonemes so char offsets match CTC targets.
    if "".join(s["phonemes"] for s in sifat) != phonemes_nospace:
        return []

    uth_events = extract_uthmani_events(uthmani)
    mm_count = sum(1 for s in sifat if s["phonemes"] == "۾۾۾")
    nl_count = sum(
        1
        for s in sifat
        if s["phonemes"].startswith("نننن") or s["phonemes"] == "ننن"
    )
    ml_count = sum(
        1
        for s in sifat
        if s["phonemes"].startswith("مممم") or s["phonemes"] == "ممم"
    )

    mm_ok = mm_count == len(uth_events["meem_mokhfah"])
    nl_ok = nl_count == len(uth_events["noon_long"])
    ml_ok = ml_count == len(uth_events["meem_long"])

    mm_idx = nl_idx = ml_idx = 0
    pos = 0
    found: list[tuple[str, str, str, int, int]] = []
    for s in sifat:
        sph = s["phonemes"]
        cons = sph.rstrip(HARAKAT_STRIP)
        gtype: str | None = None

        if sph == "ںںں":
            gtype = "ikhfa_haqiqi"
        elif sph == "۾۾۾":
            if mm_ok:
                gtype = uth_events["meem_mokhfah"][mm_idx]
            mm_idx += 1
        elif sph.startswith("نننن") or sph == "ننن":
            if nl_ok:
                gtype = uth_events["noon_long"][nl_idx]
            nl_idx += 1
        elif sph.startswith("مممم") or sph == "ممم":
            if ml_ok:
                gtype = uth_events["meem_long"][ml_idx]
            ml_idx += 1
        elif sph.startswith("ووو"):
            gtype = "idgham_bighunnah_waw"
        elif sph.startswith("ييي"):
            gtype = "idgham_bighunnah_yaa"

        if gtype is not None and len(cons) >= 3:
            found.append((gtype, sph, cons, pos, len(cons)))
        pos += len(sph)

    return found


def scan_candidates(
    snapshot_dir: Path,
    moshaf_config: str,
    target_per_type: int,
    oversample_factor: float,
    rng: random.Random,
) -> list[GhunnahCandidate]:
    """Metadata-only scan of one mushaf, returning stratified candidates."""
    parquet_files = sorted(glob.glob(str(snapshot_dir / moshaf_config / "*.parquet")))
    if not parquet_files:
        raise FileNotFoundError(
            f"No parquet files found for {moshaf_config} in {snapshot_dir}"
        )

    by_type: dict[str, list[GhunnahCandidate]] = defaultdict(list)
    meta_cols = [
        "segment_index",
        "reciter_english_name",
        "reciter_arabic_name",
        "uthmani",
        "phonemes",
        "sifat",
        "match_ratio",
        "has_quran",
        "duration_seconds",
        "start_span",
    ]

    for pf_path in parquet_files:
        table = pq.read_table(pf_path, columns=meta_cols)
        seg_ids = table["segment_index"].to_pylist()
        rec_en = table["reciter_english_name"].to_pylist()
        rec_ar = table["reciter_arabic_name"].to_pylist()
        uths = table["uthmani"].to_pylist()
        phons = table["phonemes"].to_pylist()
        sifats = table["sifat"].to_pylist()
        mrs = table["match_ratio"].to_pylist()
        hqs = table["has_quran"].to_pylist()
        durs = table["duration_seconds"].to_pylist()
        spans = table["start_span"].to_pylist()

        for row_i in range(table.num_rows):
            if not hqs[row_i]:
                continue
            mr = mrs[row_i]
            if mr is not None and mr < 0.96:
                continue
            dur = durs[row_i]
            # Avoid very short clips (insufficient context) or ultra-long (>25s) segments.
            if dur is None or dur < 1.8 or dur > 25.0:
                continue
            u = uths[row_i]
            ph = phons[row_i]
            sf_list = sifats[row_i]
            if not u or not ph or not sf_list:
                continue
            ph_nospace = ph.replace(" ", "")

            sp = spans[row_i] or {}
            sura_idx = int(sp.get("sura_idx", -1))
            aya_idx = int(sp.get("aya_idx", -1))

            for gtype, sph, cons, c_start, c_len in extract_row_ghunnahs(
                u, ph_nospace, sf_list
            ):
                by_type[gtype].append(
                    GhunnahCandidate(
                        moshaf_config=moshaf_config,
                        parquet_path=pf_path,
                        row_idx_in_file=row_i,
                        segment_index=seg_ids[row_i],
                        sura_idx=sura_idx,
                        aya_idx=aya_idx,
                        reciter_english_name=rec_en[row_i],
                        reciter_arabic_name=rec_ar[row_i],
                        uthmani=u,
                        phonemes=ph,
                        ghunnah_type=gtype,
                        ghunnah_phonemes=sph,
                        ghunnah_consonant=cons,
                        char_start=c_start,
                        char_len=c_len,
                    )
                )

    # Split into primary pass (exact target_per_type, uniformly covering all 7 shards / 114 surahs)
    # and backup pass (used only to top up any types that had quality-filter rejects).
    backup_extra = max(int(round(target_per_type * max(0.0, oversample_factor - 1.0))), 35)
    primary_pool: list[GhunnahCandidate] = []
    backup_pool: list[GhunnahCandidate] = []
    used_segments_global: set[str] = set()

    # Process rarer types first so they get first pick of unique segments.
    types_by_rarity = sorted(GHUNNAH_TYPES, key=lambda t: len(by_type[t]))
    for gtype in types_by_rarity:
        cands = by_type[gtype]
        rng.shuffle(cands)

        unique_cands: list[GhunnahCandidate] = []
        dup_cands: list[GhunnahCandidate] = []
        seen_in_type: set[str] = set()
        for c in cands:
            if c.segment_index not in used_segments_global and c.segment_index not in seen_in_type:
                unique_cands.append(c)
                seen_in_type.add(c.segment_index)
            else:
                dup_cands.append(c)

        ordered = unique_cands + dup_cands
        chosen_primary = ordered[:target_per_type]
        chosen_backup = ordered[target_per_type : target_per_type + backup_extra]
        for c in chosen_primary:
            used_segments_global.add(c.segment_index)
        primary_pool.extend(chosen_primary)
        backup_pool.extend(chosen_backup)

    return primary_pool, backup_pool


def _best_aligned_pos(
    ref: np.ndarray, buf: np.ndarray, lo: int, hi: int, start: int
) -> int:
    """Return position in [lo, hi] whose len(ref) samples best match `ref` (zero-mean NCC)."""
    L = len(ref)
    hi = min(hi, len(buf) - L)
    if lo > hi:
        return min(max(start, 0), max(0, len(buf) - L))
    r0 = ref - ref.mean()
    rn = float(np.linalg.norm(r0)) + 1e-8
    best_p, best_c = min(max(start, lo), hi), -1e9
    for step in (2, 1):
        if step == 2:
            cands = range(lo, hi + 1, 2)
        else:
            cands = range(max(lo, best_p - 2), min(hi, best_p + 2) + 1)
        for p in cands:
            s = buf[p : p + L]
            s0 = s - s.mean()
            c = float(np.dot(r0, s0)) / (rn * (float(np.linalg.norm(s0)) + 1e-8))
            if c > best_c:
                best_c, best_p = c, p
    return best_p


def synthesize_ghunnah_variant(
    wav: np.ndarray,
    g_start: int,
    g_end: int,
    win_start: int,
    win_end: int,
    n_repeats_first_half: int,
    sr: int = SAMPLE_RATE,
) -> tuple[np.ndarray, int, int]:
    """Lengthen the ghunnah by 0.5*L*(n_repeats-1) using steady-core pitch-synchronous WSOLA.

    The vowel->nasal onset [g_start:c0] and release [c1:g_end] are played exactly once;
    only the steady nasal core [c0:c1] (18%..82%) is stretched. This gives
    first_parts = 2 * n_repeats (4 / 6 / 8) without any thump or noise at the joins.

    Returns (clip_wav, clip_g_start, clip_g_end) in sample indices relative to clip.
    """
    L = g_end - g_start
    prefix = wav[win_start:g_start]
    suffix = wav[g_end:win_end]

    if n_repeats_first_half == 1:
        clip = wav[win_start:win_end].astype(np.float32, copy=True)
        return clip, g_start - win_start, g_end - win_start

    scale_extra = 0.5 * (n_repeats_first_half - 1)
    c0 = g_start + int(0.18 * L)
    c1 = g_start + int(0.82 * L)
    src_len = c1 - c0
    win_len = min(int(0.044 * sr), max(256, src_len // 2))
    win_len -= win_len % 2
    hs = win_len // 2
    a_end = max(c0, c1 - win_len)
    max_delta = min(int(0.010 * sr), max(0, (a_end - c0) // 2))
    target_core_len = src_len + int(round(scale_extra * L))

    if a_end <= c0 or c1 + 1 > len(wav):
        raise ValueError("Ghunnah too short for WSOLA stretching")

    n_frames = max(3, int(round((target_core_len - win_len) / hs)) + 1)
    out_len = (n_frames - 1) * hs + win_len
    hann = np.hanning(win_len).astype(np.float32)
    out = np.zeros(out_len, dtype=np.float32)
    wsum = np.zeros(out_len, dtype=np.float32)

    out[:win_len] += wav[c0 : c0 + win_len] * hann
    wsum[:win_len] += hann
    prev_a = c0

    for k in range(1, n_frames):
        syn_pos = k * hs
        ideal_a = int(round(c0 + (k / (n_frames - 1)) * (a_end - c0)))
        nat_pos = prev_a + hs
        lo = max(c0, ideal_a - max_delta)
        hi = min(a_end, ideal_a + max_delta)
        if nat_pos + hs <= len(wav):
            best_a = _best_aligned_pos(wav[nat_pos : nat_pos + hs], wav, lo, hi, ideal_a)
        else:
            best_a = min(max(ideal_a, lo), hi)
        out[syn_pos : syn_pos + win_len] += wav[best_a : best_a + win_len] * hann
        wsum[syn_pos : syn_pos + win_len] += hann
        prev_a = best_a

    # Complete the two Hann ramp tails with the exact original audio so that the
    # first/last hs samples reproduce the source (zero discontinuity at both joins).
    last_a = prev_a
    out[:hs] += wav[c0 : c0 + hs] * (1.0 - hann[:hs])
    wsum[:hs] += 1.0 - hann[:hs]
    out[-hs:] += wav[last_a + hs : last_a + win_len] * (1.0 - hann[hs:])
    wsum[-hs:] += 1.0 - hann[hs:]
    core_full = out / np.maximum(wsum, 1e-6)

    tail_start = last_a + win_len
    gh = np.concatenate([wav[g_start:c0], core_full, wav[tail_start:g_end]])
    clip = np.concatenate([prefix, gh, suffix]).astype(np.float32)
    return clip, len(prefix), len(prefix) + len(gh)


def compute_max_click_ratio(wav: np.ndarray, splice_positions: list[int], sr: int = SAMPLE_RATE) -> float:
    """Measure local sample-diff spike ratio around splices vs surrounding RMS."""
    if not splice_positions or len(wav) < 100:
        return 0.0
    diffs = np.abs(np.diff(wav))
    med_diff = float(np.median(diffs)) + 1e-6
    worst = 0.0
    win = int(0.003 * sr)
    for pos in splice_positions:
        lo = max(0, pos - win)
        hi = min(len(diffs), pos + win)
        if hi > lo:
            local_max = float(np.max(diffs[lo:hi]))
            worst = max(worst, local_max / med_diff)
    return worst


def load_muaalem_aligner(model_id: str, device: str):
    tok = MultiLevelTokenizer(model_id)
    proc = AutoFeatureExtractor.from_pretrained(model_id, local_files_only=True)
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = (
        Wav2Vec2BertForMultilevelCTC.from_pretrained(model_id, local_files_only=True)
        .to(device, dtype=dtype)
        .eval()
    )
    vocab = {v: k for k, v in tok.id_to_vocab["phonemes"].items()}
    return model, proc, vocab, dtype


def align_and_collect_for_moshaf(
    primary_candidates: list[GhunnahCandidate],
    backup_candidates: list[GhunnahCandidate],
    target_per_type: int,
    model,
    proc,
    vocab: dict[str, int],
    device: str,
    dtype,
    context_sec: float,
    min_ghunnah_ms: float,
    max_ghunnah_ms: float,
    min_align_logprob: float,
    batch_size: int,
) -> list[dict]:
    """Run batched GPU CTC forced alignment across primary then backup candidates."""
    accepted_by_type: dict[str, list[dict]] = defaultdict(list)
    reject_reasons: Counter = Counter()

    def all_types_full() -> bool:
        return all(len(accepted_by_type[t]) >= target_per_type for t in GHUNNAH_TYPES)

    def run_pass(candidates: list[GhunnahCandidate]) -> None:
        by_file: dict[str, list[GhunnahCandidate]] = defaultdict(list)
        for c in candidates:
            by_file[c.parquet_path].append(c)

        for pf_path, file_cands in sorted(by_file.items()):
            if all_types_full():
                break

            needed_cands = [
                c
                for c in file_cands
                if len(accepted_by_type[c.ghunnah_type]) < target_per_type
            ]
            if not needed_cands:
                continue

            row_to_cands: dict[int, list[GhunnahCandidate]] = defaultdict(list)
            for c in needed_cands:
                row_to_cands[c.row_idx_in_file].append(c)
            sorted_row_indices = sorted(row_to_cands.keys())

            table = pq.read_table(pf_path, columns=["audio"])
            audio_col = table["audio"]

            for b_start in range(0, len(sorted_row_indices), batch_size):
                if all_types_full():
                    break

                batch_rows = sorted_row_indices[b_start : b_start + batch_size]
                active_rows = []
                for r_idx in batch_rows:
                    still_needed = [
                        c
                        for c in row_to_cands[r_idx]
                        if len(accepted_by_type[c.ghunnah_type]) < target_per_type
                    ]
                    if still_needed:
                        active_rows.append((r_idx, still_needed))
                if not active_rows:
                    continue

                waves: list[np.ndarray] = []
                valid_items: list[tuple[np.ndarray, list[GhunnahCandidate], list[int]]] = []
                for r_idx, rcands in active_rows:
                    a_dict = audio_col[r_idx].as_py()
                    wav, sr = sf.read(io.BytesIO(a_dict["bytes"]), dtype="float32")
                    if wav.ndim > 1:
                        wav = wav.mean(axis=-1)
                    if sr != SAMPLE_RATE:
                        reject_reasons["bad_sr"] += len(rcands)
                        continue
                    ph_str = rcands[0].phonemes.replace(" ", "")
                    if any(ch not in vocab for ch in ph_str):
                        reject_reasons["oov_phoneme"] += len(rcands)
                        continue
                    target_ids = [vocab[ch] for ch in ph_str]
                    waves.append(wav)
                    valid_items.append((wav, rcands, target_ids))

                if not waves:
                    continue

                feats = proc(
                    waves,
                    sampling_rate=SAMPLE_RATE,
                    return_tensors="pt",
                    padding=True,
                    return_attention_mask=True,
                )
                attn_mask = feats.get("attention_mask")
                model_inputs = {
                    k: v.to(device, dtype=dtype) if v.is_floating_point() else v.to(device)
                    for k, v in feats.items()
                }
                with torch.no_grad():
                    outs = model(**model_inputs, return_dict=False)[0]
                log_probs_batch = torch.log_softmax(outs["phonemes"].float(), dim=-1).cpu()
                max_T = log_probs_batch.shape[1]
                max_samples = max(len(w) for w in waves)

                for idx_in_batch, (wav, rcands, target_ids) in enumerate(valid_items):
                    if attn_mask is not None:
                        valid_mel = int(attn_mask[idx_in_batch].sum().item())
                        T_valid = max(1, min(max_T, valid_mel // 2))
                    else:
                        T_valid = max(1, min(max_T, int(round(max_T * len(wav) / max_samples))))

                    if T_valid < len(target_ids) + 2:
                        reject_reasons["too_short_T"] += len(rcands)
                        continue

                    lp = log_probs_batch[idx_in_batch : idx_in_batch + 1, :T_valid, :]
                    targets = torch.tensor([target_ids], dtype=torch.int32)
                    try:
                        aligned_tokens, scores = F_ta.forced_align(lp, targets, blank=0)
                        spans = F_ta.merge_tokens(aligned_tokens[0], scores[0])
                    except Exception:
                        reject_reasons["align_error"] += len(rcands)
                        continue

                    if len(spans) != len(target_ids):
                        reject_reasons["span_len_mismatch"] += len(rcands)
                        continue

                    frame_sec = (len(wav) / SAMPLE_RATE) / T_valid

                    for cand in rcands:
                        if len(accepted_by_type[cand.ghunnah_type]) >= target_per_type:
                            continue

                        pos = cand.char_start
                        clen = cand.char_len
                        first_sp = spans[pos]
                        last_sp = spans[pos + clen - 1]
                        prev_end = spans[pos - 1].end if pos > 0 else first_sp.start
                        next_start = (
                            spans[pos + clen].start
                            if (pos + clen) < len(spans)
                            else last_sp.end
                        )

                        left_pad = min(4.0, 0.5 * max(0, first_sp.start - prev_end))
                        right_pad = min(4.0, 0.5 * max(0, next_start - last_sp.end))
                        start_f = max(0.0, first_sp.start - left_pad)
                        end_f = min(float(T_valid), last_sp.end + right_pad)

                        t_start = start_f * frame_sec
                        t_end = end_f * frame_sec
                        dur_ms = (t_end - t_start) * 1000.0
                        mean_logprob = sum(
                            spans[i].score for i in range(pos, pos + clen)
                        ) / clen

                        if mean_logprob < min_align_logprob:
                            reject_reasons["low_logprob"] += 1
                            continue
                        if dur_ms < min_ghunnah_ms or dur_ms > max_ghunnah_ms:
                            reject_reasons["dur_out_of_range"] += 1
                            continue

                        g_start = int(round(t_start * SAMPLE_RATE))
                        g_end = int(round(t_end * SAMPLE_RATE))
                        if g_end - g_start < int(min_ghunnah_ms * SAMPLE_RATE / 1000.0):
                            reject_reasons["dur_out_of_range"] += 1
                            continue

                        ctx_samples = int(round(context_sec * SAMPLE_RATE))
                        min_ctx = int(round(0.25 * SAMPLE_RATE))
                        if g_start < min_ctx or (len(wav) - g_end) < min_ctx:
                            reject_reasons["edge_too_close"] += 1
                            continue

                        win_start = max(0, g_start - ctx_samples)
                        win_end = min(len(wav), g_end + ctx_samples)

                        g_rms = float(np.sqrt(np.mean(wav[g_start:g_end] ** 2)))
                        if g_rms < 0.005:
                            reject_reasons["low_rms"] += 1
                            continue

                        accepted_by_type[cand.ghunnah_type].append(
                            {
                                "cand": cand,
                                "wav": wav,
                                "g_start": g_start,
                                "g_end": g_end,
                                "win_start": win_start,
                                "win_end": win_end,
                                "align_logprob": float(mean_logprob),
                                "orig_dur_ms": float(dur_ms),
                            }
                        )

    run_pass(primary_candidates)
    if not all_types_full() and backup_candidates:
        run_pass(backup_candidates)

    mcfg = primary_candidates[0].moshaf_config if primary_candidates else "unknown"
    print(
        f"  [{mcfg}] collected="
        + str({t: len(accepted_by_type[t]) for t in GHUNNAH_TYPES})
    )
    if reject_reasons:
        print(f"  [{mcfg}] rejects={dict(reject_reasons)}")

    flat: list[dict] = []
    for t in GHUNNAH_TYPES:
        flat.extend(accepted_by_type[t][:target_per_type])
    return flat


def assign_group_splits(
    items: list[dict], seed: int = 42
) -> dict[tuple[int, int], str]:
    """Assign (sura_idx, aya_idx) groups to train (80%), val (10%), test (10%)."""
    rng = random.Random(seed)
    groups = sorted({(it["cand"].sura_idx, it["cand"].aya_idx) for it in items})
    rng.shuffle(groups)
    n = len(groups)
    n_test = max(1, int(round(0.10 * n))) if n >= 10 else 0
    n_val = max(1, int(round(0.10 * n))) if n >= 5 else 0

    group_to_split: dict[tuple[int, int], str] = {}
    for idx, g in enumerate(groups):
        if idx < n_test:
            group_to_split[g] = "test"
        elif idx < n_test + n_val:
            group_to_split[g] = "val"
        else:
            group_to_split[g] = "train"
    return group_to_split


def write_manifests_and_summary(
    output_dir: Path,
    metadata_rows: list[dict],
    total_base: int,
    context_sec: float,
    elapsed_seconds: float,
) -> None:
    summary_counts = {
        "by_label": Counter(),
        "by_split": Counter(),
        "by_moshaf": Counter(),
        "by_ghunnah_type": Counter(),
        "by_moshaf_and_type": Counter(),
        "by_split_and_label": Counter(),
    }
    dur_stats: dict[str, list[float]] = defaultdict(list)

    for r in metadata_rows:
        label_name = r["label_name"]
        split = r["split"]
        moshaf = r["moshaf_config"]
        gtype = r["ghunnah_type"]
        summary_counts["by_label"][label_name] += 1
        summary_counts["by_split"][split] += 1
        summary_counts["by_moshaf"][moshaf] += 1
        summary_counts["by_ghunnah_type"][gtype] += 1
        summary_counts["by_moshaf_and_type"][f"{moshaf}:{gtype}"] += 1
        summary_counts["by_split_and_label"][f"{split}:{label_name}"] += 1
        dur_stats[label_name].append(float(r["clip_ghunnah_dur_ms"]))

    csv_path = output_dir / "metadata.csv"
    fieldnames = list(metadata_rows[0].keys()) if metadata_rows else []
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metadata_rows)

    jsonl_path = output_dir / "manifest.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in metadata_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "total_base_ghunnahs": total_base,
        "total_clips": len(metadata_rows),
        "sample_rate": SAMPLE_RATE,
        "context_sec": context_sec,
        "ghunnah_division": {
            "normal": "4 parts [p1, p2, p3, p4] (first=2, total=4, 1.0x)",
            "double_1": "[(p1+p2)x2, p3, p4] (first=4, total=6, 1.5x)",
            "first_6": "[(p1+p2)x3, p3, p4] (first=6, total=8, 2.0x)",
            "double_2": "[(p1+p2)x4, p3, p4] (first=8, total=10, 2.5x)",
        },
        "counts": {k: dict(v) for k, v in summary_counts.items()},
        "ghunnah_duration_ms_stats": {
            label: {
                "mean": round(float(np.mean(vals)), 2),
                "std": round(float(np.std(vals)), 2),
                "min": round(float(np.min(vals)), 2),
                "p50": round(float(np.median(vals)), 2),
                "max": round(float(np.max(vals)), 2),
            }
            for label, vals in dur_stats.items()
        },
        "elapsed_seconds": round(elapsed_seconds, 2),
    }
    summary_path = output_dir / "dataset_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nDone in {summary['elapsed_seconds']}s!")
    print(f"Saved {len(metadata_rows)} clips to: {output_dir}")
    print(f"Summary written to: {summary_path}")


def add_missing_variants_to_existing(
    output_dir: Path, context_sec: float, overwrite: bool = False
) -> None:
    """Synthesize any missing variants (e.g. first_6) directly from existing normal WAVs."""
    t0 = time.time()
    csv_path = output_dir / "metadata.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Existing metadata.csv not found: {csv_path}")

    with open(csv_path, encoding="utf-8-sig") as f:
        existing_rows = list(csv.DictReader(f))

    by_base: dict[str, dict[str, dict]] = defaultdict(dict)
    base_order: list[str] = []
    for r in existing_rows:
        bid = r["base_id"]
        if bid not in by_base:
            base_order.append(bid)
        by_base[bid][r["label_name"]] = r

    for _, label_name, _, _, _ in VARIANTS:
        (output_dir / "audio" / label_name).mkdir(parents=True, exist_ok=True)

    int_cols = {"label_id", "first_parts", "total_parts", "sura_idx", "aya_idx", "sample_rate"}
    float_cols = {
        "ghunnah_scale",
        "align_logprob",
        "orig_ghunnah_start_sec",
        "orig_ghunnah_end_sec",
        "orig_ghunnah_dur_ms",
        "clip_ghunnah_start_sec",
        "clip_ghunnah_end_sec",
        "clip_ghunnah_dur_ms",
        "clip_dur_sec",
    }

    def normalize_row(r: dict, label_id: int) -> dict:
        out = {}
        for k, v in r.items():
            if k == "label_id":
                out[k] = label_id
            elif k in int_cols:
                out[k] = int(v)
            elif k in float_cols:
                out[k] = float(v)
            else:
                out[k] = v
        return out

    new_rows: list[dict] = []
    created_count = 0
    for bid in base_order:
        variants_map = by_base[bid]
        normal_row = variants_map["normal"]
        normal_wav = None
        cg_start = int(round(float(normal_row["clip_ghunnah_start_sec"]) * SAMPLE_RATE))
        cg_end = int(round(float(normal_row["clip_ghunnah_end_sec"]) * SAMPLE_RATE))

        for label_id, label_name, n_rep, first_parts, total_parts in VARIANTS:
            keep_existing = (not overwrite) or label_name == "normal"
            if keep_existing and label_name in variants_map and (output_dir / variants_map[label_name]["rel_path"]).exists():
                new_rows.append(normalize_row(variants_map[label_name], label_id))
                continue

            if normal_wav is None:
                normal_wav, sr = sf.read(output_dir / normal_row["rel_path"], dtype="float32")
                if sr != SAMPLE_RATE:
                    raise ValueError(f"Unexpected sample rate {sr} in {normal_row['rel_path']}")

            clip, new_gs, new_ge = synthesize_ghunnah_variant(
                wav=normal_wav,
                g_start=cg_start,
                g_end=cg_end,
                win_start=0,
                win_end=len(normal_wav),
                n_repeats_first_half=n_rep,
                sr=SAMPLE_RATE,
            )
            peak = float(np.max(np.abs(clip))) if len(clip) else 0.0
            if peak > 0.999:
                clip = clip * (0.999 / peak)

            clip_id = f"{bid}__{label_name}"
            rel_path = f"audio/{label_name}/{clip_id}.wav"
            sf.write(str(output_dir / rel_path), clip, SAMPLE_RATE, subtype="PCM_16")
            created_count += 1

            clip_g_dur_ms = (new_ge - new_gs) * 1000.0 / SAMPLE_RATE
            row = normalize_row(normal_row, label_id)
            row.update(
                {
                    "clip_id": clip_id,
                    "label_id": label_id,
                    "label_name": label_name,
                    "first_parts": first_parts,
                    "total_parts": total_parts,
                    "ghunnah_scale": round(total_parts / 4.0, 2),
                    "rel_path": rel_path,
                    "clip_ghunnah_start_sec": round(new_gs / SAMPLE_RATE, 4),
                    "clip_ghunnah_end_sec": round(new_ge / SAMPLE_RATE, 4),
                    "clip_ghunnah_dur_ms": round(clip_g_dur_ms, 2),
                    "clip_dur_sec": round(len(clip) / SAMPLE_RATE, 4),
                }
            )
            new_rows.append(row)

    print(f"Synthesized {created_count} new clips from {len(base_order)} existing base ghunnahs.")
    write_manifests_and_summary(
        output_dir=output_dir,
        metadata_rows=new_rows,
        total_base=len(base_order),
        context_sec=context_sec,
        elapsed_seconds=time.time() - t0,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Build Quranic Ghunnah duration dataset (normal / double_1 / first_6 / double_2)."
    )
    parser.add_argument(
        "--overwrite-variants",
        action="store_true",
        help="With --add-missing-variants: re-synthesize all non-normal variants from normal WAVs.",
    )
    parser.add_argument(
        "--add-missing-variants",
        action="store_true",
        help="Synthesize missing variants directly from existing normal WAVs in --output-dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "ghunnah_dataset",
        help="Directory to write audio clips, metadata.csv, manifest.jsonl, and summary.",
    )
    parser.add_argument(
        "--total-base",
        type=int,
        default=1500,
        help="Total base ghunnah examples across all mushafs (default: 1500 -> 4500 clips).",
    )
    parser.add_argument(
        "--moshafs",
        nargs="+",
        default=["moshaf_0.0", "moshaf_1.0"],
        help="Locally cached mushaf configs from obadx/muaalem-annotated-v3.",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="obadx/muaalem-model-v3_2",
        help="Locally cached Muaalem CTC model for forced alignment.",
    )
    parser.add_argument(
        "--context-sec",
        type=float,
        default=0.6,
        help="Context audio seconds before and after the ghunnah (default: 0.6s).",
    )
    parser.add_argument("--min-ghunnah-ms", type=float, default=160.0)
    parser.add_argument("--max-ghunnah-ms", type=float, default=1250.0)
    parser.add_argument("--min-align-logprob", type=float, default=-1.5)
    parser.add_argument("--oversample-factor", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()

    if args.add_missing_variants:
        add_missing_variants_to_existing(
            args.output_dir, args.context_sec, overwrite=args.overwrite_variants
        )
        return

    t0 = time.time()
    snapshot_dir = find_dataset_snapshot()
    print(f"Using cached dataset snapshot: {snapshot_dir}")
    print(f"Device: {args.device} | Target base ghunnahs: {args.total_base}")

    per_moshaf = args.total_base // len(args.moshafs)
    target_per_type = per_moshaf // len(GHUNNAH_TYPES)
    if target_per_type * len(GHUNNAH_TYPES) * len(args.moshafs) != args.total_base:
        print(
            f"Note: adjusting target_per_type={target_per_type} -> "
            f"exact base count = {target_per_type * len(GHUNNAH_TYPES) * len(args.moshafs)}"
        )

    print("Loading Muaalem v3.2 model for CTC forced alignment...")
    model, proc, vocab, dtype = load_muaalem_aligner(args.model_id, args.device)

    all_accepted: list[dict] = []
    for m_idx, moshaf_cfg in enumerate(args.moshafs):
        rng = random.Random(args.seed + m_idx * 1009)
        print(
            f"\nScanning {moshaf_cfg} for stratified candidates "
            f"(target={target_per_type}/type x {len(GHUNNAH_TYPES)} types)..."
        )
        primary_cands, backup_cands = scan_candidates(
            snapshot_dir=snapshot_dir,
            moshaf_config=moshaf_cfg,
            target_per_type=target_per_type,
            oversample_factor=args.oversample_factor,
            rng=rng,
        )
        print(
            f"  Primary pool: {len(primary_cands)} | Backup pool: {len(backup_cands)} "
            f"across {len(GHUNNAH_TYPES)} types"
        )
        accepted = align_and_collect_for_moshaf(
            primary_candidates=primary_cands,
            backup_candidates=backup_cands,
            target_per_type=target_per_type,
            model=model,
            proc=proc,
            vocab=vocab,
            device=args.device,
            dtype=dtype,
            context_sec=args.context_sec,
            min_ghunnah_ms=args.min_ghunnah_ms,
            max_ghunnah_ms=args.max_ghunnah_ms,
            min_align_logprob=args.min_align_logprob,
            batch_size=args.batch_size,
        )
        all_accepted.extend(accepted)

    # Free GPU memory before writing files.
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"\nTotal accepted base ghunnahs: {len(all_accepted)}")
    group_to_split = assign_group_splits(all_accepted, seed=args.seed)

    # Prepare output directories.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for _, label_name, _, _, _ in VARIANTS:
        (args.output_dir / "audio" / label_name).mkdir(parents=True, exist_ok=True)

    metadata_rows: list[dict] = []
    summary_counts = {
        "by_label": Counter(),
        "by_split": Counter(),
        "by_moshaf": Counter(),
        "by_ghunnah_type": Counter(),
        "by_moshaf_and_type": Counter(),
        "by_split_and_label": Counter(),
    }
    dur_stats: dict[str, list[float]] = defaultdict(list)

    for base_idx, item in enumerate(all_accepted):
        cand: GhunnahCandidate = item["cand"]
        wav: np.ndarray = item["wav"]
        g_start: int = item["g_start"]
        g_end: int = item["g_end"]
        win_start: int = item["win_start"]
        win_end: int = item["win_end"]

        moshaf_tag = cand.moshaf_config.replace(".", "_")
        base_id = f"{base_idx:04d}_{moshaf_tag}_{cand.segment_index}_{cand.ghunnah_type}"
        split = group_to_split[(cand.sura_idx, cand.aya_idx)]

        for label_id, label_name, n_rep, first_parts, total_parts in VARIANTS:
            clip, cg_start, cg_end = synthesize_ghunnah_variant(
                wav=wav,
                g_start=g_start,
                g_end=g_end,
                win_start=win_start,
                win_end=win_end,
                n_repeats_first_half=n_rep,
                sr=SAMPLE_RATE,
            )
            # Soft peak safety clip only if > 0.999.
            peak = float(np.max(np.abs(clip))) if len(clip) else 0.0
            if peak > 0.999:
                clip = clip * (0.999 / peak)

            clip_id = f"{base_id}__{label_name}"
            rel_path = f"audio/{label_name}/{clip_id}.wav"
            out_path = args.output_dir / rel_path
            sf.write(str(out_path), clip, SAMPLE_RATE, subtype="PCM_16")

            clip_g_dur_ms = (cg_end - cg_start) * 1000.0 / SAMPLE_RATE
            row_meta = {
                "clip_id": clip_id,
                "base_id": base_id,
                "split": split,
                "label_id": label_id,
                "label_name": label_name,
                "first_parts": first_parts,
                "total_parts": total_parts,
                "ghunnah_scale": round(total_parts / 4.0, 2),
                "rel_path": rel_path,
                "moshaf_config": cand.moshaf_config,
                "reciter_english_name": cand.reciter_english_name,
                "reciter_arabic_name": cand.reciter_arabic_name,
                "segment_index": cand.segment_index,
                "sura_idx": cand.sura_idx,
                "aya_idx": cand.aya_idx,
                "ghunnah_type": cand.ghunnah_type,
                "ghunnah_phonemes": cand.ghunnah_phonemes,
                "ghunnah_consonant": cand.ghunnah_consonant,
                "align_logprob": round(item["align_logprob"], 5),
                "orig_ghunnah_start_sec": round(g_start / SAMPLE_RATE, 4),
                "orig_ghunnah_end_sec": round(g_end / SAMPLE_RATE, 4),
                "orig_ghunnah_dur_ms": round(item["orig_dur_ms"], 2),
                "clip_ghunnah_start_sec": round(cg_start / SAMPLE_RATE, 4),
                "clip_ghunnah_end_sec": round(cg_end / SAMPLE_RATE, 4),
                "clip_ghunnah_dur_ms": round(clip_g_dur_ms, 2),
                "clip_dur_sec": round(len(clip) / SAMPLE_RATE, 4),
                "sample_rate": SAMPLE_RATE,
                "uthmani": cand.uthmani,
                "phonemes": cand.phonemes,
            }
            metadata_rows.append(row_meta)

    write_manifests_and_summary(
        output_dir=args.output_dir,
        metadata_rows=metadata_rows,
        total_base=len(all_accepted),
        context_sec=args.context_sec,
        elapsed_seconds=time.time() - t0,
    )


if __name__ == "__main__":
    main()
