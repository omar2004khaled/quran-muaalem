"""Stage 4 Resumable Full-Scale Generator (2,000 Matched Pairs / 4,000 Samples)."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import random
import shutil
import sys
import time
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from align_audio import TARGET_SR, MuaalemForcedAligner, compute_meem_acoustics, decode_audio_bytes, snap_to_zero_crossing
from build_stage4_reports import build_all_reports
from extract_segments import (
    apply_matched_crop_after_splice,
    compute_crop_window,
    compute_speaking_rate_pps,
    detect_ikhfa_acoustic_bounds,
    detect_izhar_acoustic_bounds,
    extract_prev2_phonemes,
    get_artic_class,
    tempo_target_ikhfa_ms,
    trim_ikhfa_bounds_for_target,
)
from generate_correct import generate_correct_sample
from generate_incorrect import generate_incorrect_sample
from hf_parquet_io import fetch_rows_with_audio_from_rg
from quran_muaalem.decode import phonemes_level_greedy_decode
from quran_muaalem.modeling.vocab import SIFAT_ATTR_TO_ARABIC
from stage4_validation import validate_pair_atomic_stage4, validate_sample_stage4
from validate_samples import align_junction_and_context_cer

BASE_DIR = Path(r"E:\Muaalem_Tajweed_Dataset")
DATA_META_DIR = BASE_DIR / "dataset_metadata"
OUT_META_DIR = BASE_DIR / "metadata"
STAGE4_DIR = BASE_DIR / "stage4_dataset"
AUDIO_DIR = STAGE4_DIR / "audio"
ORIG_AYAHS_DIR = STAGE4_DIR / "original_ayahs"
ORIG_CROPS_DIR = STAGE4_DIR / "original_crops"
EXTRACTED_IZHAR_DIR = STAGE4_DIR / "extracted_segments" / "izhar"
EXTRACTED_IKHFA_DIR = STAGE4_DIR / "extracted_segments" / "ikhfa"
CHECKPOINT_DIR = STAGE4_DIR / "checkpoints"
REJECTED_STAGE4_DIR = STAGE4_DIR / "rejected_samples"
DIAG_REJECT_DIR = REJECTED_STAGE4_DIR / "diagnostic_wavs"
LOG_DIR = BASE_DIR / "logs"

CLEAN_OCC_CACHE = CHECKPOINT_DIR / "clean_occurrences.parquet"
SAMPLES_JSONL = CHECKPOINT_DIR / "accepted_samples.jsonl"
PAIRS_JSONL = CHECKPOINT_DIR / "accepted_pairs.jsonl"
REJECTIONS_JSONL = CHECKPOINT_DIR / "rejections.jsonl"
STATE_JSON = CHECKPOINT_DIR / "stage4_state.json"

SEED = 2026
CF_MS = 20.0
ALLOWED_PREV2 = ("هُ", "كُ", "تُ", "هِ", "ءَ", "صِ", "لَ")
MAX_DIAG_REJECT_WAVS = 40

# Balanced 24-moshaf / 20-reciter plan summing to 2,000 pairs (400 W / 1,200 P / 400 A)
MOSHAF_QUOTA_PLAN: list[tuple[str, int, int, int]] = [
    ("0.0", 15, 45, 15),   # Al-Husari Murattal Qasr (75)
    ("12.0", 19, 57, 19),  # Mohammed Ayoub (95)
    ("24.0", 19, 57, 19),  # Khalifa A-Tunaiji (95)
    ("8.0", 19, 57, 19),   # Ali Al-Hudhaify (95)
    ("3.0", 19, 57, 19),   # Mahmoud Ali Al-Banna (95)
    ("1.0", 19, 57, 19),   # Mohammed Sidiq Al-Minshawi (95)
    ("2.1", 19, 57, 19),   # Abdul Basit Murattal (95)
    ("27.0", 19, 57, 19),  # Ahmed Al-Rozayky (95)
    ("30.0", 19, 57, 19),  # Ali Haggag Al-Swisie (95)
    ("22.0", 19, 57, 19),  # Ahmed Khalil Shaheen (95)
    ("4.0", 19, 57, 19),   # Mustafa Ismail (95)
    ("11.0", 19, 57, 19),  # Abdel Rashid Soufi (95)
    ("19.0", 19, 57, 19),  # Mishary Rashid Al-Fasi (95)
    ("29.0", 19, 57, 19),  # Ahmed Neanea (95)
    ("5.0", 19, 57, 19),   # Ahmed Mohamed Amer (95)
    ("0.3", 9, 27, 9),     # Al-Husari Muallim (45)
    ("0.1", 9, 27, 9),     # Al-Husari Above Murattal (45)
    ("9.0", 19, 57, 19),   # Mahmoud Abdel-Hakam (95)
    ("7.0", 19, 57, 19),   # Ahmed Issa Al-Ma'srawi (95)
    ("13.0", 19, 57, 19),  # Ibrahim Al-Akhdar (95)
    ("28.0", 19, 57, 19),  # Ahmed Mohammed Slamah (95)
    ("25.0", 11, 33, 11),  # Yasser Slama Hadr (55)
    ("0.2", 7, 21, 7),     # Al-Husari Mujawad (35)
    ("2.0", 7, 21, 7),     # Abdul Basit Mujawad (35)
]

SPILLOVER_MOSHAF_ORDER = [
    "12.0", "24.0", "8.0", "3.0", "0.0", "1.0", "2.1", "22.0",
    "13.0", "27.0", "19.0", "30.0", "11.0", "5.0", "29.0", "4.0",
]


def setup_logging(resume: bool) -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / "run_stage4_generation.log"
    logger = logging.getLogger("stage4_generator")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, mode="a" if resume else "w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def assign_ayah_split(source_ayah: str) -> str:
    """Deterministic Ayah-grouped 80/10/10 train/val/test split (zero Ayah leakage)."""
    bucket = zlib.crc32(str(source_ayah).encode("utf-8")) % 10
    if bucket < 8:
        return "train"
    if bucket == 8:
        return "val"
    return "test"


def load_clean_occurrences(logger: logging.Logger) -> pd.DataFrame:
    """Load or build cached Stage 4 clean occurrence index excluding Stage 3 targets."""
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    if CLEAN_OCC_CACHE.exists():
        df = pd.read_parquet(CLEAN_OCC_CACHE)
        df["moshaf_id"] = df["moshaf_id"].astype(str)
        df["segment_index"] = df["segment_index"].astype(str)
        logger.info("Loaded cached clean_occurrences.parquet (%d rows).", len(df))
        return df

    t0 = time.time()
    occ_df = pd.read_csv(
        DATA_META_DIR / "tajweed_occurrences.csv",
        dtype={"moshaf_id": str, "segment_index": str},
    )
    clean_df = occ_df[
        (occ_df["is_clean_segment"] == True)
        & (occ_df["phoneme_verified"] == True)
        & (occ_df["meem_mokhfah"] == "ikhfaa")
        & (occ_df["is_single_ayah"] == True)
        & (occ_df["duration_seconds"] >= 1.5)
        & (occ_df["duration_seconds"] <= 28.0)
    ].copy()

    proto_csv = OUT_META_DIR / "prototype_samples.csv"
    if proto_csv.exists():
        proto_df = pd.read_csv(proto_csv)
        proto_src_occs = set(proto_df["source_occurrence_id"].astype(str))
        before = len(clean_df)
        clean_df = clean_df[~clean_df["occurrence_id"].astype(str).isin(proto_src_occs)].copy()
        logger.info("Excluded %d Stage 3 prototype source occurrences.", before - len(clean_df))

    clean_df["prev2_ph"] = [
        extract_prev2_phonemes(ph, idx)
        for ph, idx in zip(clean_df["phonemes_nospace"], clean_df["phoneme_idx"])
    ]
    clean_df["speaking_rate_pps"] = [
        compute_speaking_rate_pps(ph, dur)
        for ph, dur in zip(clean_df["phonemes_nospace"], clean_df["duration_seconds"])
    ]
    clean_df["ayah_key"] = clean_df["sura_idx"].astype(str) + ":" + clean_df["aya_idx"].astype(str)
    clean_df = clean_df[clean_df["prev2_ph"].isin(ALLOWED_PREV2)].copy()
    clean_df.to_parquet(CLEAN_OCC_CACHE, index=False)
    logger.info("Built clean_occurrences.parquet (%d rows) in %.1fs.", len(clean_df), time.time() - t0)
    return clean_df


def _append_jsonl(path: Path, records: list[dict]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        fh.flush()


def _save_state_atomic(state: dict) -> None:
    STATE_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, STATE_JSON)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                out.append(json.loads(s))
    return out


def _reconcile_orphan_wavs_on_resume(prev_samples: list[dict], logger: logging.Logger) -> None:
    """Remove Stage 4 candidate WAVs not referenced in checkpointed accepted_samples.jsonl."""
    valid_paths: set[str] = set()
    for r in prev_samples:
        for k in ("audio_path", "orig_crop_path", "extracted_target_path", "extracted_donor_path"):
            val = r.get(k)
            if val:
                valid_paths.add(str(Path(val).resolve()))
    removed = 0
    for folder in (AUDIO_DIR, ORIG_CROPS_DIR, EXTRACTED_IZHAR_DIR, EXTRACTED_IKHFA_DIR):
        if not folder.exists():
            continue
        for wav in folder.rglob("*.wav"):
            if str(wav.resolve()) not in valid_paths:
                try:
                    wav.unlink()
                    removed += 1
                except OSError:
                    pass
    if removed:
        logger.info("Reconciled resume state: unlinked %d orphan Stage 4 WAV files.", removed)


def _clean_partial_stage4(logger: logging.Logger) -> None:
    """Reset Stage 4 folder cleanly when running without --resume (keeps Stage 3 untouched)."""
    for sub in (AUDIO_DIR, ORIG_AYAHS_DIR, ORIG_CROPS_DIR, EXTRACTED_IZHAR_DIR, EXTRACTED_IKHFA_DIR, REJECTED_STAGE4_DIR):
        if sub.exists():
            shutil.rmtree(sub)
    for f in (SAMPLES_JSONL, PAIRS_JSONL, REJECTIONS_JSONL, STATE_JSON):
        if f.exists():
            f.unlink()
    logger.info("Cleared prior Stage 4 outputs for fresh run (Stage 3 files untouched).")


def _ordered_needed_types(rem_bag: dict[str, int], done_bag: dict[str, int], quota_bag: dict[str, int], pair_idx: int) -> list[str]:
    """Order needed sample_types dynamically to match ~20/60/20% without head-of-line blocking."""
    avail = [st for st, n in rem_bag.items() if n > 0]
    cycle_tie = {"phrase_level": 0, "word_level": 1, "ayah_level": 2}
    if pair_idx % 5 in (1, 3):
        cycle_tie = {"word_level": 0, "ayah_level": 1, "phrase_level": 2}
    avail.sort(
        key=lambda st: (
            done_bag[st] / max(1, quota_bag[st]),
            cycle_tie[st],
        )
    )
    return avail


def rank_moshaf_rgs(sub_df: pd.DataFrame, fetched_rg_keys: set[str]) -> list[tuple[str, int]]:
    """Rank unfetched (parquet_file, row_group_idx) pairs by Ikhfa donor density & Ayah coverage."""
    mid = str(sub_df["moshaf_id"].iloc[0])
    scored = []
    for (pfile, rg_idx), g in sub_df.groupby(["parquet_file", "row_group_idx"]):
        key = f"{mid}|{pfile}|{int(rg_idx)}"
        if key in fetched_rg_keys:
            continue
        ik = g[g["rule"] == "ikhfa_shafawi"]
        iz = g[(g["rule"] == "izhar_shafawi") & (g["segment_word_count"] >= 3)]
        n_ik = len(ik)
        if n_ik < 2 or len(iz) < 8:
            continue
        n_full = int(iz["is_full_ayah"].sum())
        n_non_hu_ik = int((ik["prev2_ph"] != "هُ").sum())
        score = n_ik * 12.0 + n_non_hu_ik * 6.0 + min(n_full, 30) * 1.5 + min(len(iz), 60) * 0.1
        scored.append((score, str(pfile), int(rg_idx)))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [(pf, rg) for _, pf, rg in scored]


def select_rg_candidates(
    sub_df: pd.DataFrame,
    rg_pair: tuple[str, int],
    used_moshaf_ayahs: set[tuple[str, str]],
    global_ayah_counts: Counter,
    iz_limit: int = 50,
) -> tuple[list[dict], list[dict]]:
    """Keep all clean Ikhfa donors and up to 50 stratified Izhar candidates from an RG."""
    pool = sub_df[(sub_df["parquet_file"] == rg_pair[0]) & (sub_df["row_group_idx"] == rg_pair[1])]
    ik_pool = pool[pool["rule"] == "ikhfa_shafawi"].copy()
    iz_pool = pool[(pool["rule"] == "izhar_shafawi") & (pool["segment_word_count"] >= 3)].copy()

    selected_ik = [r.to_dict() for _, r in ik_pool.iterrows()]

    if not iz_pool.empty:
        iz_pool["global_cnt"] = [global_ayah_counts.get(ak, 0) for ak in iz_pool["ayah_key"]]
        iz_pool = iz_pool.sort_values(["global_cnt", "is_full_ayah", "segment_word_count"], ascending=[True, False, False])

    selected_iz: list[dict] = []
    seen_occ: set[str] = set()
    mid = str(sub_df["moshaf_id"].iloc[0])

    def take_from(df_sub: pd.DataFrame, cap: int) -> None:
        taken = 0
        for _, row in df_sub.iterrows():
            if len(selected_iz) >= iz_limit or taken >= cap:
                break
            oid = str(row["occurrence_id"])
            if oid in seen_occ:
                continue
            seen_occ.add(oid)
            selected_iz.append(row.to_dict())
            taken += 1

    # Prioritize full-ayah & rarer prev2 contexts first, then labial/non-labial general Izhar
    take_from(iz_pool[(iz_pool["is_full_ayah"] == True) & (~iz_pool["ayah_key"].map(lambda a: (mid, a) in used_moshaf_ayahs))], 20)
    take_from(iz_pool[iz_pool["prev2_ph"].isin(["هِ", "تُ", "ءَ", "صِ", "لَ"])], 14)
    take_from(iz_pool[(iz_pool["is_labial_next"] == True)], 10)
    take_from(iz_pool[(iz_pool["is_labial_next"] == False)], 10)
    take_from(iz_pool, iz_limit - len(selected_iz))
    return selected_iz, selected_ik


def _fetch_rg_with_retry(
    rg_pair: tuple[str, int],
    row_indices: list[int],
    logger: logging.Logger,
) -> tuple[dict[int, dict], dict]:
    waits = (5.0, 15.0, 30.0)
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            return fetch_rows_with_audio_from_rg(
                rg_pair[0], rg_pair[1], row_indices, extra_columns=["phonemes"]
            )
        except Exception as exc:
            last_exc = exc
            logger.warning(
                "  Retry %d/3 fetching %s RG %d: %s: %s",
                attempt + 1,
                rg_pair[0],
                rg_pair[1],
                type(exc).__name__,
                exc,
            )
            time.sleep(waits[attempt])
    raise RuntimeError(f"Failed fetching {rg_pair}: {last_exc}") from last_exc


def _align_occurrence_on_cached_probs(
    wave: np.ndarray,
    ph_probs: torch.Tensor,
    log_probs: torch.Tensor,
    ghonna_all: torch.Tensor,
    shidda_all: torch.Tensor,
    greedy_ph: str,
    aligner: MuaalemForcedAligner,
    rec: dict,
) -> dict:
    """Run CPU forced_align for one occurrence reusing cached GPU utterance posteriors."""
    num_frames = int(log_probs.shape[1])
    audio_dur = len(wave) / float(TARGET_SR)
    frame_dur = audio_dur / num_frames
    phonemes_nospace = str(rec["phonemes_nospace"])
    phoneme_idx = int(rec["phoneme_idx"])
    phoneme_span_len = int(rec["phoneme_span_len"])

    target_ids = [aligner.ph_vocab[ch] for ch in phonemes_nospace]
    if any(tid <= 0 for tid in target_ids):
        raise ValueError("Found blank/unknown phoneme token in reference sequence")
    if num_frames < len(target_ids):
        raise ValueError(f"Frame count T={num_frames} shorter than targets L={len(target_ids)}")

    targets_tensor = torch.tensor([target_ids], dtype=torch.int32)
    aligned_tokens, aligned_scores = F.forced_align(log_probs, targets_tensor, blank=0)
    spans = F.merge_tokens(aligned_tokens[0], aligned_scores[0].exp())
    if len(spans) != len(target_ids) or [s.token for s in spans] != target_ids:
        raise RuntimeError(f"Forced alignment span mismatch: got {len(spans)} vs expected {len(target_ids)}")

    meem_spans = spans[phoneme_idx : phoneme_idx + phoneme_span_len]
    m_start_frame = int(meem_spans[0].start)
    m_end_frame = int(meem_spans[-1].end)
    prev_span = spans[phoneme_idx - 1] if phoneme_idx > 0 else None
    next_span = spans[phoneme_idx + phoneme_span_len] if (phoneme_idx + phoneme_span_len) < len(spans) else None

    raw_start_sec = m_start_frame * frame_dur
    raw_end_sec = m_end_frame * frame_dur
    zcr_start_smp = snap_to_zero_crossing(wave, int(round(raw_start_sec * TARGET_SR)), max_shift_samples=160)
    zcr_end_smp = snap_to_zero_crossing(wave, int(round(raw_end_sec * TARGET_SR)), max_shift_samples=160)
    if zcr_end_smp <= zcr_start_smp:
        zcr_start_smp = int(round(raw_start_sec * TARGET_SR))
        zcr_end_smp = int(round(raw_end_sec * TARGET_SR))

    f0 = max(0, m_start_frame)
    f1 = min(num_frames, max(f0 + 1, m_end_frame))
    id_meem = aligner.ph_vocab["م"]
    id_ikhfa = aligner.ph_vocab["۾"]
    g_mag_id = aligner.tokenizer.vocab["ghonna"][SIFAT_ATTR_TO_ARABIC["maghnoon"]]
    s_bet_id = aligner.tokenizer.vocab["shidda_or_rakhawa"][SIFAT_ATTR_TO_ARABIC["between"]]
    s_rik_id = aligner.tokenizer.vocab["shidda_or_rakhawa"][SIFAT_ATTR_TO_ARABIC["rikhw"]]

    acoustics = compute_meem_acoustics(wave[zcr_start_smp:zcr_end_smp], TARGET_SR)
    return {
        "audio_duration_sec": round(audio_dur, 4),
        "num_frames": num_frames,
        "frame_duration_sec": frame_dur,
        "prev_phoneme": aligner.id_to_ph[prev_span.token] if prev_span else None,
        "prev_start_sec": round(prev_span.start * frame_dur, 4) if prev_span else None,
        "prev_end_sec": round(prev_span.end * frame_dur, 4) if prev_span else None,
        "meem_token": "".join(aligner.id_to_ph[s.token] for s in meem_spans),
        "meem_start_frame": m_start_frame,
        "meem_end_frame": m_end_frame,
        "meem_start_sec_raw": round(raw_start_sec, 4),
        "meem_end_sec_raw": round(raw_end_sec, 4),
        "next_phoneme": aligner.id_to_ph[next_span.token] if next_span else None,
        "next_start_sec": round(next_span.start * frame_dur, 4) if next_span else None,
        "next_end_sec": round(next_span.end * frame_dur, 4) if next_span else None,
        "meem_alignment_confidence": round(float(np.mean([s.score for s in meem_spans])), 4),
        "acoustics": acoustics,
        "unforced_posteriors_on_window": {
            "p_meem_mean": round(float(ph_probs[0, f0:f1, id_meem].mean()), 4),
            "p_ikhfa_mean": round(float(ph_probs[0, f0:f1, id_ikhfa].mean()), 4),
            "p_meem_max": round(float(ph_probs[0, f0:f1, id_meem].max()), 4),
            "p_ikhfa_max": round(float(ph_probs[0, f0:f1, id_ikhfa].max()), 4),
            "p_ghonna_maghnoon_mean": round(float(ghonna_all[f0:f1, g_mag_id].mean()), 4),
            "p_shidda_between_mean": round(float(shidda_all[f0:f1, s_bet_id].mean()), 4),
            "p_shidda_rikhw_mean": round(float(shidda_all[f0:f1, s_rik_id].mean()), 4),
        },
        "greedy_phonemes": greedy_ph,
        "greedy_phonemes_exact_match": greedy_ph == phonemes_nospace,
        "spans": [
            {"start": int(s.start), "end": int(s.end), "token": int(s.token), "score": float(s.score)}
            for s in spans
        ],
    }


def fetch_rg_chunk_network(
    rg_batch: list[tuple[tuple[str, int], list[dict], list[dict]]],
    logger: logging.Logger,
) -> tuple[list[tuple[tuple[str, int], dict[int, tuple[np.ndarray, str]], int, list[dict], list[dict]]], int]:
    """Fetch RGs in parallel and decode audio bytes so network+decode overlap GPU work."""
    def _fetch_one(
        item: tuple[tuple[str, int], list[dict], list[dict]],
    ) -> tuple[tuple[str, int], dict[int, tuple[np.ndarray, str]], int, list[dict], list[dict]]:
        rg_pair, iz_sl, ik_sl = item
        indices = sorted({int(r["row_in_rg"]) for r in (iz_sl + ik_sl)})
        if not indices:
            return rg_pair, {}, 0, iz_sl, ik_sl
        rows_map, st = _fetch_rg_with_retry(rg_pair, indices, logger)
        dec_map: dict[int, tuple[np.ndarray, str]] = {}
        for r_idx, val in rows_map.items():
            wave, _, _ = decode_audio_bytes(val["audio_bytes"], TARGET_SR)
            dec_map[int(r_idx)] = (wave, str(val["phonemes"]))
        return rg_pair, dec_map, int(st["bytes_transferred"]), iz_sl, ik_sl

    fetched_list: list[tuple[tuple[str, int], dict[int, tuple[np.ndarray, str]], int, list[dict], list[dict]]] = []
    with ThreadPoolExecutor(max_workers=min(4, len(rg_batch))) as pool:
        for res in pool.map(_fetch_one, rg_batch):
            fetched_list.append(res)
    total_bytes = sum(x[2] for x in fetched_list)
    return fetched_list, total_bytes


def align_and_extract_chunk(
    mid: str,
    fetched_list: list[tuple[tuple[str, int], dict[int, tuple[np.ndarray, str]], int, list[dict], list[dict]]],
    aligner: MuaalemForcedAligner,
    new_rejections: list[dict],
    logger: logging.Logger,
) -> tuple[list[dict], list[dict]]:
    """Run 1 GPU forward pass per unique utterance + CPU forced_align + parallel acoustic bounds."""
    decoded_jobs: list[tuple[dict, np.ndarray, str]] = []
    utterance_cache: dict[tuple[str, int, int], tuple[np.ndarray, str]] = {}

    for rg_pair, dec_map, tb, iz_sl, ik_sl in fetched_list:
        logger.info("  Fetched %s RG %d (%d rows) | %.2f MB", rg_pair[0], rg_pair[1], len(dec_map), tb / 1e6)
        for r_idx, tup in dec_map.items():
            utterance_cache[(rg_pair[0], rg_pair[1], int(r_idx))] = tup
        for rec in iz_sl:
            w, ph_sp = utterance_cache[(rg_pair[0], rg_pair[1], int(rec["row_in_rg"]))]
            rec["phonemes_spaced"] = ph_sp
            decoded_jobs.append((rec, w, "iz"))
        for rec in ik_sl:
            w, ph_sp = utterance_cache[(rg_pair[0], rg_pair[1], int(rec["row_in_rg"]))]
            rec["phonemes_spaced"] = ph_sp
            decoded_jobs.append((rec, w, "ik"))

    # 1 GPU forward pass per unique utterance (identical single-wave processor call as Stage 3)
    gpu_cache: dict[tuple[str, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str]] = {}
    with torch.no_grad():
        for key, (wave, _) in utterance_cache.items():
            features = aligner.processor([wave], sampling_rate=TARGET_SR, return_tensors="pt")
            features = {k: v.to(aligner.device, dtype=aligner.dtype) for k, v in features.items()}
            outs = aligner.model(**features, return_dict=False)[0]
            ph_probs = torch.softmax(outs["phonemes"].float().cpu(), dim=-1)
            log_probs = torch.log_softmax(outs["phonemes"].float().cpu(), dim=-1)
            greedy_ph = phonemes_level_greedy_decode(ph_probs, aligner.id_to_ph)[0].text
            ghonna_all = torch.softmax(outs["ghonna"].float().cpu(), dim=-1)[0]
            shidda_all = torch.softmax(outs["shidda_or_rakhawa"].float().cpu(), dim=-1)[0]
            gpu_cache[key] = (ph_probs, log_probs, ghonna_all, shidda_all, greedy_ph)

    aligned_iz: list[tuple[dict, np.ndarray, dict]] = []
    aligned_ik: list[tuple[dict, np.ndarray, dict]] = []
    for rec, wave, kind in decoded_jobs:
        key = (str(rec["parquet_file"]), int(rec["row_group_idx"]), int(rec["row_in_rg"]))
        ph_probs, log_probs, ghonna_all, shidda_all, greedy_ph = gpu_cache[key]
        try:
            al = _align_occurrence_on_cached_probs(
                wave, ph_probs, log_probs, ghonna_all, shidda_all, greedy_ph, aligner, rec
            )
            if kind == "iz":
                aligned_iz.append((rec, wave, al))
            else:
                aligned_ik.append((rec, wave, al))
        except Exception as exc:
            new_rejections.append(
                {
                    "stage": "align_izhar" if kind == "iz" else "align_ikhfa",
                    "moshaf_id": mid,
                    "pair_id": "",
                    "occurrence_id": rec["occurrence_id"],
                    "reason": f"{type(exc).__name__}:{exc}",
                }
            )

    def _bound_iz(item: tuple[dict, np.ndarray, dict]) -> tuple[dict, np.ndarray, dict, dict]:
        r, w, a = item
        return r, w, a, detect_izhar_acoustic_bounds(w, TARGET_SR, a)

    def _bound_ik(item: tuple[dict, np.ndarray, dict]) -> tuple[dict, np.ndarray, dict, dict]:
        r, w, a = item
        return r, w, a, detect_ikhfa_acoustic_bounds(w, TARGET_SR, a, target_dur_range_ms=(320.0, 1200.0))

    valid_iz: list[dict] = []
    valid_ik: list[dict] = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        for rec, wave, al, bounds in pool.map(_bound_iz, aligned_iz):
            if not bounds["valid"]:
                new_rejections.append(
                    {"stage": "extract_izhar", "moshaf_id": mid, "pair_id": "", "occurrence_id": rec["occurrence_id"], "reason": bounds["reason"]}
                )
                continue
            if bounds.get("f0_hz") is None:
                continue
            valid_iz.append(
                {
                    "rec": rec,
                    "wave": wave,
                    "align": al,
                    "bounds": bounds,
                    "prev2_ph": str(rec["prev2_ph"]),
                    "rate_pps": float(rec["speaking_rate_pps"]),
                    "next_artic": get_artic_class(str(rec["next_letter"])),
                }
            )
        for rec, wave, al, bounds in pool.map(_bound_ik, aligned_ik):
            if not bounds["valid"]:
                new_rejections.append(
                    {"stage": "extract_ikhfa", "moshaf_id": mid, "pair_id": "", "occurrence_id": rec["occurrence_id"], "reason": bounds["reason"]}
                )
                continue
            orig_p_ikh = float(al.get("unforced_posteriors_on_window", {}).get("p_ikhfa_max", 0.0))
            if orig_p_ikh < 0.90 or bounds.get("f0_hz") is None:
                continue
            valid_ik.append(
                {
                    "rec": rec,
                    "wave": wave,
                    "align": al,
                    "bounds": bounds,
                    "prev2_ph": str(rec["prev2_ph"]),
                    "rate_pps": float(rec["speaking_rate_pps"]),
                }
            )

    return valid_iz, valid_ik


def _compatible_donor_cost(target_item: dict, donor_item: dict, donor_bounds: dict) -> float | None:
    t_rec = target_item["rec"]
    d_rec = donor_item["rec"]
    if str(d_rec["ayah_key"]) == str(t_rec["ayah_key"]):
        return None
    if donor_item["prev2_ph"] != target_item["prev2_ph"]:
        return None

    rate_diff = abs(float(donor_item["rate_pps"]) - float(target_item["rate_pps"]))
    if rate_diff > 1.6:
        return None

    t_f0 = target_item["bounds"].get("f0_hz")
    d_f0 = donor_bounds.get("f0_hz")
    if not (t_f0 and d_f0 and float(t_f0) > 0 and float(d_f0) > 0):
        return None
    semi = abs(12.0 * math.log2(float(d_f0) / float(t_f0)))
    if semi > 1.6:
        return None

    t_rms = float(target_item["bounds"].get("rms_db", -20.0))
    d_rms = float(donor_bounds.get("rms_db", -20.0))
    rms_diff = abs(d_rms - t_rms)
    if rms_diff > 4.5:
        return None

    start_bleed = float(donor_bounds.get("start_mid_rms_diff_db", 0.0))
    if start_bleed > 2.3:
        return None

    return round(semi * 12.0 + rms_diff * 1.5 + rate_diff * 4.0 + max(0.0, start_bleed) * 3.0, 3)


def _rank_izhar_donors(pool: list[dict], target_item: dict, used_donor_occs: set[str]) -> list[tuple[float, dict]]:
    t_dur = float(target_item["bounds"]["duration_ms"])
    t_prev2 = target_item["prev2_ph"]
    t_ayah = str(target_item["rec"]["ayah_key"])
    t_rate = float(target_item["rate_pps"])
    ranked: list[tuple[float, dict]] = []
    for d in pool:
        if d["prev2_ph"] != t_prev2:
            continue
        if float(d["bounds"].get("low600_ratio", 0.0)) < 0.72:
            continue
        if str(d["rec"]["occurrence_id"]) in used_donor_occs:
            continue
        if str(d["rec"]["ayah_key"]) == t_ayah:
            continue
        if abs(float(d["rate_pps"]) - t_rate) > 1.6:
            continue
        if abs(float(d["bounds"]["duration_ms"]) - t_dur) > 65.0:
            continue
        cost = _compatible_donor_cost(target_item, d, d["bounds"])
        if cost is not None:
            ranked.append((cost, d))
    ranked.sort(key=lambda x: x[0])
    return ranked


def _rank_ikhfa_donors(
    pool: list[dict],
    target_item: dict,
    used_donor_occs: set[str],
    trimmed_cache: dict[tuple[str, float], dict] | None = None,
) -> list[tuple[float, dict]]:
    t_dur = float(target_item["bounds"]["duration_ms"])
    t_prev2 = target_item["prev2_ph"]
    t_ayah = str(target_item["rec"]["ayah_key"])
    t_rate = float(target_item["rate_pps"])
    cap_ms = tempo_target_ikhfa_ms(t_rate)[1]
    min_req_dur = max(320.0, 2.0 * t_dur)
    if cap_ms < min_req_dur:
        return []
    t_f0 = target_item["bounds"].get("f0_hz")
    t_rms = float(target_item["bounds"].get("rms_db", -20.0))
    ranked: list[tuple[float, dict]] = []

    for d in pool:
        if d["prev2_ph"] != t_prev2:
            continue
        d_occ = str(d["rec"]["occurrence_id"])
        if d_occ in used_donor_occs:
            continue
        if str(d["rec"]["ayah_key"]) == t_ayah:
            continue
        if abs(float(d["rate_pps"]) - t_rate) > 1.6:
            continue
        orig_p_ikh = float(d["align"].get("unforced_posteriors_on_window", {}).get("p_ikhfa_max", 0.0))
        if orig_p_ikh < 0.90:
            continue

        nat_dur = float(d["bounds"].get("natural_dur_ms", d["bounds"].get("duration_ms", 0.0)))
        if nat_dur <= cap_ms:
            trimmed_b = d["bounds"]
        else:
            # Conservative wide lossless pre-filters on pre-trim donor before running librosa.yin
            d_f0_pre = d["bounds"].get("f0_hz")
            if not (t_f0 and d_f0_pre and float(t_f0) > 0 and float(d_f0_pre) > 0):
                continue
            if abs(12.0 * math.log2(float(d_f0_pre) / float(t_f0))) > 2.5:
                continue
            if abs(float(d["bounds"].get("rms_db", -20.0)) - t_rms) > 6.5:
                continue
            if float(d["bounds"].get("low600_ratio", 0.0)) < 0.58:
                continue

            cache_key = (d_occ, cap_ms)
            if trimmed_cache is not None and cache_key in trimmed_cache:
                trimmed_b = trimmed_cache[cache_key]
            else:
                trimmed_b = trim_ikhfa_bounds_for_target(
                    wave=d["wave"],
                    sr=TARGET_SR,
                    donor_bounds=d["bounds"],
                    next_start_sec=d["align"].get("next_start_sec"),
                    target_speaking_rate_pps=t_rate,
                )
                if trimmed_cache is not None:
                    trimmed_cache[cache_key] = trimmed_b

        if not trimmed_b.get("valid"):
            continue
        if float(trimmed_b.get("low600_ratio", 0.0)) < 0.72:
            continue
        if float(trimmed_b["duration_ms"]) < min_req_dur:
            continue
        if float(trimmed_b.get("baa_margin_ms") or 0.0) < 120.0:
            continue
        if float(trimmed_b.get("interior_cent_std_hz", 0.0)) > 140.0:
            continue
        if float(trimmed_b.get("tail_mid_rms_diff_db", 0.0)) < -3.5:
            continue
        tail_cent = float(trimmed_b.get("tail_mid_cent_diff_hz", 0.0))
        if not (-115.0 <= tail_cent <= 135.0):
            continue

        cost = _compatible_donor_cost(target_item, d, trimmed_b)
        if cost is None:
            continue
        d_copy = dict(d)
        d_copy["bounds"] = trimmed_b
        ranked.append((cost, d_copy))
    ranked.sort(key=lambda x: x[0])
    return ranked


def rank_joint_candidates(
    mid: str,
    valid_iz_items: list[dict],
    valid_ik_items: list[dict],
    slot: dict,
    used_moshaf_ayahs: set[tuple[str, str]],
    used_donor_occs: set[str],
    used_target_occs: set[str],
    global_ayah_counts: Counter,
    trimmed_cache: dict[tuple[str, float], dict] | None = None,
    bad_targets: set[tuple[str, str]] | None = None,
    bad_targets_perm: set[tuple[str, str]] | None = None,
) -> list[dict]:
    cf_edge_guard = 640
    st = slot["sample_type"]
    pre_cands: list[tuple[float, dict]] = []
    for t_item in valid_iz_items:
        rec = t_item["rec"]
        occ_id = str(rec["occurrence_id"])
        if occ_id in used_target_occs:
            continue
        if bad_targets is not None and (occ_id, st) in bad_targets:
            continue
        if bad_targets_perm is not None and (occ_id, st) in bad_targets_perm:
            continue
        ak = str(rec["ayah_key"])
        if (mid, ak) in used_moshaf_ayahs:
            continue
        if st == "ayah_level" and not bool(rec["is_full_ayah"]):
            continue
        if str(rec["phonemes_spaced"]).replace(" ", "") != str(rec["phonemes_nospace"]):
            continue
        ts0 = int(t_item["bounds"]["start_sample"])
        ts1 = int(t_item["bounds"]["end_sample"])
        if ts0 < cf_edge_guard or ts1 + cf_edge_guard > len(t_item["wave"]):
            continue

        slot_score = -15.0 * float(global_ayah_counts.get(ak, 0))
        if t_item["prev2_ph"] in slot["prefer_prev2"]:
            slot_score += 20.0
        if bool(rec["is_labial_next"]) == bool(slot["prefer_labial"]):
            slot_score += 10.0
        if st == "phrase_level" and int(rec["segment_word_count"]) >= 5:
            slot_score += 5.0
        if t_item["align"]["greedy_phonemes_exact_match"]:
            slot_score += 10.0
        slot_score += float(t_item["align"]["meem_alignment_confidence"]) * 5.0
        pre_cands.append((slot_score, t_item))

    pre_cands.sort(key=lambda x: x[0], reverse=True)
    candidates = []
    for slot_score, t_item in pre_cands:
        iz_donors = _rank_izhar_donors(valid_iz_items, t_item, used_donor_occs)
        if not iz_donors:
            continue
        ik_donors = _rank_ikhfa_donors(valid_ik_items, t_item, used_donor_occs, trimmed_cache=trimmed_cache)
        if not ik_donors:
            continue

        joint_score = slot_score - (iz_donors[0][0] + ik_donors[0][0])
        candidates.append(
            {
                "joint_score": joint_score,
                "target": t_item,
                "iz_donors": [d for _, d in iz_donors],
                "ik_donors": [d for _, d in ik_donors],
            }
        )
        if len(candidates) >= 30:
            break
    candidates.sort(key=lambda x: x["joint_score"], reverse=True)
    return candidates


def _unlink_safe(p_str: str | Path | None) -> None:
    if not p_str:
        return
    try:
        p = Path(p_str)
        if p.exists():
            p.unlink()
    except OSError:
        pass


def _maybe_save_diag_reject(wav_path: str | Path, diag_name: str, diag_counter: list[int]) -> None:
    p = Path(wav_path)
    if not p.exists():
        return
    if diag_counter[0] < MAX_DIAG_REJECT_WAVS:
        DIAG_REJECT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), str(DIAG_REJECT_DIR / diag_name))
        diag_counter[0] += 1
    else:
        _unlink_safe(p)


def try_fill_slot_for_moshaf(
    mid: str,
    slot: dict,
    pair_id: str,
    valid_iz_items: list[dict],
    valid_ik_items: list[dict],
    aligner: MuaalemForcedAligner,
    used_moshaf_ayahs: set[tuple[str, str]],
    used_donor_occs: set[str],
    used_target_occs: set[str],
    global_ayah_counts: Counter,
    new_rejections: list[dict],
    diag_counter: list[int],
    max_targets_to_try: int = 8,
    trimmed_cache: dict[tuple[str, float], dict] | None = None,
    bad_targets: set[tuple[str, str]] | None = None,
    bad_targets_perm: set[tuple[str, str]] | None = None,
) -> tuple[dict, dict, dict] | None:
    """Search ranked targets using decoupled Correct-first then Incorrect validation."""
    cands = rank_joint_candidates(
        mid, valid_iz_items, valid_ik_items, slot,
        used_moshaf_ayahs, used_donor_occs, used_target_occs, global_ayah_counts,
        trimmed_cache=trimmed_cache, bad_targets=bad_targets, bad_targets_perm=bad_targets_perm,
    )
    if not cands:
        return None

    for cand in cands[:max_targets_to_try]:
        t_item = cand["target"]
        t_rec = t_item["rec"]
        t_occ_id = str(t_rec["occurrence_id"])
        t_ayah = str(t_rec["ayah_key"])
        split = assign_ayah_split(t_ayah)
        ts0 = int(t_item["bounds"]["start_sample"])
        ts1 = int(t_item["bounds"]["end_sample"])

        crop_info = compute_crop_window(
            spans=t_item["align"]["spans"],
            phonemes_spaced=str(t_rec["phonemes_spaced"]),
            phoneme_idx=int(t_rec["phoneme_idx"]),
            phoneme_span_len=int(t_rec["phoneme_span_len"]),
            sample_type=slot["sample_type"],
            audio_len_samples=len(t_item["wave"]),
            frame_dur=float(t_item["align"]["frame_duration_sec"]),
            wave=t_item["wave"],
            ts0=ts0,
            ts1=ts1,
            sr=TARGET_SR,
            cf_ms=CF_MS,
        )
        if int(crop_info["prefix_exact_len"]) <= 0 or int(crop_info["suffix_exact_len"]) <= 0:
            if bad_targets_perm is not None:
                bad_targets_perm.add((t_occ_id, slot["sample_type"]))
            continue

        orig_cropped, _, _ = apply_matched_crop_after_splice(
            t_item["wave"], crop_info, delta_samples=0, sample_type=slot["sample_type"], sr=TARGET_SR
        )
        if len(orig_cropped) < int(0.90 * TARGET_SR):
            if bad_targets_perm is not None:
                bad_targets_perm.add((t_occ_id, slot["sample_type"]))
            continue
        ORIG_CROPS_DIR.mkdir(parents=True, exist_ok=True)
        orig_crop_path = ORIG_CROPS_DIR / f"{pair_id}_orig_crop.wav"
        sf.write(orig_crop_path, orig_cropped, TARGET_SR, subtype="PCM_16")
        orig_diag = aligner.decode_greedy_phonemes(orig_cropped, sr=TARGET_SR)
        _, orig_cer_fast = align_junction_and_context_cer(
            str(crop_info["crop_phonemes"]),
            orig_diag["greedy_phonemes"],
            int(crop_info["meem_char_offset_in_crop"]),
        )
        if orig_cer_fast > 0.20:
            _unlink_safe(orig_crop_path)
            if bad_targets_perm is not None:
                bad_targets_perm.add((t_occ_id, slot["sample_type"]))
            continue

        orig_full_path = str(
            ORIG_AYAHS_DIR / f"orig_{mid}_{t_rec['sura_idx']}_{t_rec['aya_idx']}_{t_rec['segment_index']}.wav"
        )
        c_sid = f"{pair_id}_correct"
        i_sid = f"{pair_id}_incorrect"

        # Phase A: find first valid Correct donor (0 wasted Incorrect evaluations if Correct fails)
        c_val: dict | None = None
        d_iz_chosen: dict | None = None
        for try_iz, d_iz in enumerate(cand["iz_donors"][:6], start=1):
            c_rec = generate_correct_sample(
                pair_id=pair_id,
                sample_id=c_sid,
                target_rec=t_rec,
                target_wave=t_item["wave"],
                target_align=t_item["align"],
                target_bounds=t_item["bounds"],
                donor_rec=d_iz["rec"],
                donor_wave=d_iz["wave"],
                donor_align=d_iz["align"],
                donor_bounds=d_iz["bounds"],
                crop_info=crop_info,
                sample_type=slot["sample_type"],
                original_audio_path=orig_full_path,
                orig_crop_path=str(orig_crop_path),
                out_audio_dir=AUDIO_DIR / "correct" / slot["sample_type"],
                extracted_dir=EXTRACTED_IZHAR_DIR,
                cf_ms=CF_MS,
            )
            c_try, c_ok, c_reason = validate_sample_stage4(c_rec, aligner, orig_diag=orig_diag)
            if c_ok:
                c_val = c_try
                d_iz_chosen = d_iz
                break
            new_rejections.append(
                {
                    "stage": "validate_correct",
                    "moshaf_id": mid,
                    "pair_id": pair_id,
                    "sample_type": slot["sample_type"],
                    "occurrence_id": t_rec["occurrence_id"],
                    "corr_donor_id": d_iz["rec"]["occurrence_id"],
                    "inc_donor_id": "",
                    "reason": f"correct:{c_reason}",
                }
            )
            _maybe_save_diag_reject(c_rec["audio_path"], f"{pair_id}_c_try{try_iz}_rej.wav", diag_counter)
            _unlink_safe(c_rec.get("extracted_donor_path"))

        if c_val is None or d_iz_chosen is None:
            _unlink_safe(orig_crop_path)
            _unlink_safe(EXTRACTED_IZHAR_DIR / f"{pair_id}_target_izhar.wav")
            if bad_targets is not None:
                bad_targets.add((t_occ_id, slot["sample_type"]))
            continue

        # Phase B: find matching valid Incorrect donor and enforce atomic pair exactness
        for try_ik, d_ik in enumerate(cand["ik_donors"][:6], start=1):
            i_rec = generate_incorrect_sample(
                pair_id=pair_id,
                sample_id=i_sid,
                target_rec=t_rec,
                target_wave=t_item["wave"],
                target_align=t_item["align"],
                target_bounds=t_item["bounds"],
                donor_rec=d_ik["rec"],
                donor_wave=d_ik["wave"],
                donor_align=d_ik["align"],
                donor_bounds=d_ik["bounds"],
                crop_info=crop_info,
                sample_type=slot["sample_type"],
                original_audio_path=orig_full_path,
                orig_crop_path=str(orig_crop_path),
                out_audio_dir=AUDIO_DIR / "incorrect" / slot["sample_type"],
                extracted_izhar_dir=EXTRACTED_IZHAR_DIR,
                extracted_ikhfa_dir=EXTRACTED_IKHFA_DIR,
                cf_ms=CF_MS,
            )
            i_try, i_ok, i_reason = validate_sample_stage4(i_rec, aligner, orig_diag=orig_diag)
            if not i_ok:
                new_rejections.append(
                    {
                        "stage": "validate_incorrect",
                        "moshaf_id": mid,
                        "pair_id": pair_id,
                        "sample_type": slot["sample_type"],
                        "occurrence_id": t_rec["occurrence_id"],
                        "corr_donor_id": d_iz_chosen["rec"]["occurrence_id"],
                        "inc_donor_id": d_ik["rec"]["occurrence_id"],
                        "reason": f"incorrect:{i_reason}",
                    }
                )
                _maybe_save_diag_reject(i_rec["audio_path"], f"{pair_id}_i_try{try_ik}_rej.wav", diag_counter)
                _unlink_safe(i_rec.get("extracted_donor_path"))
                continue

            c_pair, i_pair, pair_ok, pair_reason = validate_pair_atomic_stage4(c_val, i_try)
            if not pair_ok:
                new_rejections.append(
                    {
                        "stage": "validate_pair_atomic",
                        "moshaf_id": mid,
                        "pair_id": pair_id,
                        "sample_type": slot["sample_type"],
                        "occurrence_id": t_rec["occurrence_id"],
                        "corr_donor_id": d_iz_chosen["rec"]["occurrence_id"],
                        "inc_donor_id": d_ik["rec"]["occurrence_id"],
                        "reason": pair_reason,
                    }
                )
                _maybe_save_diag_reject(i_rec["audio_path"], f"{pair_id}_pair_try{try_ik}_rej.wav", diag_counter)
                _unlink_safe(i_rec.get("extracted_donor_path"))
                continue

            # Accepted! Save target original full Ayah WAV (once if not present) and attach provenance
            ORIG_AYAHS_DIR.mkdir(parents=True, exist_ok=True)
            if not Path(orig_full_path).exists():
                sf.write(orig_full_path, t_item["wave"], TARGET_SR, subtype="PCM_16")

            for rec_out, d_item in ((c_pair, d_iz_chosen), (i_pair, d_ik)):
                rec_out["split"] = split
                rec_out["recitation_speed"] = str(t_rec["recitation_speed"])
                rec_out["source_parquet_file"] = str(t_rec["parquet_file"])
                rec_out["source_row_group_idx"] = int(t_rec["row_group_idx"])
                rec_out["source_row_in_rg"] = int(t_rec["row_in_rg"])
                rec_out["donor_parquet_file"] = str(d_item["rec"]["parquet_file"])
                rec_out["donor_row_group_idx"] = int(d_item["rec"]["row_group_idx"])
                rec_out["donor_row_in_rg"] = int(d_item["rec"]["row_in_rg"])

            pair_summary = {
                "pair_id": pair_id,
                "moshaf_id": mid,
                "source_ayah": t_ayah,
                "source_occurrence_id": str(t_rec["occurrence_id"]),
                "sample_type": slot["sample_type"],
                "split": split,
                "recitation_speed": str(t_rec["recitation_speed"]),
            }
            return c_pair, i_pair, pair_summary

        # Reject entire pair cleanly because no valid Incorrect matched Correct
        _unlink_safe(c_val["audio_path"])
        _unlink_safe(c_val.get("extracted_donor_path"))
        _unlink_safe(orig_crop_path)
        _unlink_safe(EXTRACTED_IZHAR_DIR / f"{pair_id}_target_izhar.wav")
        if bad_targets is not None:
            bad_targets.add((t_occ_id, slot["sample_type"]))

    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 Full-Scale Matched-Pair Generator")
    parser.add_argument("--target-pairs", type=int, default=2000)
    parser.add_argument("--max-new-pairs", type=int, default=0, help="0 = unlimited up to target-pairs")
    parser.add_argument("--batch-checkpoint-every", type=int, default=25)
    parser.add_argument("--max-rgs-per-moshaf", type=int, default=24)
    parser.add_argument("--moshafs", type=str, default="", help="Optional comma-separated moshaf_ids")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoints")
    parser.add_argument("--fresh", action="store_true", help="Clear prior Stage 4 artifacts and start fresh")
    parser.add_argument("--no-build-reports", action="store_true", help="Skip rebuilding CSVs/reports at end")
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    do_resume = True if args.resume else (not args.fresh and STATE_JSON.exists())
    logger = setup_logging(do_resume)

    if args.fresh:
        _clean_partial_stage4(logger)
        do_resume = False

    run_t0 = time.time()
    clean_df = load_clean_occurrences(logger)
    aligner = MuaalemForcedAligner(local_files_only=True)
    logger.info("Loaded MuaalemForcedAligner on %s (%s)", aligner.device, aligner.dtype)

    prev_samples = _read_jsonl(SAMPLES_JSONL) if do_resume else []
    prev_pairs = _read_jsonl(PAIRS_JSONL) if do_resume else []
    prev_state = json.loads(STATE_JSON.read_text(encoding="utf-8")) if (do_resume and STATE_JSON.exists()) else {}
    if do_resume:
        _reconcile_orphan_wavs_on_resume(prev_samples, logger)

    used_moshaf_ayahs: set[tuple[str, str]] = {(str(r["moshaf_id"]), str(r["source_ayah"])) for r in prev_pairs}
    used_target_occs: set[str] = {str(r["source_occurrence_id"]) for r in prev_pairs}
    used_donor_occs: set[str] = {str(r["donor_occurrence_id"]) for r in prev_samples}
    global_ayah_counts: Counter = Counter(str(r["source_ayah"]) for r in prev_pairs)
    completed_moshaf_counts: dict[str, dict[str, int]] = {}
    for r in prev_pairs:
        m_c = completed_moshaf_counts.setdefault(str(r["moshaf_id"]), {"word_level": 0, "phrase_level": 0, "ayah_level": 0})
        m_c[str(r["sample_type"])] += 1

    fetched_rg_keys: set[str] = set(prev_state.get("fetched_rgs", []))
    rgs_used_per_moshaf: dict[str, int] = dict(prev_state.get("rgs_used_per_moshaf", {}))
    existing_nums = [int(str(r["pair_id"]).split("_")[1]) for r in prev_pairs] if prev_pairs else [0]
    next_pair_num = max(max(existing_nums) + 1, int(prev_state.get("next_pair_num", 1)))
    cum_elapsed_base = float(prev_state.get("cumulative_elapsed_sec", 0.0))
    cum_bytes_base = int(prev_state.get("cumulative_transfer_bytes", 0))
    diag_counter = [len(list(DIAG_REJECT_DIR.glob("*.wav"))) if DIAG_REJECT_DIR.exists() else 0]

    total_accepted_pairs = len(prev_pairs)
    new_pairs_this_run = 0
    new_bytes_this_run = 0
    pairs_since_ckpt = 0
    pending_rejections: list[dict] = []

    selected_moshafs = {m.strip() for m in args.moshafs.split(",") if m.strip()} if args.moshafs else None
    logger.info(
        "Stage 4 starting (resume=%s, existing_pairs=%d/%d, max_new=%d, ckpt_every=%d)",
        do_resume, total_accepted_pairs, args.target_pairs, args.max_new_pairs, args.batch_checkpoint_every,
    )

    def flush_checkpoint(force: bool = False) -> None:
        nonlocal pairs_since_ckpt, pending_rejections
        if force or (pairs_since_ckpt >= args.batch_checkpoint_every) or len(pending_rejections) >= 200:
            _append_jsonl(REJECTIONS_JSONL, pending_rejections)
            pending_rejections.clear()
            pairs_since_ckpt = 0
            state = {
                "target_pairs": args.target_pairs,
                "total_pairs": total_accepted_pairs,
                "next_pair_num": next_pair_num,
                "fetched_rgs": sorted(fetched_rg_keys),
                "rgs_used_per_moshaf": rgs_used_per_moshaf,
                "cumulative_elapsed_sec": round(cum_elapsed_base + (time.time() - run_t0), 2),
                "cumulative_transfer_bytes": cum_bytes_base + new_bytes_this_run,
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            _save_state_atomic(state)

    def run_moshaf_pass(
        mid: str,
        rem_w: int,
        rem_p: int,
        rem_a: int,
        rg_budget: int,
        phase_name: str,
    ) -> tuple[int, int, int]:
        nonlocal total_accepted_pairs, new_pairs_this_run, new_bytes_this_run, next_pair_num, pairs_since_ckpt
        if (rem_w + rem_p + rem_a) <= 0:
            return 0, 0, 0
        if total_accepted_pairs >= args.target_pairs:
            return rem_w, rem_p, rem_a
        if args.max_new_pairs > 0 and new_pairs_this_run >= args.max_new_pairs:
            return rem_w, rem_p, rem_a

        sub_df = clean_df[clean_df["moshaf_id"] == mid]
        ranked_rgs = rank_moshaf_rgs(sub_df, fetched_rg_keys)
        already_used_rgs = int(rgs_used_per_moshaf.get(mid, 0))
        rgs_left = max(0, rg_budget - already_used_rgs)
        logger.info(
            "=== [%s] Moshaf %s (%s): target=(W:%d P:%d A:%d) | unfetched RGs=%d | rg_budget_left=%d ===",
            phase_name, mid, sub_df["reciter_english_name"].iloc[0], rem_w, rem_p, rem_a, len(ranked_rgs), rgs_left,
        )

        rem_bag = {"word_level": int(rem_w), "phrase_level": int(rem_p), "ayah_level": int(rem_a)}
        prev_done = completed_moshaf_counts.get(mid, {})
        done_bag = {
            "word_level": int(prev_done.get("word_level", 0)),
            "phrase_level": int(prev_done.get("phrase_level", 0)),
            "ayah_level": int(prev_done.get("ayah_level", 0)),
        }
        quota_bag = {
            "word_level": max(1, done_bag["word_level"] + rem_bag["word_level"]),
            "phrase_level": max(1, done_bag["phrase_level"] + rem_bag["phrase_level"]),
            "ayah_level": max(1, done_bag["ayah_level"] + rem_bag["ayah_level"]),
        }
        valid_iz_items: list[dict] = []
        valid_ik_items: list[dict] = []
        trimmed_cache: dict[tuple[str, float], dict] = {}
        bad_targets: set[tuple[str, str]] = set()
        bad_targets_perm: set[tuple[str, str]] = set()
        rg_idx_ptr = 0
        filled_in_pass = 0
        zero_yield_chunks = 0

        prefetch_executor = ThreadPoolExecutor(max_workers=1)
        next_chunk_future = None
        next_chunk_meta = None

        def _make_rg_batch(start_i: int, n_rgs: int) -> list[tuple[tuple[str, int], list[dict], list[dict]]]:
            ayah_snap = set(used_moshaf_ayahs)
            global_snap = Counter(global_ayah_counts)
            batch = []
            for rg_pair in ranked_rgs[start_i : start_i + n_rgs]:
                iz_sl, ik_sl = select_rg_candidates(sub_df, rg_pair, ayah_snap, global_snap, iz_limit=50)
                batch.append((rg_pair, iz_sl, ik_sl))
            return batch

        try:
            while sum(rem_bag.values()) > 0:
                if total_accepted_pairs >= args.target_pairs:
                    break
                if args.max_new_pairs > 0 and new_pairs_this_run >= args.max_new_pairs:
                    break

                made_progress = False
                while sum(rem_bag.values()) > 0:
                    if total_accepted_pairs >= args.target_pairs:
                        break
                    if args.max_new_pairs > 0 and new_pairs_this_run >= args.max_new_pairs:
                        break

                    res = None
                    chosen_st = ""
                    for st in _ordered_needed_types(rem_bag, done_bag, quota_bag, filled_in_pass):
                        prefer_p2 = ["هِ", "تُ"] if (filled_in_pass % 5 == 0) else ["هُ", "كُ"]
                        slot = {
                            "sample_type": st,
                            "prefer_prev2": prefer_p2,
                            "prefer_labial": (filled_in_pass % 2 == 0),
                        }
                        pair_id = f"pair_{next_pair_num:04d}_{mid.replace('.', '_')}"
                        res = try_fill_slot_for_moshaf(
                            mid=mid,
                            slot=slot,
                            pair_id=pair_id,
                            valid_iz_items=valid_iz_items,
                            valid_ik_items=valid_ik_items,
                            aligner=aligner,
                            used_moshaf_ayahs=used_moshaf_ayahs,
                            used_donor_occs=used_donor_occs,
                            used_target_occs=used_target_occs,
                            global_ayah_counts=global_ayah_counts,
                            new_rejections=pending_rejections,
                            diag_counter=diag_counter,
                            trimmed_cache=trimmed_cache,
                            bad_targets=bad_targets,
                            bad_targets_perm=bad_targets_perm,
                        )
                        if res is not None:
                            chosen_st = st
                            break

                    if res is None:
                        break

                    c_pair, i_pair, p_sum = res
                    # Flush accepted pair/samples immediately for crash safety
                    _append_jsonl(SAMPLES_JSONL, [c_pair, i_pair])
                    _append_jsonl(PAIRS_JSONL, [p_sum])

                    used_moshaf_ayahs.add((mid, p_sum["source_ayah"]))
                    used_target_occs.add(p_sum["source_occurrence_id"])
                    used_donor_occs.add(str(c_pair["donor_occurrence_id"]))
                    used_donor_occs.add(str(i_pair["donor_occurrence_id"]))
                    global_ayah_counts[p_sum["source_ayah"]] += 1

                    rem_bag[chosen_st] -= 1
                    done_bag[chosen_st] += 1
                    completed_moshaf_counts.setdefault(mid, {"word_level": 0, "phrase_level": 0, "ayah_level": 0})[chosen_st] += 1
                    total_accepted_pairs += 1
                    new_pairs_this_run += 1
                    pairs_since_ckpt += 1
                    filled_in_pass += 1
                    next_pair_num += 1
                    made_progress = True

                    # Prune consumed items from in-memory pools
                    valid_iz_items = [
                        x for x in valid_iz_items
                        if str(x["rec"]["occurrence_id"]) not in used_donor_occs
                        and (mid, str(x["rec"]["ayah_key"])) not in used_moshaf_ayahs
                    ]
                    valid_ik_items = [
                        x for x in valid_ik_items
                        if str(x["rec"]["occurrence_id"]) not in used_donor_occs
                    ]

                    logger.info(
                        "  ACCEPTED %s [%d/%d] (%s %s prev2=%s) | C_jmp=%.2f fo=%.2f | I_jmp=%.2f fo=%.2f dur=%.0fms",
                        pair_id, total_accepted_pairs, args.target_pairs, chosen_st,
                        p_sum["source_ayah"], c_pair["target_prev2_ph"],
                        c_pair["jump_ratio_max"], c_pair["flux_vs_orig_max"],
                        i_pair["jump_ratio_max"], i_pair["flux_vs_orig_max"], i_pair["donor_meem_dur_ms"],
                    )
                    flush_checkpoint(force=False)

                if sum(rem_bag.values()) == 0 or total_accepted_pairs >= args.target_pairs:
                    break
                if args.max_new_pairs > 0 and new_pairs_this_run >= args.max_new_pairs:
                    break
                if made_progress:
                    zero_yield_chunks = 0

                rgs_used_now = int(rgs_used_per_moshaf.get(mid, 0))
                done_total_m = sum(done_bag.values())
                if phase_name == "PRIMARY" and rgs_used_now >= 8 and done_total_m < int(2.0 * rgs_used_now):
                    logger.warning(
                        "  Early-capping low-yield moshaf %s (%d pairs in %d RGs = %.2f pairs/RG); routing remainder to spillover.",
                        mid, done_total_m, rgs_used_now, done_total_m / max(1, rgs_used_now),
                    )
                    break

                rgs_remaining_budget = max(0, rg_budget - rgs_used_now)
                if rgs_remaining_budget <= 0:
                    break
                if next_chunk_future is None and rg_idx_ptr >= len(ranked_rgs):
                    break
                if not made_progress and zero_yield_chunks >= 2 and len(valid_iz_items) > 0:
                    logger.warning("  Early-stopping moshaf %s after 2 consecutive zero-yield chunks.", mid)
                    break

                if next_chunk_future is not None:
                    rg_batch = next_chunk_meta
                    fetched_list, tb = next_chunk_future.result()
                    next_chunk_future = None
                    next_chunk_meta = None
                else:
                    rem_needed_now = sum(rem_bag.values())
                    if args.max_new_pairs > 0:
                        rem_needed_now = min(rem_needed_now, args.max_new_pairs - new_pairs_this_run)
                    chunk_n = min(2 if rem_needed_now <= 8 else 4, len(ranked_rgs) - rg_idx_ptr, rgs_remaining_budget)
                    rg_batch = _make_rg_batch(rg_idx_ptr, chunk_n)
                    rg_idx_ptr += chunk_n
                    fetched_list, tb = fetch_rg_chunk_network(rg_batch, logger)

                new_bytes_this_run += tb
                for rg_pair, _, _ in rg_batch:
                    fetched_rg_keys.add(f"{mid}|{rg_pair[0]}|{rg_pair[1]}")
                rgs_used_per_moshaf[mid] = int(rgs_used_per_moshaf.get(mid, 0)) + len(rg_batch)
                flush_checkpoint(force=True)

                # Async prefetch NEXT 4-RG chunk while GPU aligns + synthesizes current chunk
                rgs_after = int(rgs_used_per_moshaf.get(mid, 0))
                rgs_left_after = max(0, rg_budget - rgs_after)
                run_pairs_left = (args.max_new_pairs - new_pairs_this_run) if args.max_new_pairs > 0 else (args.target_pairs - total_accepted_pairs)
                bailout_likely = phase_name == "PRIMARY" and rgs_after >= 8 and sum(done_bag.values()) < 10
                if (
                    next_chunk_future is None
                    and not bailout_likely
                    and sum(rem_bag.values()) > 20
                    and run_pairs_left > 20
                    and rg_idx_ptr < len(ranked_rgs)
                    and rgs_left_after > 0
                ):
                    pre_n = min(4, len(ranked_rgs) - rg_idx_ptr, rgs_left_after)
                    if pre_n > 0:
                        next_chunk_meta = _make_rg_batch(rg_idx_ptr, pre_n)
                        rg_idx_ptr += pre_n
                        next_chunk_future = prefetch_executor.submit(fetch_rg_chunk_network, next_chunk_meta, logger)

                v_iz, v_ik = align_and_extract_chunk(mid, fetched_list, aligner, pending_rejections, logger)
                valid_iz_items.extend(v_iz)
                valid_ik_items.extend(v_ik)
                bad_targets.clear()
                if not made_progress:
                    zero_yield_chunks += 1
                logger.info(
                    "  Pool moshaf %s: %d valid Izhar | %d valid Ikhfa | rem=(W:%d P:%d A:%d) | transfer=%.1f MB",
                    mid, len(valid_iz_items), len(valid_ik_items),
                    rem_bag["word_level"], rem_bag["phrase_level"], rem_bag["ayah_level"],
                    (cum_bytes_base + new_bytes_this_run) / 1e6,
                )
        finally:
            if next_chunk_future is not None:
                next_chunk_future.cancel()
            prefetch_executor.shutdown(wait=True, cancel_futures=True)

        flush_checkpoint(force=True)
        valid_iz_items.clear()
        valid_ik_items.clear()
        trimmed_cache.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return rem_bag["word_level"], rem_bag["phrase_level"], rem_bag["ayah_level"]

    try:
        shortfall = Counter()
        for mid, qw, qp, qa in MOSHAF_QUOTA_PLAN:
            if selected_moshafs is not None and mid not in selected_moshafs:
                continue
            done_m = completed_moshaf_counts.get(mid, {})
            rw = max(0, qw - int(done_m.get("word_level", 0)))
            rp = max(0, qp - int(done_m.get("phrase_level", 0)))
            ra = max(0, qa - int(done_m.get("ayah_level", 0)))
            if rw + rp + ra == 0:
                continue
            uw, up, ua = run_moshaf_pass(mid, rw, rp, ra, args.max_rgs_per_moshaf, "PRIMARY")
            shortfall["word_level"] += uw
            shortfall["phrase_level"] += up
            shortfall["ayah_level"] += ua
            if total_accepted_pairs >= args.target_pairs or (args.max_new_pairs > 0 and new_pairs_this_run >= args.max_new_pairs):
                break

        # Dynamic high-yield Tier-1 spillover pass (>= 3.0 pairs/RG, rg_budget=60, <=180 pairs/moshaf)
        while (
            sum(shortfall.values()) > 0
            and total_accepted_pairs < args.target_pairs
            and not (args.max_new_pairs > 0 and new_pairs_this_run >= args.max_new_pairs)
        ):
            spill_rg_budget = args.max_rgs_per_moshaf + 36
            tier1: list[tuple[float, str]] = []
            for mid_c, _, _, _ in MOSHAF_QUOTA_PLAN:
                if selected_moshafs is not None and mid_c not in selected_moshafs:
                    continue
                rgs_used_c = int(rgs_used_per_moshaf.get(mid_c, 0))
                if rgs_used_c <= 0 or rgs_used_c >= spill_rg_budget:
                    continue
                m_tot_c = sum(completed_moshaf_counts.get(mid_c, {}).values())
                if m_tot_c >= 180:
                    continue
                yld_c = m_tot_c / rgs_used_c
                if yld_c < 3.0:
                    continue
                if not rank_moshaf_rgs(clean_df[clean_df["moshaf_id"] == mid_c], fetched_rg_keys):
                    continue
                tier1.append((yld_c, mid_c))
            tier1.sort(key=lambda x: x[0], reverse=True)
            if not tier1:
                logger.warning("No eligible Tier-1 spillover moshafs remain for shortfall=%s", dict(shortfall))
                break

            logger.info("Entering SPILLOVER round for shortfall=%s | Tier-1 moshafs=%s", dict(shortfall), [(m, round(y, 2)) for y, m in tier1])
            made_any_in_round = False
            for yld_c, mid in tier1:
                if sum(shortfall.values()) == 0 or total_accepted_pairs >= args.target_pairs:
                    break
                if args.max_new_pairs > 0 and new_pairs_this_run >= args.max_new_pairs:
                    break
                m_tot_c = sum(completed_moshaf_counts.get(mid, {}).values())
                avail_cap = max(0, 180 - m_tot_c)
                if avail_cap <= 0:
                    continue
                take_w = min(shortfall["word_level"], max(2, math.ceil(shortfall["word_level"] / 5)) if shortfall["word_level"] > 0 else 0)
                take_p = min(shortfall["phrase_level"], max(4, math.ceil(shortfall["phrase_level"] / 5)) if shortfall["phrase_level"] > 0 else 0)
                take_a = min(shortfall["ayah_level"], max(2, math.ceil(shortfall["ayah_level"] / 5)) if shortfall["ayah_level"] > 0 else 0)
                tot_take = take_w + take_p + take_a
                if tot_take > avail_cap:
                    scale = avail_cap / max(1, tot_take)
                    take_w = min(shortfall["word_level"], int(take_w * scale))
                    take_p = min(shortfall["phrase_level"], int(take_p * scale))
                    take_a = min(shortfall["ayah_level"], max(0, avail_cap - take_w - take_p))
                if take_w + take_p + take_a <= 0:
                    continue
                before_cnt = total_accepted_pairs
                uw, up, ua = run_moshaf_pass(mid, take_w, take_p, take_a, spill_rg_budget, "SPILLOVER")
                if total_accepted_pairs > before_cnt:
                    made_any_in_round = True
                shortfall["word_level"] = shortfall["word_level"] - take_w + uw
                shortfall["phrase_level"] = shortfall["phrase_level"] - take_p + up
                shortfall["ayah_level"] = shortfall["ayah_level"] - take_a + ua
            if not made_any_in_round:
                logger.warning("Stopping SPILLOVER after zero-progress round; shortfall=%s", dict(shortfall))
                break

    except KeyboardInterrupt:
        logger.warning("Interrupted by user/signal — flushing final checkpoint & rebuilding reports...")
    finally:
        flush_checkpoint(force=True)
        if not args.no_build_reports and total_accepted_pairs > 0:
            summary = build_all_reports()
            logger.info(
                "Reports updated: pairs=%d/%d | samples=%d | max_diff=%d/%d | transfer=%.2f MB | elapsed=%.1fs",
                summary["total_pairs"],
                summary["target_pairs"],
                summary["total_samples"],
                summary.get("max_prefix_diff_int16", -1),
                summary.get("max_suffix_diff_int16", -1),
                summary.get("transfer_mb", 0.0),
                summary.get("elapsed_seconds", 0.0),
            )


if __name__ == "__main__":
    main()
