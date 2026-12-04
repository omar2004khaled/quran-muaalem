"""Stage 3 Matched-Pair Prototype Orchestrator: 10 strictly matched pairs (20 samples)."""

from __future__ import annotations

import json
import logging
import math
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from align_audio import TARGET_SR, MuaalemForcedAligner, decode_audio_bytes
from extract_segments import (
    apply_matched_crop_after_splice,
    compute_crop_window,
    compute_speaking_rate_pps,
    detect_ikhfa_acoustic_bounds,
    detect_izhar_acoustic_bounds,
    extract_prev2_phonemes,
    get_artic_class,
    trim_ikhfa_bounds_for_target,
)
from generate_correct import generate_correct_sample
from generate_incorrect import generate_incorrect_sample
from hf_parquet_io import fetch_rows_with_audio_from_rg
from validate_samples import (
    build_paired_listening_comparisons_and_html,
    compute_artifact_parity_report,
    validate_matched_pair,
)

BASE_DIR = Path(r"E:\Muaalem_Tajweed_Dataset")
META_DIR = BASE_DIR / "dataset_metadata"
ORIG_PROTO_DIR = BASE_DIR / "original_audio" / "prototype"
EXTRACTED_IZHAR_DIR = BASE_DIR / "extracted_segments" / "izhar"
EXTRACTED_IKHFA_DIR = BASE_DIR / "extracted_segments" / "ikhfa"
SYNTH_DIR = BASE_DIR / "synthetic_dataset"
OUT_META_DIR = BASE_DIR / "metadata"
COMPARISONS_DIR = BASE_DIR / "manual_review" / "prototype_comparisons"
REJECTED_DIR = BASE_DIR / "rejected_samples"
REPORTS_DIR = BASE_DIR / "reports"
LOG_DIR = BASE_DIR / "logs"

SEED = 42
CF_MS = 20.0
PRIORITY_PAIR_PREFIXES = ("pair_02_", "pair_03_", "pair_06_", "pair_08_")

# 10 matched minimal pairs (20 samples): 5 Murattal ikhfaa-mode reciters x 2 pairs each.
# Exact distribution: 2 word_level pairs, 6 phrase_level pairs, 2 ayah_level pairs.
RECITER_PAIR_PLANS = [
    {
        "moshaf_id": "0.0",
        "preferred_shard_idx": 0,
        "pairs": [
            {"sample_type": "word_level", "prefer_prev2": ["هُ"], "prefer_labial": True},
            {"sample_type": "phrase_level", "prefer_prev2": ["هِ"], "prefer_labial": False},
        ],
    },
    {
        "moshaf_id": "1.0",
        "preferred_shard_idx": 1,
        "pairs": [
            {"sample_type": "phrase_level", "prefer_prev2": ["هُ", "كُ"], "prefer_labial": True},
            {"sample_type": "ayah_level", "prefer_prev2": ["هُ", "كُ"], "prefer_labial": False},
        ],
    },
    {
        "moshaf_id": "8.0",
        "preferred_shard_idx": 2,
        "pairs": [
            {"sample_type": "word_level", "prefer_prev2": ["هُ", "كُ"], "prefer_labial": False},
            {"sample_type": "phrase_level", "prefer_prev2": ["هِ"], "prefer_labial": True},
        ],
    },
    {
        "moshaf_id": "12.0",
        "preferred_shard_idx": 3,
        "pairs": [
            {"sample_type": "phrase_level", "prefer_prev2": ["هُ", "كُ"], "prefer_labial": True},
            {"sample_type": "ayah_level", "prefer_prev2": ["هُ", "كُ"], "prefer_labial": False},
        ],
    },
    {
        "moshaf_id": "19.0",
        "preferred_shard_idx": 4,
        "pairs": [
            {"sample_type": "phrase_level", "prefer_prev2": ["هُ", "كُ"], "prefer_labial": True},
            {"sample_type": "phrase_level", "prefer_prev2": ["تُ", "هِ"], "prefer_labial": False},
        ],
    },
]

ORDERED_PRIMARY_COLS = [
    "pair_id",
    "sample_id",
    "audio_path",
    "reader_id",
    "surah_number",
    "ayah_number",
    "source_reader",
    "source_ayah",
    "donor_reader",
    "donor_ayah",
    "target_rule",
    "actual_pronunciation",
    "label",
    "sample_type",
    "synthetic",
    "original_audio_path",
    "target_meem_start",
    "target_meem_end",
    "donor_meem_start",
    "donor_meem_end",
    "processing_method",
    "sample_rate",
    "duration",
    "alignment_confidence",
    "validation_status",
]


def setup_logging() -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / "run_stage3_prototype.log"
    logger = logging.getLogger("stage3_paired_prototype")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def clean_stale_prototype_outputs(logger: logging.Logger) -> None:
    """Remove stale generated WAVs from synthetic, comparison, extracted, and rejected folders."""
    removed = 0
    targets = [
        SYNTH_DIR / "correct",
        SYNTH_DIR / "incorrect",
        COMPARISONS_DIR,
        EXTRACTED_IZHAR_DIR,
        EXTRACTED_IKHFA_DIR,
        REJECTED_DIR,
    ]
    for folder in targets:
        if not folder.exists():
            continue
        for wav in folder.rglob("*.wav"):
            wav.unlink()
            removed += 1
    logger.info("Cleaned %d stale prototype WAV files before regeneration.", removed)


def snapshot_prior_priority_metrics(csv_path: Path) -> dict[str, dict]:
    """Read prior run priority pair metrics before overwriting CSV for delta logging."""
    if not csv_path.exists():
        return {}
    try:
        old = pd.read_csv(csv_path)
    except Exception:
        return {}
    out: dict[str, dict] = {}
    for pid, grp in old.groupby("pair_id"):
        if str(pid).startswith(PRIORITY_PAIR_PREFIXES):
            c_r = grp[grp["label"] == "Correct"]
            i_r = grp[grp["label"] == "Incorrect"]
            if c_r.empty or i_r.empty:
                continue
            cr0, ir0 = c_r.iloc[0], i_r.iloc[0]
            out[str(pid)] = {
                "c_jump": cr0.get("jump_ratio_max"),
                "c_flux_orig": cr0.get("flux_vs_orig_max"),
                "c_df0": cr0.get("delta_f0_semitones"),
                "i_jump": ir0.get("jump_ratio_max"),
                "i_flux_orig": ir0.get("flux_vs_orig_max"),
                "i_dur_ms": ir0.get("donor_meem_dur_ms"),
                "i_baa_margin_ms": ir0.get("donor_baa_margin_ms"),
                "i_status": ir0.get("validation_status"),
            }
    return out


def select_row_groups_for_moshaf(
    sub_df: pd.DataFrame,
    preferred_shard_idx: int,
    needs_ayah_level: bool,
    max_rgs: int = 3,
) -> list[tuple[str, int]]:
    """Select top 3 rich (parquet_file, row_group_idx) pairs with strong prev2_ph overlap."""
    grp = sub_df.groupby(["parquet_file", "row_group_idx"])
    scored = []
    for (pfile, rg_idx), g in grp:
        iz = g[g["rule"] == "izhar_shafawi"]
        ik = g[g["rule"] == "ikhfa_shafawi"]
        n_iz = len(iz)
        n_ik = len(ik)
        n_full = int(iz["is_full_ayah"].sum())
        n_hi_ik = int((ik["prev2_ph"] == "هِ").sum())
        n_tu_ik = int((ik["prev2_ph"] == "تُ").sum())
        p2_overlap = len(set(ik["prev2_ph"]).intersection(set(iz["prev2_ph"])))
        if n_iz < 20 or n_ik < 4:
            continue
        if needs_ayah_level and n_full < 5:
            continue
        shard_num = int(Path(pfile).name.split("-")[1])
        dist = abs(shard_num - preferred_shard_idx)
        score = n_ik * 10 + p2_overlap * 20 + (n_hi_ik + n_tu_ik) * 20 + min(n_full, 25) * 3 - dist * 12
        scored.append((score, (str(pfile), int(rg_idx))))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [pair for _, pair in scored[:max_rgs]]


def choose_rg_shortlist(
    sub_df: pd.DataFrame,
    rg_pair: tuple[str, int],
    used_ayahs_global: set[str],
    iz_limit: int = 28,
    ik_limit: int = 22,
) -> tuple[list[dict], list[dict]]:
    """Shortlist dense Izhar and Ikhfa candidates already present inside one row group."""
    pool = sub_df[(sub_df["parquet_file"] == rg_pair[0]) & (sub_df["row_group_idx"] == rg_pair[1])].copy()
    iz_pool = pool[
        (pool["rule"] == "izhar_shafawi")
        & (pool["duration_seconds"] >= 1.5)
        & (pool["duration_seconds"] <= 28.0)
        & (pool["segment_word_count"] >= 3)
        & (pool["prev2_ph"].isin(["هُ", "كُ", "تُ", "هِ"]))
    ].copy()
    ik_pool = pool[
        (pool["rule"] == "ikhfa_shafawi")
        & (pool["duration_seconds"] >= 1.5)
        & (pool["duration_seconds"] <= 28.0)
        & (pool["prev2_ph"].isin(["هُ", "كُ", "تُ", "هِ"]))
    ].copy()

    iz_pool["ayah_key"] = iz_pool["sura_idx"].astype(str) + ":" + iz_pool["aya_idx"].astype(str)
    iz_pool = iz_pool[~iz_pool["ayah_key"].isin(used_ayahs_global)]

    selected_iz: list[dict] = []
    seen_iz_ayahs: set[str] = set()
    buckets = [
        iz_pool[(iz_pool["is_full_ayah"] == True) & (iz_pool["prev2_ph"].isin(["هُ", "كُ"]))],
        iz_pool[(iz_pool["prev2_ph"] == "هِ") & (iz_pool["is_labial_next"] == True)],
        iz_pool[(iz_pool["prev2_ph"] == "هِ") & (iz_pool["is_labial_next"] == False)],
        iz_pool[(iz_pool["prev2_ph"] == "تُ")],
        iz_pool[(iz_pool["prev2_ph"].isin(["هُ", "كُ"])) & (iz_pool["is_labial_next"] == True)],
        iz_pool[(iz_pool["prev2_ph"].isin(["هُ", "كُ"])) & (iz_pool["is_labial_next"] == False)],
    ]
    for b in buckets:
        if len(selected_iz) >= iz_limit:
            break
        taken = 0
        for _, row in b.sample(frac=1.0, random_state=SEED).iterrows():
            ak = row["ayah_key"]
            if ak in seen_iz_ayahs:
                continue
            seen_iz_ayahs.add(ak)
            selected_iz.append(row.to_dict())
            taken += 1
            if taken >= 6 or len(selected_iz) >= iz_limit:
                break

    selected_ik: list[dict] = []
    seen_ik_occ: set[str] = set()
    for p2 in ["هِ", "تُ", "هُ", "كُ"]:
        sub_ik = ik_pool[ik_pool["prev2_ph"] == p2]
        taken = 0
        for _, row in sub_ik.sample(frac=1.0, random_state=SEED).iterrows():
            oid = str(row["occurrence_id"])
            if oid in seen_ik_occ:
                continue
            seen_ik_occ.add(oid)
            selected_ik.append(row.to_dict())
            taken += 1
            if taken >= 10 or len(selected_ik) >= ik_limit:
                break

    return selected_iz, selected_ik


def fetch_and_align_rg(
    rg_pair: tuple[str, int],
    iz_shortlist: list[dict],
    ik_shortlist: list[dict],
    aligner: MuaalemForcedAligner,
    rejected_logs: list[dict],
    logger: logging.Logger,
) -> tuple[list[dict], list[dict], int]:
    """Fetch audio+phonemes once per RG, align on GPU, and extract clean acoustic bounds."""
    row_indices = sorted({int(r["row_in_rg"]) for r in (iz_shortlist + ik_shortlist)})
    if not row_indices:
        return [], [], 0

    rows_map, st = fetch_rows_with_audio_from_rg(
        rg_pair[0], rg_pair[1], row_indices, extra_columns=["phonemes"]
    )
    transfer_bytes = int(st["bytes_transferred"])
    logger.info(
        "  Fetched %s RG %d (%d rows) | %.2f MB",
        rg_pair[0],
        rg_pair[1],
        len(row_indices),
        transfer_bytes / 1e6,
    )

    decoded: dict[int, dict] = {}
    for r_i, val in rows_map.items():
        wave, _, _ = decode_audio_bytes(val["audio_bytes"], TARGET_SR)
        decoded[r_i] = {"wave": wave, "phonemes_spaced": str(val["phonemes"])}

    valid_iz: list[dict] = []
    valid_ik: list[dict] = []

    for rec in iz_shortlist:
        row_data = decoded[int(rec["row_in_rg"])]
        rec["phonemes_spaced"] = row_data["phonemes_spaced"]
        wave = row_data["wave"]
        try:
            al = aligner.align_utterance(
                wave=wave,
                sr=TARGET_SR,
                phonemes_nospace=str(rec["phonemes_nospace"]),
                phoneme_idx=int(rec["phoneme_idx"]),
                phoneme_span_len=int(rec["phoneme_span_len"]),
                return_spans=True,
            )
            bounds = detect_izhar_acoustic_bounds(wave, TARGET_SR, al)
            if not bounds["valid"]:
                rejected_logs.append(
                    {"stage": "extract_izhar", "moshaf_id": rec["moshaf_id"], "pair_id": "", "occurrence_id": rec["occurrence_id"], "reason": bounds["reason"]}
                )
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
        except Exception as exc:
            rejected_logs.append(
                {"stage": "align_izhar", "moshaf_id": rec["moshaf_id"], "pair_id": "", "occurrence_id": rec["occurrence_id"], "reason": f"{type(exc).__name__}:{exc}"}
            )

    for rec in ik_shortlist:
        row_data = decoded[int(rec["row_in_rg"])]
        rec["phonemes_spaced"] = row_data["phonemes_spaced"]
        wave = row_data["wave"]
        try:
            al = aligner.align_utterance(
                wave=wave,
                sr=TARGET_SR,
                phonemes_nospace=str(rec["phonemes_nospace"]),
                phoneme_idx=int(rec["phoneme_idx"]),
                phoneme_span_len=int(rec["phoneme_span_len"]),
                return_spans=True,
            )
            # Keep full clean pre-Baa span (up to 1200ms) for dynamic target-tempo trimming later
            bounds = detect_ikhfa_acoustic_bounds(wave, TARGET_SR, al, target_dur_range_ms=(320.0, 1200.0))
            if not bounds["valid"]:
                rejected_logs.append(
                    {"stage": "extract_ikhfa", "moshaf_id": rec["moshaf_id"], "pair_id": "", "occurrence_id": rec["occurrence_id"], "reason": bounds["reason"]}
                )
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
        except Exception as exc:
            rejected_logs.append(
                {"stage": "align_ikhfa", "moshaf_id": rec["moshaf_id"], "pair_id": "", "occurrence_id": rec["occurrence_id"], "reason": f"{type(exc).__name__}:{exc}"}
            )

    return valid_iz, valid_ik, transfer_bytes


def _compatible_donor_cost(
    target_item: dict,
    donor_item: dict,
    donor_bounds: dict,
) -> float | None:
    """Compute identical symmetric acoustic compatibility cost for both Izhar and Ikhfa donors."""
    t_rec = target_item["rec"]
    d_rec = donor_item["rec"]
    if f"{d_rec['sura_idx']}:{d_rec['aya_idx']}" == f"{t_rec['sura_idx']}:{t_rec['aya_idx']}":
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


def rank_izhar_donors(
    pool: list[dict],
    target_item: dict,
    used_donor_occs: set[str],
) -> list[tuple[float, dict]]:
    """Rank cross-Ayah same-moshaf Izhar donors using strictly symmetric compatibility cost."""
    t_dur = float(target_item["bounds"]["duration_ms"])
    ranked: list[tuple[float, dict]] = []
    for d in pool:
        if str(d["rec"]["occurrence_id"]) in used_donor_occs:
            continue
        dur_diff = abs(float(d["bounds"]["duration_ms"]) - t_dur)
        if dur_diff > 65.0:
            continue
        cost = _compatible_donor_cost(target_item, d, d["bounds"])
        if cost is None:
            continue
        ranked.append((cost, d))
    ranked.sort(key=lambda x: x[0])
    return ranked


def rank_ikhfa_donors(
    pool: list[dict],
    target_item: dict,
    used_donor_occs: set[str],
) -> list[tuple[float, dict]]:
    """Rank cross-Ayah same-moshaf Ikhfa donors trimmed to target speaking tempo."""
    t_dur = float(target_item["bounds"]["duration_ms"])
    t_rate = float(target_item["rate_pps"])
    ranked: list[tuple[float, dict]] = []
    for d in pool:
        if str(d["rec"]["occurrence_id"]) in used_donor_occs:
            continue
        trimmed_b = trim_ikhfa_bounds_for_target(
            wave=d["wave"],
            sr=TARGET_SR,
            donor_bounds=d["bounds"],
            next_start_sec=d["align"].get("next_start_sec"),
            target_speaking_rate_pps=t_rate,
        )
        if not trimmed_b.get("valid"):
            continue
        if float(trimmed_b["duration_ms"]) < max(320.0, 2.0 * t_dur):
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
        orig_p_ikh = float(d["align"].get("unforced_posteriors_on_window", {}).get("p_ikhfa_max", 0.0))
        if orig_p_ikh < 0.90:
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
    valid_iz_items: list[dict],
    valid_ik_items: list[dict],
    slot: dict,
    used_ayahs_global: set[str],
    used_donor_occs: set[str],
) -> list[dict]:
    """Rank targets jointly by slot fit minus best symmetric (Izhar, Ikhfa) donor cost."""
    cf_edge_guard = 320
    candidates = []
    for t_item in valid_iz_items:
        rec = t_item["rec"]
        ak = f"{rec['sura_idx']}:{rec['aya_idx']}"
        if ak in used_ayahs_global:
            continue
        if slot["sample_type"] == "ayah_level" and not bool(rec["is_full_ayah"]):
            continue
        ts0 = int(t_item["bounds"]["start_sample"])
        ts1 = int(t_item["bounds"]["end_sample"])
        if ts0 < cf_edge_guard or ts1 + cf_edge_guard > len(t_item["wave"]):
            continue

        iz_donors = rank_izhar_donors(valid_iz_items, t_item, used_donor_occs)
        ik_donors = rank_ikhfa_donors(valid_ik_items, t_item, used_donor_occs)
        if not iz_donors or not ik_donors:
            continue

        slot_score = 0.0
        if t_item["prev2_ph"] in slot["prefer_prev2"]:
            slot_score += 25.0
        if bool(rec["is_labial_next"]) == bool(slot["prefer_labial"]):
            slot_score += 12.0
        if slot["sample_type"] == "phrase_level" and int(rec["segment_word_count"]) >= 5:
            slot_score += 5.0
        if t_item["align"]["greedy_phonemes_exact_match"]:
            slot_score += 10.0
        slot_score += float(t_item["align"]["meem_alignment_confidence"]) * 5.0

        joint_score = slot_score - (iz_donors[0][0] + ik_donors[0][0])
        candidates.append(
            {
                "joint_score": joint_score,
                "target": t_item,
                "iz_donors": [d for _, d in iz_donors],
                "ik_donors": [d for _, d in ik_donors],
            }
        )
    candidates.sort(key=lambda x: x["joint_score"], reverse=True)
    return candidates


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    logger = setup_logging()

    for d in (ORIG_PROTO_DIR, EXTRACTED_IZHAR_DIR, EXTRACTED_IKHFA_DIR, REJECTED_DIR, COMPARISONS_DIR, OUT_META_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    prior_priority = snapshot_prior_priority_metrics(OUT_META_DIR / "prototype_samples.csv")
    clean_stale_prototype_outputs(logger)

    t_start = time.time()
    occ_df = pd.read_csv(META_DIR / "tajweed_occurrences.csv", dtype={"moshaf_id": str, "segment_index": str})
    clean_df = occ_df[
        (occ_df["is_clean_segment"] == True)
        & (occ_df["phoneme_verified"] == True)
        & (occ_df["meem_mokhfah"] == "ikhfaa")
        & (occ_df["is_single_ayah"] == True)
    ].copy()
    clean_df["prev2_ph"] = [
        extract_prev2_phonemes(ph, idx)
        for ph, idx in zip(clean_df["phonemes_nospace"], clean_df["phoneme_idx"])
    ]
    clean_df["speaking_rate_pps"] = [
        compute_speaking_rate_pps(ph, dur)
        for ph, dur in zip(clean_df["phonemes_nospace"], clean_df["duration_seconds"])
    ]
    logger.info("Loaded %d clean single-ayah ikhfaa-mode occurrences with prev2_ph & rate.", len(clean_df))

    aligner = MuaalemForcedAligner(local_files_only=True)
    logger.info("Loaded MuaalemForcedAligner on %s (%s)", aligner.device, aligner.dtype)

    accepted_rows: list[dict] = []
    rejected_logs: list[dict] = []
    alignment_records: list[dict] = []
    used_ayahs_global: set[str] = set()
    used_donor_occs: set[str] = set()
    total_transfer_bytes = 0
    saved_orig_wavs: dict[str, str] = {}
    pair_idx_counter = 1

    for plan in RECITER_PAIR_PLANS:
        mid = plan["moshaf_id"]
        sub_df = clean_df[clean_df["moshaf_id"] == mid]
        needs_ayah = any(p["sample_type"] == "ayah_level" for p in plan["pairs"])
        rgs = select_row_groups_for_moshaf(sub_df, plan["preferred_shard_idx"], needs_ayah, max_rgs=3)
        logger.info("Moshaf %s: candidate RGs=%s", mid, rgs)

        valid_iz_items: list[dict] = []
        valid_ik_items: list[dict] = []
        rg_cursor = 0

        while rg_cursor < min(2, len(rgs)):
            iz_sl, ik_sl = choose_rg_shortlist(sub_df, rgs[rg_cursor], used_ayahs_global, iz_limit=28, ik_limit=22)
            v_iz, v_ik, tb = fetch_and_align_rg(rgs[rg_cursor], iz_sl, ik_sl, aligner, rejected_logs, logger)
            total_transfer_bytes += tb
            valid_iz_items.extend(v_iz)
            valid_ik_items.extend(v_ik)
            rg_cursor += 1

        logger.info("  Pool after %d RGs: %d valid Izhar | %d valid Ikhfa", rg_cursor, len(valid_iz_items), len(valid_ik_items))

        for pair_slot in plan["pairs"]:
            pair_id = f"pair_{pair_idx_counter:02d}_{mid.replace('.', '_')}"
            filled = False

            for attempt_round in range(2):
                joint_cands = rank_joint_candidates(
                    valid_iz_items, valid_ik_items, pair_slot, used_ayahs_global, used_donor_occs
                )
                try_count = 0
                for cand in joint_cands:
                    t_item = cand["target"]
                    t_rec = t_item["rec"]
                    t_ayah = f"{t_rec['sura_idx']}:{t_rec['aya_idx']}"
                    if t_ayah in used_ayahs_global:
                        continue

                    ts0 = int(t_item["bounds"]["start_sample"])
                    ts1 = int(t_item["bounds"]["end_sample"])
                    crop_info = compute_crop_window(
                        spans=t_item["align"]["spans"],
                        phonemes_spaced=str(t_rec["phonemes_spaced"]),
                        phoneme_idx=int(t_rec["phoneme_idx"]),
                        phoneme_span_len=int(t_rec["phoneme_span_len"]),
                        sample_type=pair_slot["sample_type"],
                        audio_len_samples=len(t_item["wave"]),
                        frame_dur=float(t_item["align"]["frame_duration_sec"]),
                        wave=t_item["wave"],
                        ts0=ts0,
                        ts1=ts1,
                        sr=TARGET_SR,
                        cf_ms=CF_MS,
                    )
                    orig_cropped, _, _ = apply_matched_crop_after_splice(
                        t_item["wave"], crop_info, delta_samples=0, sample_type=pair_slot["sample_type"], sr=TARGET_SR
                    )
                    orig_crop_path = COMPARISONS_DIR / f"{pair_id}_orig_crop.wav"
                    sf.write(orig_crop_path, orig_cropped, TARGET_SR, subtype="PCM_16")

                    def ensure_orig_wav(item_rec: dict, item_wave: np.ndarray, prefix: str) -> str:
                        seg_key = f"{item_rec['moshaf_id']}_{item_rec['segment_index']}"
                        if seg_key not in saved_orig_wavs:
                            p = ORIG_PROTO_DIR / f"{prefix}_{item_rec['moshaf_id']}_{item_rec['sura_idx']}_{item_rec['aya_idx']}_{item_rec['segment_index']}.wav"
                            sf.write(p, item_wave, TARGET_SR, subtype="PCM_16")
                            saved_orig_wavs[seg_key] = str(p)
                        return saved_orig_wavs[seg_key]

                    orig_full_path = str(
                        ORIG_PROTO_DIR / f"orig_{t_rec['moshaf_id']}_{t_rec['sura_idx']}_{t_rec['aya_idx']}_{t_rec['segment_index']}.wav"
                    )

                    for d_iz in cand["iz_donors"][:4]:
                        for d_ik in cand["ik_donors"][:4]:
                            try_count += 1
                            c_sid = f"{pair_id}_correct"
                            i_sid = f"{pair_id}_incorrect"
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
                                sample_type=pair_slot["sample_type"],
                                original_audio_path=orig_full_path,
                                orig_crop_path=str(orig_crop_path),
                                out_audio_dir=SYNTH_DIR / "correct" / pair_slot["sample_type"],
                                extracted_dir=EXTRACTED_IZHAR_DIR,
                                cf_ms=CF_MS,
                            )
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
                                sample_type=pair_slot["sample_type"],
                                original_audio_path=orig_full_path,
                                orig_crop_path=str(orig_crop_path),
                                out_audio_dir=SYNTH_DIR / "incorrect" / pair_slot["sample_type"],
                                extracted_izhar_dir=EXTRACTED_IZHAR_DIR,
                                extracted_ikhfa_dir=EXTRACTED_IKHFA_DIR,
                                cf_ms=CF_MS,
                            )

                            c_val, i_val, pair_ok, reason = validate_matched_pair(c_rec, i_rec, aligner)
                            if not pair_ok:
                                rejected_logs.append(
                                    {
                                        "stage": "validate_matched_pair",
                                        "moshaf_id": mid,
                                        "pair_id": pair_id,
                                        "sample_type": pair_slot["sample_type"],
                                        "occurrence_id": t_rec["occurrence_id"],
                                        "corr_donor_id": d_iz["rec"]["occurrence_id"],
                                        "inc_donor_id": d_ik["rec"]["occurrence_id"],
                                        "reason": reason,
                                    }
                                )
                                shutil.move(c_rec["audio_path"], REJECTED_DIR / f"{pair_id}_try{try_count}_correct_rejected.wav")
                                shutil.move(i_rec["audio_path"], REJECTED_DIR / f"{pair_id}_try{try_count}_incorrect_rejected.wav")
                                continue

                            ensure_orig_wav(t_rec, t_item["wave"], "orig")
                            ensure_orig_wav(d_iz["rec"], d_iz["wave"], "donor_izhar")
                            ensure_orig_wav(d_ik["rec"], d_ik["wave"], "donor_ikhfa")
                            accepted_rows.extend([c_val, i_val])
                            used_ayahs_global.add(t_ayah)
                            used_donor_occs.add(str(d_iz["rec"]["occurrence_id"]))
                            used_donor_occs.add(str(d_ik["rec"]["occurrence_id"]))
                            alignment_records.append(
                                {
                                    "pair_id": pair_id,
                                    "target_bounds": t_item["bounds"],
                                    "correct_donor_bounds": d_iz["bounds"],
                                    "incorrect_donor_bounds": d_ik["bounds"],
                                }
                            )
                            logger.info(
                                "  ACCEPTED %s (%s %s prev2=%s): C[%s jmp=%.2f fo=%.2f] I[%s jmp=%.2f fo=%.2f dur=%.0fms baaM=%.0fms] | diff=%d/%d vsOrig=%d/%d",
                                pair_id,
                                pair_slot["sample_type"],
                                t_ayah,
                                t_item["prev2_ph"],
                                c_val["validation_status"],
                                c_val["jump_ratio_max"],
                                c_val["flux_vs_orig_max"],
                                i_val["validation_status"],
                                i_val["jump_ratio_max"],
                                i_val["flux_vs_orig_max"],
                                i_val["donor_meem_dur_ms"],
                                i_val["donor_baa_margin_ms"],
                                c_val["prefix_max_abs_diff_int16"],
                                c_val["suffix_max_abs_diff_int16"],
                                c_val["prefix_vs_orig_max_abs_diff_int16"],
                                c_val["suffix_vs_orig_max_abs_diff_int16"],
                            )
                            if pair_id in prior_priority:
                                prev = prior_priority[pair_id]
                                logger.info(
                                    "    PRIORITY DELTA %s: I_jmp %s->%.2f | I_fluxOrig %s->%.2f | C_fluxOrig %s->%.2f | I_dur %s->%.0fms | I_baaM %s->%.0fms",
                                    pair_id,
                                    prev.get("i_jump"),
                                    i_val["jump_ratio_max"],
                                    prev.get("i_flux_orig"),
                                    i_val["flux_vs_orig_max"],
                                    prev.get("c_flux_orig"),
                                    c_val["flux_vs_orig_max"],
                                    prev.get("i_dur_ms"),
                                    i_val["donor_meem_dur_ms"],
                                    prev.get("i_baa_margin_ms"),
                                    i_val["donor_baa_margin_ms"],
                                )
                            pair_idx_counter += 1
                            filled = True
                            break
                        if filled:
                            break
                    if filled:
                        break
                    if orig_crop_path.exists():
                        orig_crop_path.unlink()

                if filled:
                    break
                if attempt_round == 0 and rg_cursor < len(rgs):
                    logger.info("  Fetching fallback RG 3 for moshaf %s...", mid)
                    iz_sl, ik_sl = choose_rg_shortlist(sub_df, rgs[rg_cursor], used_ayahs_global, iz_limit=28, ik_limit=22)
                    v_iz, v_ik, tb = fetch_and_align_rg(rgs[rg_cursor], iz_sl, ik_sl, aligner, rejected_logs, logger)
                    total_transfer_bytes += tb
                    valid_iz_items.extend(v_iz)
                    valid_ik_items.extend(v_ik)
                    rg_cursor += 1
                else:
                    break

            if not filled:
                logger.warning("FAILED TO FILL %s (%s) under tightened constraints!", pair_id, pair_slot)

    df = pd.DataFrame(accepted_rows)
    extra_cols = [c for c in df.columns if c not in ORDERED_PRIMARY_COLS]
    df = df[ORDERED_PRIMARY_COLS + extra_cols]

    html_path = REPORTS_DIR / "prototype_listening_review.html"
    pair_to_comp = build_paired_listening_comparisons_and_html(df, COMPARISONS_DIR, html_path)
    df["comparison_wav_path"] = [pair_to_comp[str(pid)] for pid in df["pair_id"]]

    proto_csv = OUT_META_DIR / "prototype_samples.csv"
    df.to_csv(proto_csv, index=False, encoding="utf-8")

    rej_df = pd.DataFrame(rejected_logs)
    rej_df.to_csv(REJECTED_DIR / "prototype_rejections.csv", index=False, encoding="utf-8")

    (META_DIR / "prototype_alignments.json").write_text(
        json.dumps(alignment_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    parity = compute_artifact_parity_report(df)
    st_counts = {f"{k[0]}|{k[1]}": int(v) for k, v in df.groupby(["label", "sample_type"]).size().items()}
    vs_counts = {f"{k[0]}|{k[1]}": int(v) for k, v in df.groupby(["label", "validation_status"]).size().items()}
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t_start, 2),
        "transfer_mb": round(total_transfer_bytes / 1e6, 2),
        "total_pairs": int(df["pair_id"].nunique()),
        "total_samples": int(len(df)),
        "label_counts": {str(k): int(v) for k, v in df["label"].value_counts().items()},
        "sample_type_counts": st_counts,
        "validation_status_counts": vs_counts,
        "processing_method_counts": {str(k): int(v) for k, v in df["processing_method"].value_counts().items()},
        "unique_source_ayahs": int(df["source_ayah"].nunique()),
        "max_prefix_diff_int16": int(df["prefix_max_abs_diff_int16"].max()),
        "max_suffix_diff_int16": int(df["suffix_max_abs_diff_int16"].max()),
        "max_prefix_vs_orig_diff_int16": int(df["prefix_vs_orig_max_abs_diff_int16"].max()),
        "max_suffix_vs_orig_diff_int16": int(df["suffix_vs_orig_max_abs_diff_int16"].max()),
        "total_rejected_attempts": int(len(rej_df)),
        "rejection_reasons": {str(k): int(v) for k, v in rej_df["reason"].value_counts().items()} if not rej_df.empty else {},
        "artifact_parity": parity,
    }
    (META_DIR / "prototype_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    logger.info(
        "Stage 3 Matched-Pair Prototype COMPLETE in %.1fs | pairs=%d | samples=%d | rejected=%d | max_diff=%d/%d (vsOrig %d/%d) | transfer=%.2f MB",
        time.time() - t_start,
        df["pair_id"].nunique(),
        len(df),
        len(rej_df),
        int(df["prefix_max_abs_diff_int16"].max()),
        int(df["suffix_max_abs_diff_int16"].max()),
        int(df["prefix_vs_orig_max_abs_diff_int16"].max()),
        int(df["suffix_vs_orig_max_abs_diff_int16"].max()),
        total_transfer_bytes / 1e6,
    )
    logger.info("Validation statuses:\n%s", df.groupby(["label", "validation_status"]).size().to_string())


if __name__ == "__main__":
    main()
