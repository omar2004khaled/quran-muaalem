"""GPU-accelerated Madd (المد) duration base-dataset builder across all 12 Tajweed types.

Reads the exact same 8 cached Parquet shards from ``obadx/muaalem-annotated-v3`` as
``ghunnah_duration_dataset`` and enforces the EXACT SAME reciter-grouped split:
  - Train reciters: ``0, 3, 6, 11, 25, 28``
  - Val reciter:    ``30`` (100% unseen during training)
  - Test reciter:   ``29`` (100% unseen during training & validation)

This guarantees zero reciter leakage when training the Joint Ghunnah + Madd 24-layer LoRA.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import random
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
from tqdm import tqdm

from ..ghunnah_dataset.forced_aligner import AlignmentResult, CTCForcedAligner, TARGET_SAMPLE_RATE
from ..ghunnah_dataset.pipeline import decode_parquet_audio
from .madd_detector import (
    MaddOccurrence,
    SegmentContextInfo,
    classify_segment_context,
    detect_madd_occurrences,
)

logger = logging.getLogger(__name__)

DEFAULT_SHARDS: tuple[str, ...] = (
    "moshaf_25.0/train-00004-of-00005.parquet",
    "moshaf_30.0/train-00006-of-00007.parquet",
    "moshaf_29.0/train-00006-of-00007.parquet",
    "moshaf_11.0/train-00005-of-00006.parquet",
    "moshaf_3.0/train-00005-of-00006.parquet",
    "moshaf_28.0/train-00007-of-00008.parquet",
    "moshaf_6.0/train-00009-of-00010.parquet",
    "moshaf_0.0/train-00006-of-00007.parquet",
)

# Exact same leak-free reciter split used by Ghunnah V2 so Joint Ghunnah + Madd has zero leakage
DEFAULT_VAL_RECITERS: tuple[int, ...] = (30,)
DEFAULT_TEST_RECITERS: tuple[int, ...] = (29,)

# Rare Madd types are prioritized (kept first before capping common Tabii/Aared)
RARE_MADD_TYPES = {
    "madd_lazim_kalimi",
    "madd_lazim_harfi",
    "madd_leen",
    "madd_silah_kubra",
    "madd_muttasil_waqf",
    "madd_munfasil",
    "madd_muttasil",
}

MADD_CONTEXT_LEVELS = (
    "isolated_madd",
    "window_2_words",
    "full_ayah",
    "multi_ayah_original",
)


@dataclass
class MaddPipelineConfig:
    """Configuration for Madd duration base-dataset generation."""

    output_dir: Path
    dataset_repo: str = "obadx/muaalem-annotated-v3"
    shards: list[str] = field(default_factory=lambda: list(DEFAULT_SHARDS))
    model_name_or_path: str = "obadx/muaalem-model-v3_2"
    device: str | None = None
    batch_size: int = 12
    seed: int = 42

    val_reciters: tuple[int, ...] = DEFAULT_VAL_RECITERS
    test_reciters: tuple[int, ...] = DEFAULT_TEST_RECITERS

    # Alignment & duration quality thresholds
    min_match_ratio: float = 0.98
    min_alignment_prob: float = 0.12
    min_madd_dur_sec: float = 0.06
    max_madd_dur_sec: float = 3.20
    max_segment_dur_sec: float = 24.0

    # Per-reciter & per-type caps so rare Madd types are heavily represented
    # while total clip count stays ~4,000-5,000 (~3 min build on RTX 4060)
    max_rows_per_reciter_common: int = 160
    max_rows_per_reciter_rare: int = 240
    max_occurrences_per_segment: int = 3
    isolated_pad_ms: float = 25.0
    window_outer_pad_ms: float = 45.0


def _resolve_shards(repo_id: str, shards: Sequence[str]) -> list[Path]:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import hf_hub_download

    paths: list[Path] = []
    for rel in shards:
        try:
            local_p = hf_hub_download(
                repo_id, rel, repo_type="dataset", local_files_only=True
            )
        except Exception:
            logger.info("Downloading shard %s from %s ...", rel, repo_id)
            local_p = hf_hub_download(repo_id, rel, repo_type="dataset")
        paths.append(Path(local_p))
    return paths


def _extract_madd_contexts(
    audio: np.ndarray,
    sr: int,
    alignment: AlignmentResult,
    occ: MaddOccurrence,
    ctx_info: SegmentContextInfo,
    cfg: MaddPipelineConfig,
) -> dict[str, dict[str, Any]]:
    """Slice isolated_madd, window_2_words, full_ayah, and multi_ayah_original clips."""
    out: dict[str, dict[str, Any]] = {}
    n_samples = len(audio)
    m_start, m_end = alignment.char_range_to_seconds(
        occ.nospace_start, occ.nospace_end, max_outer_pad_sec=0.035
    )
    m_dur = m_end - m_start
    if not (cfg.min_madd_dur_sec <= m_dur <= cfg.max_madd_dur_sec):
        return out

    # 1. isolated_madd (onset syllable + madd + optional coda)
    iso_s, iso_e = alignment.char_range_to_seconds(
        occ.isolated_nospace_start, occ.isolated_nospace_end, max_outer_pad_sec=0.035
    )
    pad_iso = cfg.isolated_pad_ms / 1000.0
    c_s = max(0.0, iso_s - pad_iso)
    c_e = min(alignment.duration_sec, iso_e + pad_iso)
    s_i = max(0, int(round(c_s * sr)))
    e_i = min(n_samples, int(round(c_e * sr)))
    if e_i - s_i >= int(0.08 * sr):
        loc_ms = max(0.0, m_start - (s_i / float(sr)))
        loc_me = min((e_i - s_i) / float(sr), m_end - (s_i / float(sr)))
        if loc_me - loc_ms >= cfg.min_madd_dur_sec:
            out["isolated_madd"] = {
                "audio": audio[s_i:e_i].copy(),
                "madd_start_sec": loc_ms,
                "madd_end_sec": loc_me,
                "target_phonemes": occ.isolated_phonemes_nospace,
                "madd_ph_start": occ.nospace_start - occ.isolated_nospace_start,
                "madd_ph_end": occ.nospace_end - occ.isolated_nospace_start,
            }

    # 2. window_2_words
    if (
        occ.has_window_2_words
        and occ.window_nospace_start is not None
        and occ.window_nospace_end is not None
        and occ.window_phonemes_nospace
    ):
        w_s, w_e = alignment.char_range_to_seconds(
            occ.window_nospace_start, occ.window_nospace_end, max_outer_pad_sec=0.040
        )
        pad_w = cfg.window_outer_pad_ms / 1000.0
        c_s = max(0.0, w_s - pad_w)
        c_e = min(alignment.duration_sec, w_e + pad_w)
        s_i = max(0, int(round(c_s * sr)))
        e_i = min(n_samples, int(round(c_e * sr)))
        if e_i - s_i >= int(0.25 * sr):
            loc_ms = max(0.0, m_start - (s_i / float(sr)))
            loc_me = min((e_i - s_i) / float(sr), m_end - (s_i / float(sr)))
            if loc_me - loc_ms >= cfg.min_madd_dur_sec:
                out["window_2_words"] = {
                    "audio": audio[s_i:e_i].copy(),
                    "madd_start_sec": loc_ms,
                    "madd_end_sec": loc_me,
                    "target_phonemes": occ.window_phonemes_nospace,
                    "madd_ph_start": occ.nospace_start - occ.window_nospace_start,
                    "madd_ph_end": occ.nospace_end - occ.window_nospace_start,
                }

    # 3. full_ayah
    if ctx_info.is_full_ayah:
        out["full_ayah"] = {
            "audio": audio.copy(),
            "madd_start_sec": m_start,
            "madd_end_sec": m_end,
            "target_phonemes": occ.segment_phonemes_nospace,
            "madd_ph_start": occ.nospace_start,
            "madd_ph_end": occ.nospace_end,
        }

    # 4. multi_ayah_original
    if ctx_info.is_multi_ayah_original:
        out["multi_ayah_original"] = {
            "audio": audio.copy(),
            "madd_start_sec": m_start,
            "madd_end_sec": m_end,
            "target_phonemes": occ.segment_phonemes_nospace,
            "madd_ph_start": occ.nospace_start,
            "madd_ph_end": occ.nospace_end,
        }

    return out


def _select_occurrences_diverse(
    occs: list[MaddOccurrence],
    max_k: int,
    rng: random.Random,
) -> list[MaddOccurrence]:
    """Pick up to ``max_k`` occurrences from one segment, strongly prioritizing rare Madd types."""
    if len(occs) <= max_k:
        return occs
    rare = [o for o in occs if o.madd_type in RARE_MADD_TYPES]
    mid = [o for o in occs if o.madd_type not in RARE_MADD_TYPES and o.madd_type != "madd_tabii"]
    common = [o for o in occs if o.madd_type == "madd_tabii"]
    rng.shuffle(rare)
    rng.shuffle(mid)
    rng.shuffle(common)
    chosen: list[MaddOccurrence] = []
    seen_types: set[str] = set()
    for pool in (rare, mid, common):
        for o in pool:
            if len(chosen) >= max_k:
                break
            if o.madd_type not in seen_types:
                chosen.append(o)
                seen_types.add(o.madd_type)
    for pool in (rare, mid, common):
        for o in pool:
            if len(chosen) >= max_k:
                break
            if o not in chosen:
                chosen.append(o)
    return chosen


def run_madd_dataset_pipeline(cfg: MaddPipelineConfig) -> dict[str, Any]:
    """Build the verified multi-type Madd base dataset from the 8 cached parquet shards."""
    out_dir = Path(cfg.output_dir)
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(cfg.seed)
    shard_paths = _resolve_shards(cfg.dataset_repo, cfg.shards)

    aligner = CTCForcedAligner(
        model_name_or_path=cfg.model_name_or_path,
        device=cfg.device,
    )

    val_set = set(int(r) for r in cfg.val_reciters)
    test_set = set(int(r) for r in cfg.test_reciters)

    all_rows_meta: list[dict[str, Any]] = []
    clip_counter = 0

    for shard_rel, shard_path in zip(cfg.shards, shard_paths):
        logger.info("Scanning shard %s ...", shard_rel)
        # First pass: read light metadata columns only (instant!) to prioritize rare Madd types
        meta_tbl = pq.read_table(
            shard_path,
            columns=[
                "segment_index",
                "moshaf_id",
                "reciter_id",
                "phonemes",
                "uthmani",
                "has_quran",
                "has_istiaatha",
                "has_bismillah",
                "has_sadaka",
                "start_span",
                "end_span",
                "match_ratio",
            ],
        )
        n_rows = meta_tbl.num_rows
        rare_indices: list[int] = []
        multi_indices: list[int] = []
        mid_indices: list[int] = []
        common_indices: list[int] = []
        row_occs: dict[int, tuple[list[MaddOccurrence], SegmentContextInfo]] = {}

        cols = {c: meta_tbl[c].to_pylist() for c in meta_tbl.column_names}
        for i in range(n_rows):
            if not cols["has_quran"][i]:
                continue
            mr = cols["match_ratio"][i]
            if mr is not None and float(mr) < cfg.min_match_ratio:
                continue
            ph = cols["phonemes"][i] or ""
            uth = cols["uthmani"][i] or ""
            if not ph:
                continue
            occs = detect_madd_occurrences(ph, uth, include_leen=True)
            if not occs:
                continue
            row_dict = {
                "has_quran": cols["has_quran"][i],
                "has_istiaatha": cols["has_istiaatha"][i],
                "has_bismillah": cols["has_bismillah"][i],
                "has_sadaka": cols["has_sadaka"][i],
                "start_span": cols["start_span"][i],
                "end_span": cols["end_span"][i],
            }
            ctx_info = classify_segment_context(row_dict)
            if not (ctx_info.is_full_ayah or ctx_info.is_multi_ayah_original or any(o.has_window_2_words for o in occs)):
                continue
            row_occs[i] = (occs, ctx_info)
            types_here = {o.madd_type for o in occs}
            if types_here & RARE_MADD_TYPES:
                rare_indices.append(i)
            elif ctx_info.is_multi_ayah_original:
                multi_indices.append(i)
            elif types_here - {"madd_tabii"}:
                mid_indices.append(i)
            else:
                common_indices.append(i)

        rng.shuffle(rare_indices)
        rng.shuffle(multi_indices)
        rng.shuffle(mid_indices)
        rng.shuffle(common_indices)

        selected_indices = sorted(
            set(
                rare_indices[: cfg.max_rows_per_reciter_rare]
                + multi_indices[:60]
                + mid_indices[: cfg.max_rows_per_reciter_common]
                + common_indices[: (cfg.max_rows_per_reciter_common // 2)]
            )
        )
        logger.info(
            "Shard %s: selected %d/%d rows (rare=%d, multi=%d, mid=%d, common=%d)",
            shard_rel,
            len(selected_indices),
            n_rows,
            min(len(rare_indices), cfg.max_rows_per_reciter_rare),
            min(len(multi_indices), 60),
            min(len(mid_indices), cfg.max_rows_per_reciter_common),
            min(len(common_indices), cfg.max_rows_per_reciter_common // 2),
        )

        # Read audio only for the selected rows
        full_tbl = pq.read_table(shard_path, columns=["audio"]).take(selected_indices)
        audios_col = full_tbl["audio"].to_pylist()

        # Process in GPU batches for forced alignment
        batch_waves: list[np.ndarray] = []
        batch_phs: list[str] = []
        batch_meta: list[tuple[int, int, str, str, list[MaddOccurrence], SegmentContextInfo]] = []

        def _flush_batch() -> None:
            nonlocal clip_counter
            if not batch_waves:
                return
            try:
                alignments = aligner.align_batch(batch_waves, batch_phs)
            except Exception as exc:
                logger.warning("Batch align failed (%s); falling back per-item", exc)
                alignments = []
                for w_i, p_i in zip(batch_waves, batch_phs):
                    try:
                        alignments.append(aligner.align_batch([w_i], [p_i])[0])
                    except Exception:
                        alignments.append(None)

            for wav, aln, (row_idx, rec_id, seg_id, uth_txt, occs_sel, ctx_info) in zip(
                batch_waves, alignments, batch_meta
            ):
                if aln is None:
                    continue
                split_name = (
                    "val"
                    if rec_id in val_set
                    else ("test" if rec_id in test_set else "train")
                )
                src_id = f"r{rec_id}_{seg_id}"
                for occ in occs_sel:
                    run_spans = aln.spans[occ.nospace_start : occ.nospace_end]
                    if not run_spans:
                        continue
                    mean_p = float(np.mean([sp.prob for sp in run_spans]))
                    if mean_p < cfg.min_alignment_prob:
                        continue

                    ctx_map = _extract_madd_contexts(
                        wav, TARGET_SAMPLE_RATE, aln, occ, ctx_info, cfg
                    )
                    for ctx_name, cdata in ctx_map.items():
                        clip_counter += 1
                        clip_id = f"madd_{split_name}_r{rec_id}_{clip_counter:06d}"
                        rel_wav = Path("audio") / split_name / ctx_name / f"{clip_id}.wav"
                        abs_wav = out_dir / rel_wav
                        abs_wav.parent.mkdir(parents=True, exist_ok=True)
                        sf.write(str(abs_wav), cdata["audio"], TARGET_SAMPLE_RATE, subtype="PCM_16")

                        dur_sec = len(cdata["audio"]) / float(TARGET_SAMPLE_RATE)
                        all_rows_meta.append(
                            {
                                "clip_id": clip_id,
                                "pair_id": clip_id,
                                "split": split_name,
                                "source_id": src_id,
                                "reciter_id": rec_id,
                                "context_level": ctx_name,
                                "madd_type": occ.madd_type,
                                "madd_family": occ.madd_family,
                                "madd_symbol": occ.madd_symbol,
                                "original_symbol_count": occ.original_symbol_count,
                                "madd_start_sec": round(float(cdata["madd_start_sec"]), 5),
                                "madd_end_sec": round(float(cdata["madd_end_sec"]), 5),
                                "madd_duration_sec": round(
                                    float(cdata["madd_end_sec"] - cdata["madd_start_sec"]), 5
                                ),
                                "clip_duration_sec": round(dur_sec, 5),
                                "madd_ph_start": int(cdata["madd_ph_start"]),
                                "madd_ph_end": int(cdata["madd_ph_end"]),
                                "target_phonemes": str(cdata["target_phonemes"]),
                                "alignment_prob": round(mean_p, 4),
                                "sura_idx": ctx_info.sura_idx,
                                "start_aya_idx": ctx_info.start_aya_idx,
                                "end_aya_idx": ctx_info.end_aya_idx,
                                "num_ayahs_spanned": ctx_info.num_ayahs_spanned,
                                "audio_path": rel_wav.as_posix(),
                                "uthmani_text": uth_txt,
                            }
                        )

            batch_waves.clear()
            batch_phs.clear()
            batch_meta.clear()

        for sel_pos, row_idx in enumerate(
            tqdm(selected_indices, desc=f"Align {shard_rel.split('/')[0]}", unit="row")
        ):
            try:
                wav, sr = decode_parquet_audio(audios_col[sel_pos])
            except Exception:
                continue
            dur = len(wav) / float(sr)
            if dur < 0.20 or dur > cfg.max_segment_dur_sec:
                continue
            occs_all, ctx_info = row_occs[row_idx]
            occs_sel = _select_occurrences_diverse(
                occs_all, cfg.max_occurrences_per_segment, rng
            )
            ph_nospace = occs_sel[0].segment_phonemes_nospace
            if not ph_nospace:
                continue
            rec_id = int(round(float(cols["moshaf_id"][row_idx])))
            seg_id = str(cols["segment_index"][row_idx])
            uth_txt = str(cols["uthmani"][row_idx] or "")

            batch_waves.append(wav)
            batch_phs.append(ph_nospace)
            batch_meta.append((row_idx, rec_id, seg_id, uth_txt, occs_sel, ctx_info))
            if len(batch_waves) >= cfg.batch_size:
                _flush_batch()
        _flush_batch()

    df = pd.DataFrame(all_rows_meta)
    df.to_csv(out_dir / "metadata.csv", index=False, encoding="utf-8")

    # Leakage verification
    train_rec = set(df[df["split"] == "train"]["reciter_id"].unique().tolist())
    val_rec = set(df[df["split"] == "val"]["reciter_id"].unique().tolist())
    test_rec = set(df[df["split"] == "test"]["reciter_id"].unique().tolist())
    rec_overlap = len((train_rec & val_rec) | (train_rec & test_rec) | (val_rec & test_rec))

    report = {
        "checks_passed": bool(len(df) > 0 and rec_overlap == 0),
        "total_base_clips": int(len(df)),
        "unique_sources": int(df["source_id"].nunique()) if len(df) else 0,
        "unique_reciters": int(df["reciter_id"].nunique()) if len(df) else 0,
        "train_reciters": sorted(train_rec),
        "val_reciters": sorted(val_rec),
        "test_reciters": sorted(test_rec),
        "reciter_split_overlap": rec_overlap,
        "counts_by_split": dict(Counter(df["split"].tolist())),
        "counts_by_context": dict(Counter(df["context_level"].tolist())),
        "counts_by_madd_type": dict(Counter(df["madd_type"].tolist())),
        "counts_by_madd_symbol": dict(Counter(df["madd_symbol"].tolist())),
        "counts_by_original_len": {
            str(k): int(v) for k, v in sorted(Counter(df["original_symbol_count"].tolist()).items())
        },
    }
    (out_dir / "verification_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Madd dataset built: %d base clips -> %s", len(df), out_dir)
    return report
