"""End-to-end Quranic ghunnah duration dataset builder.

Reads Parquet shards from ``obadx/muaalem-annotated-v3`` (or local Parquet files),
runs GPU CTC forced alignment, builds clean leak-free splits, extracts all 4
context levels (``isolated_ghunnah``, ``window_2_words``, ``full_ayah``,
``multi_ayah_original``), generates artifact-matched ``(normal_spliced, extended_plus2)``
pairs using the single shared splicing engine, and writes WAV files plus
``metadata.csv`` and ``metadata.jsonl``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import random
from typing import Literal, Sequence

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from tqdm import tqdm

from .forced_aligner import AlignmentResult, CTCForcedAligner, TARGET_SAMPLE_RATE
from .ghunnah_detector import (
    GhunnahOccurrence,
    SegmentContextInfo,
    apply_symbol_extension,
    classify_segment_context,
    detect_ghunnah_occurrences,
)
from .splicer import (
    SpliceMode,
    build_ghunnah_pair_waveforms,
    extract_two_symbol_chunk,
)

logger = logging.getLogger(__name__)

CONTEXT_LEVELS = (
    "isolated_ghunnah",
    "window_2_words",
    "full_ayah",
    "multi_ayah_original",
)

SplitBy = Literal["reciter", "source_clip", "auto"]


@dataclass
class PipelineConfig:
    """Configuration for ghunnah duration dataset generation."""

    output_dir: Path
    dataset_repo: str = "obadx/muaalem-annotated-v3"
    shards: list[str] = field(default_factory=list)
    local_parquet_paths: list[Path] = field(default_factory=list)
    model_name_or_path: str = "obadx/muaalem-model-v3_2"
    device: str | None = None
    batch_size: int = 8
    seed: int = 42

    # Filtering & acoustic quality thresholds
    min_match_ratio: float = 0.98
    min_alignment_prob: float = 0.15
    min_ghunnah_dur_sec: float = 0.10
    max_ghunnah_dur_sec: float = 2.50
    min_two_symbol_dur_sec: float = 0.045
    max_segment_dur_sec: float = 30.0
    include_idgham_naqis: bool = True

    # Context extraction parameters
    isolated_pad_ms: float = 25.0
    window_outer_pad_ms: float = 45.0
    max_occurrences_per_segment: int = 3
    max_pairs_per_context: int | None = None
    max_pairs_per_shard_context: int | None = None

    # Splicing parameters (applied identically to normal_spliced and extended_plus2)
    splice_mode: SpliceMode = "cross_clip"
    crossfade_ms: float = 4.0
    max_donor_dur_ratio_diff: float = 0.35

    # Split configuration (zero leakage)
    split_by: SplitBy = "auto"
    val_ratio: float = 0.10
    test_ratio: float = 0.10

    # Verification & listening samples
    num_sample_pairs: int = 12


@dataclass
class _AlignedCandidate:
    """Intermediate aligned occurrence stored before donor matching & WAV export."""

    source_id: str
    moshaf_id: str
    reciter_id: int
    segment_index: str
    split: str
    sura_idx: int | None
    start_aya_idx: int | None
    end_aya_idx: int | None
    num_ayahs_spanned: int
    source_ts_start: float | None
    source_ts_end: float | None
    uthmani_text: str
    ctx_info: SegmentContextInfo
    occurrence: GhunnahOccurrence
    symbol_boundaries_sec: list[float]
    alignment_prob: float
    # Context-specific waveforms and local symbol boundaries
    contexts: dict[str, tuple[np.ndarray, list[float], str, int, int]]
    # Extracted 2-symbol chunk from this occurrence for the donor pool
    donor_two_symbol_chunk: np.ndarray


def decode_parquet_audio(audio_cell: dict) -> tuple[np.ndarray, int]:
    """Decode HF Parquet audio struct ({'bytes': ..., 'path': ...}) to float32 mono."""
    raw_bytes = audio_cell.get("bytes")
    if raw_bytes is not None:
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    elif audio_cell.get("path"):
        wav, sr = sf.read(audio_cell["path"], dtype="float32", always_2d=False)
    else:
        raise ValueError("Audio cell contains neither 'bytes' nor 'path'")

    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    wav = np.asarray(wav, dtype=np.float32)

    if sr != TARGET_SAMPLE_RATE:
        import librosa

        wav = librosa.resample(wav, orig_sr=sr, target_sr=TARGET_SAMPLE_RATE).astype(
            np.float32
        )
        sr = TARGET_SAMPLE_RATE
    return wav, sr


def _stable_unit_hash(key: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    val = int.from_bytes(digest[:8], "big")
    return val / float(1 << 64)


def assign_splits(
    candidates: list[_AlignedCandidate],
    split_by: SplitBy,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> str:
    """Assign ``train``/``val``/``test`` splits with zero source-clip leakage.

    If ``split_by == "reciter"`` (or ``"auto"`` with >= 6 unique reciters where
    multiple reciters also have multi-ayah segments), splits are grouped by
    ``reciter_id``. Otherwise splits are grouped strictly by ``source_id``
    (ensuring all context levels and both duration classes derived from the same
    source recording stay in the exact same split).
    """
    unique_reciters = sorted({c.reciter_id for c in candidates})
    multi_reciters = sorted(
        {c.reciter_id for c in candidates if "multi_ayah_original" in c.contexts}
    )

    effective_mode: str
    if split_by == "reciter":
        effective_mode = "reciter"
    elif split_by == "source_clip":
        effective_mode = "source_clip"
    else:
        effective_mode = (
            "reciter"
            if (len(unique_reciters) >= 6 and len(multi_reciters) >= 3)
            else "source_clip"
        )

    if effective_mode == "reciter" and len(unique_reciters) >= 3:
        rng = random.Random(seed)
        reciter_to_split: dict[int, str] = {}
        # First stratify reciters that have multi_ayah_original so every split gets some
        multi_pool = list(multi_reciters)
        rng.shuffle(multi_pool)
        other_pool = [r for r in unique_reciters if r not in set(multi_reciters)]
        rng.shuffle(other_pool)

        n_val_total = max(1, int(round(len(unique_reciters) * val_ratio)))
        n_test_total = max(1, int(round(len(unique_reciters) * test_ratio)))

        val_reciters: set[int] = set()
        test_reciters: set[int] = set()

        if len(multi_pool) >= 3:
            val_reciters.add(multi_pool.pop())
            test_reciters.add(multi_pool.pop())
        remaining = multi_pool + other_pool
        rng.shuffle(remaining)

        while len(val_reciters) < n_val_total and len(remaining) > 1:
            val_reciters.add(remaining.pop())
        while len(test_reciters) < n_test_total and len(remaining) > 1:
            test_reciters.add(remaining.pop())

        for r in unique_reciters:
            if r in val_reciters:
                reciter_to_split[r] = "val"
            elif r in test_reciters:
                reciter_to_split[r] = "test"
            else:
                reciter_to_split[r] = "train"

        for c in candidates:
            c.split = reciter_to_split[c.reciter_id]
        return "reciter"

    # Strict source_id grouped split (stratified by multi_ayah vs non-multi_ayah)
    source_to_split: dict[str, str] = {}
    for c in candidates:
        if c.source_id not in source_to_split:
            u = _stable_unit_hash(c.source_id, seed)
            if u < test_ratio:
                source_to_split[c.source_id] = "test"
            elif u < test_ratio + val_ratio:
                source_to_split[c.source_id] = "val"
            else:
                source_to_split[c.source_id] = "train"
        c.split = source_to_split[c.source_id]
    return "source_clip"


def _download_shards(repo_id: str, shards: Sequence[str]) -> list[Path]:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import hf_hub_download

    paths: list[Path] = []
    for rel in shards:
        logger.info("Fetching shard %s from %s ...", rel, repo_id)
        local_p = hf_hub_download(repo_id, rel, repo_type="dataset")
        paths.append(Path(local_p))
    return paths


def _extract_contexts_for_occurrence(
    wave: np.ndarray,
    sr: int,
    alignment: AlignmentResult,
    occ: GhunnahOccurrence,
    ctx_info: SegmentContextInfo,
    cfg: PipelineConfig,
) -> tuple[list[float], float, dict[str, tuple[np.ndarray, list[float], str, int, int]]] | None:
    """Validate an aligned occurrence and slice eligible context waveforms."""
    sym_bounds = alignment.ghunnah_symbol_boundaries_sec(
        occ.nospace_start, occ.nospace_end
    )
    g_start = sym_bounds[0]
    g_end = sym_bounds[-1]
    g_dur = g_end - g_start
    two_sym_dur = sym_bounds[2] - sym_bounds[0]
    g_prob = alignment.ghunnah_mean_prob(occ.nospace_start, occ.nospace_end)

    if g_prob < cfg.min_alignment_prob:
        return None
    if not (cfg.min_ghunnah_dur_sec <= g_dur <= cfg.max_ghunnah_dur_sec):
        return None
    if two_sym_dur < cfg.min_two_symbol_dur_sec:
        return None

    dur = len(wave) / float(sr)
    contexts: dict[str, tuple[np.ndarray, list[float], str, int, int]] = {}

    # 1. isolated_ghunnah
    iso_pad = cfg.isolated_pad_ms / 1000.0
    iso_start = max(0.0, g_start - iso_pad)
    iso_end = min(dur, g_end + iso_pad)
    iso_s = int(round(iso_start * sr))
    iso_e = min(len(wave), int(round(iso_end * sr)))
    if iso_e - iso_s >= 32:
        local_iso_bounds = [max(0.0, b - iso_start) for b in sym_bounds]
        contexts["isolated_ghunnah"] = (
            wave[iso_s:iso_e].copy(),
            local_iso_bounds,
            occ.isolated_phonemes_nospace,
            0,
            occ.original_symbol_count,
        )

    # 2. window_2_words
    if (
        occ.has_window_2_words
        and occ.window_nospace_start is not None
        and occ.window_nospace_end is not None
        and occ.window_phonemes_nospace is not None
    ):
        w_start, w_end = alignment.char_range_to_seconds(
            occ.window_nospace_start,
            occ.window_nospace_end,
            max_outer_pad_sec=cfg.window_outer_pad_ms / 1000.0,
        )
        # Ensure window fully encloses the ghunnah span
        w_start = min(w_start, g_start)
        w_end = max(w_end, g_end)
        ws = int(round(w_start * sr))
        we = min(len(wave), int(round(w_end * sr)))
        if we - ws >= 64:
            local_w_bounds = [max(0.0, b - w_start) for b in sym_bounds]
            local_g_start = occ.nospace_start - occ.window_nospace_start
            local_g_end = occ.nospace_end - occ.window_nospace_start
            contexts["window_2_words"] = (
                wave[ws:we].copy(),
                local_w_bounds,
                occ.window_phonemes_nospace,
                local_g_start,
                local_g_end,
            )

    # 3. full_ayah
    if ctx_info.is_full_ayah:
        contexts["full_ayah"] = (
            wave.copy(),
            list(sym_bounds),
            occ.segment_phonemes_nospace,
            occ.nospace_start,
            occ.nospace_end,
        )

    # 4. multi_ayah_original (strictly continuous original multi-ayah segment, NO stitching)
    if ctx_info.is_multi_ayah_original:
        contexts["multi_ayah_original"] = (
            wave.copy(),
            list(sym_bounds),
            occ.segment_phonemes_nospace,
            occ.nospace_start,
            occ.nospace_end,
        )

    if not contexts:
        return None
    return sym_bounds, g_prob, contexts


def _select_donor_chunk(
    host: _AlignedCandidate,
    donor_pool: dict[tuple[str, int, str], list[_AlignedCandidate]],
    max_dur_ratio_diff: float,
    rng: random.Random,
) -> tuple[np.ndarray | None, str]:
    """Select a same-split, same-reciter, same-ghunnah-symbol donor from ANOTHER source_id."""
    key = (host.split, host.reciter_id, host.occurrence.ghunnah_symbol)
    pool = donor_pool.get(key, [])
    if not pool:
        return None, "self"

    host_len = len(host.donor_two_symbol_chunk)
    eligible = [
        d
        for d in pool
        if d.source_id != host.source_id
        and abs(len(d.donor_two_symbol_chunk) - host_len) / max(1, host_len)
        <= max_dur_ratio_diff
    ]
    if not eligible:
        # Relax duration tolerance within same split + reciter + symbol before falling back to self
        eligible = [d for d in pool if d.source_id != host.source_id]
    if not eligible:
        return None, "self"

    # Sort by duration closeness and sample among the top-5 closest matches for diversity
    eligible.sort(key=lambda d: abs(len(d.donor_two_symbol_chunk) - host_len))
    top_k = eligible[: min(5, len(eligible))]
    chosen = rng.choice(top_k)
    return chosen.donor_two_symbol_chunk, chosen.source_id


def _sanitize_id(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in text)


def run_pipeline(cfg: PipelineConfig) -> dict:
    """Execute the full ghunnah duration dataset generation pipeline."""
    out_dir = Path(cfg.output_dir)
    audio_root = out_dir / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_root.mkdir(parents=True, exist_ok=True)

    parquet_paths: list[Path] = list(cfg.local_parquet_paths)
    if cfg.shards:
        parquet_paths.extend(_download_shards(cfg.dataset_repo, cfg.shards))
    if not parquet_paths:
        raise ValueError("Provide at least one shard or local parquet path")

    aligner = CTCForcedAligner(
        model_name_or_path=cfg.model_name_or_path,
        device=cfg.device,
    )

    rng = random.Random(cfg.seed)
    candidates: list[_AlignedCandidate] = []
    # Track pair budgets per context so bounded runs cover all 4 contexts evenly
    ctx_counts: dict[str, int] = {k: 0 for k in CONTEXT_LEVELS}

    read_cols = [
        "audio",
        "segment_index",
        "moshaf_id",
        "reciter_id",
        "duration_seconds",
        "timestamp_seconds",
        "uthmani",
        "has_quran",
        "has_istiaatha",
        "has_bismillah",
        "has_sadaka",
        "start_span",
        "end_span",
        "match_ratio",
        "phonemes",
    ]

    for p_path in parquet_paths:
        logger.info("Scanning parquet shard: %s", p_path)
        shard_ctx_counts: dict[str, int] = {k: 0 for k in CONTEXT_LEVELS}
        pf = pq.ParquetFile(p_path)
        # First read lightweight non-audio columns to pre-filter rows before decoding audio
        meta_cols = [c for c in read_cols if c != "audio"]
        meta_tbl = pf.read(columns=meta_cols)
        meta_rows = meta_tbl.to_pylist()

        # Select row indices that have ghunnahs and contribute to needed contexts
        selected_indices: list[tuple[int, SegmentContextInfo, list[GhunnahOccurrence]]] = []
        for idx, row in enumerate(meta_rows):
            if not row.get("has_quran"):
                continue
            if float(row.get("match_ratio") or 0.0) < cfg.min_match_ratio:
                continue
            dur = float(row.get("duration_seconds") or 0.0)
            if dur <= 0.3 or dur > cfg.max_segment_dur_sec:
                continue
            ph = row.get("phonemes") or ""
            uth = row.get("uthmani") or ""
            if not ph:
                continue

            occs = detect_ghunnah_occurrences(
                ph, uthmani_text=uth, include_idgham_naqis=cfg.include_idgham_naqis
            )
            if not occs:
                continue
            ctx_info = classify_segment_context(row)
            selected_indices.append((idx, ctx_info, occs))

        # Prioritize multi_ayah_original first so we never miss continuous multi-ayah segments
        selected_indices.sort(
            key=lambda item: (
                0 if item[1].is_multi_ayah_original else (1 if item[1].is_full_ayah else 2),
                item[0],
            )
        )

        if not selected_indices:
            continue

        # Read audio column once for the shard and index directly
        audio_col = pf.read(columns=["audio"]).column("audio")

        # Process in GPU batches
        batch_items: list[tuple[dict, np.ndarray, SegmentContextInfo, list[GhunnahOccurrence]]] = []

        def _flush_batch() -> None:
            if not batch_items:
                return
            waves = [b[1] for b in batch_items]
            ph_list = [b[3][0].segment_phonemes_nospace for b in batch_items]
            alignments = aligner.align_batch(waves, ph_list, sample_rate=TARGET_SAMPLE_RATE)

            for (row, wave, ctx_info, occs), aln in zip(batch_items, alignments):
                if aln is None:
                    continue
                # Pick up to max_occurrences_per_segment diverse occurrences (favoring ن & م balance)
                chosen_occs = occs
                if len(chosen_occs) > cfg.max_occurrences_per_segment:
                    # Keep at least one م and one ن if both exist
                    noon_occs = [o for o in chosen_occs if o.ghunnah_consonant == "ن"]
                    meem_occs = [o for o in chosen_occs if o.ghunnah_consonant == "م"]
                    picked: list[GhunnahOccurrence] = []
                    if meem_occs:
                        picked.append(meem_occs[0])
                    if noon_occs and len(picked) < cfg.max_occurrences_per_segment:
                        picked.append(noon_occs[0])
                    for o in chosen_occs:
                        if o not in picked and len(picked) < cfg.max_occurrences_per_segment:
                            picked.append(o)
                    chosen_occs = picked

                source_id = f"{row['moshaf_id']}::{row['segment_index']}"
                ts = row.get("timestamp_seconds") or []
                ts_start = float(ts[0]) if len(ts) >= 1 else None
                ts_end = float(ts[1]) if len(ts) >= 2 else None

                for occ in chosen_occs:
                    extracted = _extract_contexts_for_occurrence(
                        wave, TARGET_SAMPLE_RATE, aln, occ, ctx_info, cfg
                    )
                    if extracted is None:
                        continue
                    sym_bounds, g_prob, contexts = extracted

                    # Apply per-context and per-shard-context budget caps if configured
                    filtered_ctx = {}
                    for k, v in contexts.items():
                        if cfg.max_pairs_per_context is not None and ctx_counts[k] >= cfg.max_pairs_per_context:
                            continue
                        if (
                            cfg.max_pairs_per_shard_context is not None
                            and k != "multi_ayah_original"
                            and shard_ctx_counts[k] >= cfg.max_pairs_per_shard_context
                        ):
                            continue
                        filtered_ctx[k] = v
                    if not filtered_ctx:
                        continue
                    contexts = filtered_ctx

                    for k in contexts:
                        ctx_counts[k] += 1
                        shard_ctx_counts[k] += 1

                    donor_chunk = extract_two_symbol_chunk(
                        wave, sym_bounds, sample_rate=TARGET_SAMPLE_RATE, position="first"
                    )
                    candidates.append(
                        _AlignedCandidate(
                            source_id=source_id,
                            moshaf_id=str(row["moshaf_id"]),
                            reciter_id=int(row["reciter_id"]),
                            segment_index=str(row["segment_index"]),
                            split="train",  # assigned globally below
                            sura_idx=ctx_info.sura_idx,
                            start_aya_idx=ctx_info.start_aya_idx,
                            end_aya_idx=ctx_info.end_aya_idx,
                            num_ayahs_spanned=ctx_info.num_ayahs_spanned,
                            source_ts_start=ts_start,
                            source_ts_end=ts_end,
                            uthmani_text=str(row.get("uthmani") or ""),
                            ctx_info=ctx_info,
                            occurrence=occ,
                            symbol_boundaries_sec=sym_bounds,
                            alignment_prob=g_prob,
                            contexts=contexts,
                            donor_two_symbol_chunk=donor_chunk,
                        )
                    )
            batch_items.clear()

        for row_idx, ctx_info, occs in tqdm(
            selected_indices, desc=f"Aligning {p_path.name}", unit="seg"
        ):
            # Early stop within shard if all contexts this row can provide are at budget
            possible_ctxs = ["isolated_ghunnah"]
            if any(o.has_window_2_words for o in occs):
                possible_ctxs.append("window_2_words")
            if ctx_info.is_full_ayah:
                possible_ctxs.append("full_ayah")
            if ctx_info.is_multi_ayah_original:
                possible_ctxs.append("multi_ayah_original")

            def _is_full(ctx_k: str) -> bool:
                if cfg.max_pairs_per_context is not None and ctx_counts[ctx_k] >= cfg.max_pairs_per_context:
                    return True
                if (
                    cfg.max_pairs_per_shard_context is not None
                    and ctx_k != "multi_ayah_original"
                    and shard_ctx_counts[ctx_k] >= cfg.max_pairs_per_shard_context
                ):
                    return True
                return False

            if all(_is_full(k) for k in possible_ctxs):
                continue

            row = meta_rows[row_idx]
            try:
                wave, _ = decode_parquet_audio(audio_col[row_idx].as_py())
            except Exception as exc:
                logger.warning("Audio decode failed for row %d: %s", row_idx, exc)
                continue

            batch_items.append((row, wave, ctx_info, occs))
            if len(batch_items) >= cfg.batch_size:
                _flush_batch()
        _flush_batch()

    if not candidates:
        raise RuntimeError("No eligible aligned ghunnah occurrences were found.")

    # 1. Assign leak-free train/val/test splits
    effective_split_by = assign_splits(
        candidates,
        split_by=cfg.split_by,
        val_ratio=cfg.val_ratio,
        test_ratio=cfg.test_ratio,
        seed=cfg.seed,
    )
    logger.info(
        "Assigned %d candidates into clean splits (split_by=%s)",
        len(candidates),
        effective_split_by,
    )

    # 2. Build leak-free donor pool strictly partitioned by (split, reciter_id, ghunnah_symbol)
    donor_pool: dict[tuple[str, int, str], list[_AlignedCandidate]] = {}
    for cand in candidates:
        key = (cand.split, cand.reciter_id, cand.occurrence.ghunnah_symbol)
        donor_pool.setdefault(key, []).append(cand)

    # 3. Synthesize paired (normal_spliced, extended_plus2) clips & write WAVs + manifest
    manifest_rows: list[dict] = []
    for cand in tqdm(candidates, desc="Splicing & saving WAVs", unit="occ"):
        donor_chunk: np.ndarray | None = None
        donor_source_id = "self"
        if cfg.splice_mode == "cross_clip":
            donor_chunk, donor_source_id = _select_donor_chunk(
                cand,
                donor_pool=donor_pool,
                max_dur_ratio_diff=cfg.max_donor_dur_ratio_diff,
                rng=rng,
            )

        occ = cand.occurrence
        safe_src = _sanitize_id(f"m{cand.moshaf_id}_{cand.segment_index}")

        for ctx_level, (
            ctx_audio,
            local_sym_bounds,
            base_phonemes,
            local_g_start,
            local_g_end,
        ) in cand.contexts.items():
            try:
                norm_res, ext_res = build_ghunnah_pair_waveforms(
                    context_audio=ctx_audio,
                    local_symbol_boundaries_sec=local_sym_bounds,
                    sample_rate=TARGET_SAMPLE_RATE,
                    crossfade_ms=cfg.crossfade_ms,
                    splice_mode=cfg.splice_mode,
                    donor_two_symbol_chunk=donor_chunk,
                )
            except Exception as exc:
                logger.warning(
                    "Splice skipped for %s occ=%d ctx=%s: %s",
                    cand.source_id,
                    occ.occurrence_index,
                    ctx_level,
                    exc,
                )
                continue

            orig_clip_dur = len(ctx_audio) / float(TARGET_SAMPLE_RATE)
            orig_g_dur = local_sym_bounds[-1] - local_sym_bounds[0]
            pair_id = f"{safe_src}_occ{occ.occurrence_index}_{ctx_level}"

            norm_phonemes = apply_symbol_extension(
                base_phonemes, local_g_start, local_g_end, extra_symbols=0
            )
            ext_phonemes = apply_symbol_extension(
                base_phonemes, local_g_start, local_g_end, extra_symbols=2
            )

            actual_donor = (
                donor_source_id if norm_res.splice_mode_used == "cross_clip" else "self"
            )

            for dur_class, splice_res, target_ph, target_cnt in (
                (
                    "normal_spliced",
                    norm_res,
                    norm_phonemes,
                    occ.original_symbol_count,
                ),
                (
                    "extended_plus2",
                    ext_res,
                    ext_phonemes,
                    occ.original_symbol_count + 2,
                ),
            ):
                clip_id = f"{pair_id}_{dur_class}"
                rel_audio_path = Path("audio") / cand.split / ctx_level / f"{clip_id}.wav"
                abs_audio_path = out_dir / rel_audio_path
                abs_audio_path.parent.mkdir(parents=True, exist_ok=True)
                sf.write(
                    str(abs_audio_path),
                    splice_res.audio,
                    TARGET_SAMPLE_RATE,
                    subtype="PCM_16",
                )

                manifest_rows.append(
                    {
                        "clip_id": clip_id,
                        "pair_id": pair_id,
                        "split": cand.split,
                        "source_id": cand.source_id,
                        "reciter_id": cand.reciter_id,
                        "moshaf_id": cand.moshaf_id,
                        "context_level": ctx_level,
                        "ghunnah_type": occ.ghunnah_type,
                        "ghunnah_consonant": occ.ghunnah_consonant,
                        "ghunnah_symbol": occ.ghunnah_symbol,
                        "duration_class": dur_class,
                        "original_symbol_count": occ.original_symbol_count,
                        "target_symbol_count": target_cnt,
                        "ghunnah_start_sec": round(splice_res.ghunnah_start_sec, 6),
                        "ghunnah_end_sec": round(splice_res.ghunnah_end_sec, 6),
                        "splice_timestamp_sec": round(splice_res.splice_timestamp_sec, 6),
                        "audio_path": rel_audio_path.as_posix(),
                        "target_phonemes": target_ph,
                        # Additional hygiene & audit columns
                        "splice_end_timestamp_sec": round(
                            splice_res.splice_end_timestamp_sec, 6
                        ),
                        "clip_duration_sec": round(splice_res.duration_sec, 6),
                        "original_clip_duration_sec": round(orig_clip_dur, 6),
                        "ghunnah_duration_sec": round(
                            splice_res.ghunnah_end_sec - splice_res.ghunnah_start_sec, 6
                        ),
                        "original_ghunnah_duration_sec": round(orig_g_dur, 6),
                        "splice_mode_used": splice_res.splice_mode_used,
                        "donor_source_id": actual_donor,
                        "alignment_prob": round(cand.alignment_prob, 4),
                        "sura_idx": cand.sura_idx,
                        "start_aya_idx": cand.start_aya_idx,
                        "end_aya_idx": cand.end_aya_idx,
                        "num_ayahs_spanned": cand.num_ayahs_spanned,
                        "is_original_continuous_multi_ayah": bool(
                            ctx_level == "multi_ayah_original"
                            and cand.ctx_info.is_multi_ayah_original
                            and cand.num_ayahs_spanned >= 2
                        ),
                        "source_timestamp_start_sec": cand.source_ts_start,
                        "source_timestamp_end_sec": cand.source_ts_end,
                        "uthmani_text": cand.uthmani_text,
                    }
                )

    # 4. Write metadata.csv and metadata.jsonl
    import pandas as pd

    df = pd.DataFrame(manifest_rows)
    csv_path = out_dir / "metadata.csv"
    jsonl_path = out_dir / "metadata.jsonl"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in manifest_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Save pipeline config snapshot
    config_summary = {
        "dataset_repo": cfg.dataset_repo,
        "shards": cfg.shards,
        "model_name_or_path": cfg.model_name_or_path,
        "splice_mode": cfg.splice_mode,
        "crossfade_ms": cfg.crossfade_ms,
        "effective_split_by": effective_split_by,
        "seed": cfg.seed,
        "total_clips": len(manifest_rows),
        "total_pairs": len(manifest_rows) // 2,
    }
    with open(out_dir / "pipeline_config.json", "w", encoding="utf-8") as f:
        json.dump(config_summary, f, ensure_ascii=False, indent=2)

    from .verify import export_listening_samples, verify_dataset

    report = verify_dataset(out_dir, expected_split_by=effective_split_by)
    sample_info = export_listening_samples(
        out_dir,
        num_pairs=cfg.num_sample_pairs,
        seed=cfg.seed,
    )
    report["listening_samples"] = sample_info
    with open(out_dir / "verification_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return report
