"""Verification, hygiene auditing, and listening-sample export for ghunnah dataset."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import shutil

import numpy as np
import pandas as pd
import soundfile as sf

CONTEXT_LEVELS = (
    "isolated_ghunnah",
    "window_2_words",
    "full_ayah",
    "multi_ayah_original",
)


def verify_dataset(
    dataset_dir: Path,
    expected_split_by: str | None = None,
) -> dict:
    """Audit manifest invariants, audio integrity, duration/symbol deltas, and split hygiene."""
    dataset_dir = Path(dataset_dir)
    jsonl_path = dataset_dir / "metadata.jsonl"
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Missing manifest: {jsonl_path}")

    rows: list[dict] = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    if not rows:
        raise ValueError("Manifest is empty")

    # 1. Counts
    by_context = Counter(r["context_level"] for r in rows)
    by_class = Counter(r["duration_class"] for r in rows)
    by_consonant = Counter(r["ghunnah_consonant"] for r in rows)
    by_type = Counter(r["ghunnah_type"] for r in rows)
    by_split = Counter(r["split"] for r in rows)
    by_splice_mode = Counter(r["splice_mode_used"] for r in rows)

    cross_ctx_class: dict[str, dict[str, int]] = {}
    cross_ctx_cons: dict[str, dict[str, int]] = {}
    for ctx in CONTEXT_LEVELS:
        sub = [r for r in rows if r["context_level"] == ctx]
        cross_ctx_class[ctx] = dict(Counter(r["duration_class"] for r in sub))
        cross_ctx_cons[ctx] = dict(Counter(r["ghunnah_consonant"] for r in sub))

    # 2. Check pairing, symbol counts, splice timestamps, duration deltas, audio existence
    pairs: dict[str, dict[str, dict]] = defaultdict(dict)
    missing_files = 0
    bad_symbol_counts = 0
    bad_phoneme_delta = 0
    bad_splice_pos = 0
    bad_ext_longer = 0
    norm_dur_deltas_ms: list[float] = []
    ext_minus_norm_ms: list[float] = []
    norm_ghunnah_deltas_ms: list[float] = []
    ext_ghunnah_deltas_ms: list[float] = []

    for r in rows:
        pairs[r["pair_id"]][r["duration_class"]] = r
        ap = dataset_dir / r["audio_path"]
        if not ap.exists():
            missing_files += 1

        orig_n = int(r["original_symbol_count"])
        targ_n = int(r["target_symbol_count"])
        if r["duration_class"] == "normal_spliced":
            if targ_n != orig_n:
                bad_symbol_counts += 1
        elif r["duration_class"] == "extended_plus2":
            if targ_n != orig_n + 2:
                bad_symbol_counts += 1
        else:
            bad_symbol_counts += 1

        # Verify splice timestamp falls on/within the ghunnah span (tolerance 15ms for fade center)
        sp_t = float(r["splice_timestamp_sec"])
        g_s = float(r["ghunnah_start_sec"])
        g_e = float(r["ghunnah_end_sec"])
        if not (g_s - 0.015 <= sp_t <= g_e + 0.015):
            bad_splice_pos += 1

    incomplete_pairs = 0
    for pid, pmap in pairs.items():
        if "normal_spliced" not in pmap or "extended_plus2" not in pmap:
            incomplete_pairs += 1
            continue
        nr = pmap["normal_spliced"]
        er = pmap["extended_plus2"]

        if len(er["target_phonemes"]) != len(nr["target_phonemes"]) + 2:
            bad_phoneme_delta += 1

        norm_dur = float(nr["clip_duration_sec"])
        ext_dur = float(er["clip_duration_sec"])
        orig_dur = float(nr["original_clip_duration_sec"])

        if ext_dur <= norm_dur:
            bad_ext_longer += 1

        norm_dur_deltas_ms.append((norm_dur - orig_dur) * 1000.0)
        ext_minus_norm_ms.append((ext_dur - norm_dur) * 1000.0)
        norm_ghunnah_deltas_ms.append(
            (float(nr["ghunnah_duration_sec"]) - float(nr["original_ghunnah_duration_sec"])) * 1000.0
        )
        ext_ghunnah_deltas_ms.append(
            (float(er["ghunnah_duration_sec"]) - float(nr["ghunnah_duration_sec"])) * 1000.0
        )

    # 3. Verify multi_ayah_original continuity (no artificial ayah stitching)
    multi_rows = [r for r in rows if r["context_level"] == "multi_ayah_original"]
    bad_multi_continuity = sum(
        1
        for r in multi_rows
        if not r.get("is_original_continuous_multi_ayah")
        or int(r.get("num_ayahs_spanned") or 0) < 2
    )
    multi_ayah_spans = Counter(
        int(r.get("num_ayahs_spanned") or 0) for r in multi_rows
    )

    # 4. Split leakage audit (source_id, reciter_id, and donor_source_id)
    split_sources: dict[str, set[str]] = defaultdict(set)
    split_reciters: dict[str, set[int]] = defaultdict(set)
    source_to_split: dict[str, str] = {}
    for r in rows:
        split_sources[r["split"]].add(r["source_id"])
        split_reciters[r["split"]].add(int(r["reciter_id"]))
        source_to_split[r["source_id"]] = r["split"]

    source_overlap = (
        len(split_sources["train"] & split_sources["val"])
        + len(split_sources["train"] & split_sources["test"])
        + len(split_sources["val"] & split_sources["test"])
    )
    reciter_overlap = (
        len(split_reciters["train"] & split_reciters["val"])
        + len(split_reciters["train"] & split_reciters["test"])
        + len(split_reciters["val"] & split_reciters["test"])
    )
    cross_split_donor_leaks = 0
    for r in rows:
        dsrc = r.get("donor_source_id")
        if dsrc and dsrc != "self" and dsrc in source_to_split:
            if source_to_split[dsrc] != r["split"]:
                cross_split_donor_leaks += 1

    # Spot-check WAV readability on up to 40 files across contexts
    rng = random.Random(0)
    sample_check_rows = rng.sample(rows, min(40, len(rows)))
    wav_read_errors = 0
    for r in sample_check_rows:
        try:
            info = sf.info(str(dataset_dir / r["audio_path"]))
            if info.samplerate != 16000 or info.frames <= 0:
                wav_read_errors += 1
        except Exception:
            wav_read_errors += 1

    checks_passed = (
        missing_files == 0
        and incomplete_pairs == 0
        and bad_symbol_counts == 0
        and bad_phoneme_delta == 0
        and bad_splice_pos == 0
        and bad_ext_longer == 0
        and bad_multi_continuity == 0
        and source_overlap == 0
        and cross_split_donor_leaks == 0
        and wav_read_errors == 0
        and (expected_split_by != "reciter" or reciter_overlap == 0)
    )

    report = {
        "checks_passed": checks_passed,
        "total_clips": len(rows),
        "total_pairs": len(pairs),
        "unique_source_clips": len(source_to_split),
        "unique_reciters": len(set().union(*split_reciters.values())) if split_reciters else 0,
        "counts_by_context_level": dict(by_context),
        "counts_by_duration_class": dict(by_class),
        "counts_by_ghunnah_consonant": dict(by_consonant),
        "counts_by_ghunnah_type": dict(by_type),
        "counts_by_split": dict(by_split),
        "counts_by_splice_mode": dict(by_splice_mode),
        "context_x_duration_class": cross_ctx_class,
        "context_x_ghunnah_consonant": cross_ctx_cons,
        "duration_stats_ms": {
            "normal_minus_original_clip_mean_ms": round(float(np.mean(norm_dur_deltas_ms)), 2),
            "normal_minus_original_clip_median_ms": round(float(np.median(norm_dur_deltas_ms)), 2),
            "extended_minus_normal_clip_mean_ms": round(float(np.mean(ext_minus_norm_ms)), 2),
            "extended_minus_normal_clip_median_ms": round(float(np.median(ext_minus_norm_ms)), 2),
            "extended_minus_normal_clip_min_ms": round(float(np.min(ext_minus_norm_ms)), 2),
            "extended_minus_normal_ghunnah_mean_ms": round(float(np.mean(ext_ghunnah_deltas_ms)), 2),
        },
        "hygiene_checks": {
            "missing_audio_files": missing_files,
            "incomplete_pairs": incomplete_pairs,
            "bad_symbol_counts": bad_symbol_counts,
            "bad_phoneme_length_delta": bad_phoneme_delta,
            "bad_splice_timestamp_position": bad_splice_pos,
            "extended_not_longer_than_normal": bad_ext_longer,
            "multi_ayah_original_clips": len(multi_rows),
            "multi_ayah_continuity_violations": bad_multi_continuity,
            "multi_ayah_num_ayahs_distribution": dict(multi_ayah_spans),
            "source_id_split_overlap": source_overlap,
            "reciter_id_split_overlap": reciter_overlap,
            "cross_split_donor_leaks": cross_split_donor_leaks,
            "wav_spot_check_errors": wav_read_errors,
        },
    }

    # Write human-readable text summary as well
    txt = format_verification_report(report)
    (dataset_dir / "verification_report.txt").write_text(txt, encoding="utf-8")
    return report


def export_listening_samples(
    dataset_dir: Path,
    num_pairs: int = 12,
    seed: int = 42,
) -> dict:
    """Copy paired normal_spliced vs extended_plus2 WAVs across all 4 contexts for listening."""
    dataset_dir = Path(dataset_dir)
    sample_dir = dataset_dir / "sample_listening_pairs"
    if sample_dir.exists():
        shutil.rmtree(sample_dir)
    sample_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    with open(dataset_dir / "metadata.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    pairs: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        pairs[r["pair_id"]][r["duration_class"]] = r

    rng = random.Random(seed)
    per_ctx = max(1, num_pairs // len(CONTEXT_LEVELS))
    chosen_pairs: list[tuple[dict, dict]] = []

    for ctx in CONTEXT_LEVELS:
        ctx_pairs = [
            (pm["normal_spliced"], pm["extended_plus2"])
            for pm in pairs.values()
            if "normal_spliced" in pm
            and "extended_plus2" in pm
            and pm["normal_spliced"]["context_level"] == ctx
        ]
        # Balance ن and م ghunnahs in the listening sample folder
        noon_p = [p for p in ctx_pairs if p[0]["ghunnah_consonant"] == "ن"]
        meem_p = [p for p in ctx_pairs if p[0]["ghunnah_consonant"] == "م"]
        rng.shuffle(noon_p)
        rng.shuffle(meem_p)

        picked: list[tuple[dict, dict]] = []
        idx_n, idx_m = 0, 0
        while len(picked) < per_ctx and (idx_n < len(noon_p) or idx_m < len(meem_p)):
            if idx_n < len(noon_p) and len(picked) < per_ctx:
                picked.append(noon_p[idx_n])
                idx_n += 1
            if idx_m < len(meem_p) and len(picked) < per_ctx:
                picked.append(meem_p[idx_m])
                idx_m += 1
        chosen_pairs.extend(picked)

    sample_manifest: list[dict] = []
    for pair_num, (nr, er) in enumerate(chosen_pairs, start=1):
        ctx = nr["context_level"]
        cons = "noon" if nr["ghunnah_consonant"] == "ن" else "meem"
        prefix = f"{pair_num:02d}_{ctx}_{cons}_{nr['ghunnah_type']}"
        pair_folder = sample_dir / prefix
        pair_folder.mkdir(parents=True, exist_ok=True)

        norm_dst = pair_folder / "A_normal_spliced.wav"
        ext_dst = pair_folder / "B_extended_plus2.wav"
        shutil.copy2(dataset_dir / nr["audio_path"], norm_dst)
        shutil.copy2(dataset_dir / er["audio_path"], ext_dst)

        info_txt = (
            f"Pair #{pair_num:02d}: {nr['pair_id']}\n"
            f"Context level       : {ctx}\n"
            f"Reciter / Moshaf    : reciter={nr['reciter_id']} moshaf={nr['moshaf_id']}\n"
            f"Source segment      : {nr['source_id']} (sura={nr['sura_idx']} aya={nr['start_aya_idx']}-{nr['end_aya_idx']})\n"
            f"Ghunnah type        : {nr['ghunnah_type']} (consonant={nr['ghunnah_consonant']}, symbol={nr['ghunnah_symbol']})\n"
            f"Splice mode / donor : {nr['splice_mode_used']} (donor={nr['donor_source_id']})\n"
            f"Uthmani             : {nr['uthmani_text']}\n\n"
            f"A_normal_spliced.wav:\n"
            f"  symbol_count      : {nr['original_symbol_count']} -> {nr['target_symbol_count']}\n"
            f"  clip_duration     : {nr['clip_duration_sec']:.3f}s (orig={nr['original_clip_duration_sec']:.3f}s)\n"
            f"  ghunnah span      : [{nr['ghunnah_start_sec']:.3f}s, {nr['ghunnah_end_sec']:.3f}s] (splice @ {nr['splice_timestamp_sec']:.3f}s)\n"
            f"  target_phonemes   : {nr['target_phonemes']}\n\n"
            f"B_extended_plus2.wav:\n"
            f"  symbol_count      : {er['original_symbol_count']} -> {er['target_symbol_count']}\n"
            f"  clip_duration     : {er['clip_duration_sec']:.3f}s (delta=+{1000*(er['clip_duration_sec']-nr['clip_duration_sec']):.1f}ms)\n"
            f"  ghunnah span      : [{er['ghunnah_start_sec']:.3f}s, {er['ghunnah_end_sec']:.3f}s] (splice @ {er['splice_timestamp_sec']:.3f}s)\n"
            f"  target_phonemes   : {er['target_phonemes']}\n"
        )
        (pair_folder / "pair_info.txt").write_text(info_txt, encoding="utf-8")

        sample_manifest.append(
            {
                "pair_num": pair_num,
                "folder": prefix,
                "pair_id": nr["pair_id"],
                "context_level": ctx,
                "ghunnah_consonant": nr["ghunnah_consonant"],
                "ghunnah_type": nr["ghunnah_type"],
                "original_symbol_count": nr["original_symbol_count"],
                "normal_target_count": nr["target_symbol_count"],
                "extended_target_count": er["target_symbol_count"],
                "normal_dur_sec": nr["clip_duration_sec"],
                "extended_dur_sec": er["clip_duration_sec"],
                "delta_ms": round((er["clip_duration_sec"] - nr["clip_duration_sec"]) * 1000.0, 1),
                "splice_mode": nr["splice_mode_used"],
            }
        )

    pd.DataFrame(sample_manifest).to_csv(
        sample_dir / "samples_manifest.csv", index=False, encoding="utf-8-sig"
    )
    return {
        "sample_dir": str(sample_dir),
        "num_pairs_exported": len(chosen_pairs),
        "pairs_by_context": dict(Counter(p[0]["context_level"] for p in chosen_pairs)),
    }


def format_verification_report(report: dict) -> str:
    """Format verification metrics as a clear terminal summary."""
    lines = [
        "=" * 72,
        "QURANIC GHUNNAH DURATION DATASET - VERIFICATION REPORT",
        "=" * 72,
        f"Overall Hygiene Checks Passed : {report['checks_passed']}",
        f"Total Clips / Paired Examples : {report['total_clips']} clips ({report['total_pairs']} pairs)",
        f"Unique Source Clips / Reciters: {report['unique_source_clips']} sources / {report['unique_reciters']} reciters",
        "",
        "--- Counts by Context Level x Duration Class ---",
    ]
    for ctx in CONTEXT_LEVELS:
        d = report["context_x_duration_class"].get(ctx, {})
        c = report["context_x_ghunnah_consonant"].get(ctx, {})
        lines.append(
            f"  {ctx:22s} | total={report['counts_by_context_level'].get(ctx, 0):5d} "
            f"| normal_spliced={d.get('normal_spliced', 0):5d} "
            f"| extended_plus2={d.get('extended_plus2', 0):5d} "
            f"| ن={c.get('ن', 0):5d} | م={c.get('م', 0):5d}"
        )

    lines.extend(
        [
            "",
            "--- Counts by Ghunnah Consonant (ن vs م) ---",
            f"  ن : {report['counts_by_ghunnah_consonant'].get('ن', 0)}",
            f"  م : {report['counts_by_ghunnah_consonant'].get('م', 0)}",
            "",
            "--- Counts by Ghunnah Type ---",
        ]
    )
    for k, v in sorted(report["counts_by_ghunnah_type"].items(), key=lambda kv: -kv[1]):
        lines.append(f"  {k:28s}: {v}")

    lines.extend(
        [
            "",
            "--- Counts by Split ---",
            f"  {report['counts_by_split']}",
            "",
            "--- Duration & Splicing Verification ---",
        ]
    )
    ds = report["duration_stats_ms"]
    lines.append(
        f"  normal_spliced - original clip duration   : mean={ds['normal_minus_original_clip_mean_ms']:+.1f} ms, "
        f"median={ds['normal_minus_original_clip_median_ms']:+.1f} ms"
    )
    lines.append(
        f"  extended_plus2 - normal_spliced clip dur  : mean={ds['extended_minus_normal_clip_mean_ms']:+.1f} ms, "
        f"median={ds['extended_minus_normal_clip_median_ms']:+.1f} ms, "
        f"min={ds['extended_minus_normal_clip_min_ms']:+.1f} ms"
    )
    lines.append(
        f"  extended_plus2 - normal_spliced ghunnah   : mean={ds['extended_minus_normal_ghunnah_mean_ms']:+.1f} ms"
    )
    lines.append(f"  splice modes used                         : {report['counts_by_splice_mode']}")

    hc = report["hygiene_checks"]
    lines.extend(
        [
            "",
            "--- Data Hygiene & Continuity Audit ---",
            f"  Missing WAV files                         : {hc['missing_audio_files']}",
            f"  Incomplete pairs                          : {hc['incomplete_pairs']}",
            f"  Symbol count mismatches                   : {hc['bad_symbol_counts']}",
            f"  Target phoneme +2 length mismatches       : {hc['bad_phoneme_length_delta']}",
            f"  Splice timestamp out-of-bounds            : {hc['bad_splice_timestamp_position']}",
            f"  extended_plus2 <= normal_spliced duration : {hc['extended_not_longer_than_normal']}",
            f"  multi_ayah_original clips (continuous)    : {hc['multi_ayah_original_clips']} "
            f"(violations={hc['multi_ayah_continuity_violations']}, ayahs_spanned={hc['multi_ayah_num_ayahs_distribution']})",
            f"  source_id overlap across train/val/test   : {hc['source_id_split_overlap']}",
            f"  reciter_id overlap across train/val/test  : {hc['reciter_id_split_overlap']}",
            f"  cross-split donor leaks                   : {hc['cross_split_donor_leaks']}",
            f"  WAV spot-check errors                     : {hc['wav_spot_check_errors']}",
            "=" * 72,
        ]
    )
    return "\n".join(lines)
