"""Phase 1: Resolve all 4,000 Stage 4 11-head targets, verify acoustic realization, and apply strict quality gates."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, r"D:\quran-muaalem\src")
sys.path.insert(0, r"E:\Muaalem_Tajweed_Dataset\scripts")

from quran_transcript import MoshafAttributes, quran_phonetizer
from quran_muaalem.inference import chunck_phonemes
from quran_muaalem.modeling.multi_level_tokenizer import MultiLevelTokenizer

import hf_parquet_io as hpio
import pyarrow.parquet as pq

ROOT = Path(r"E:\Muaalem_Tajweed_Dataset")
OUT_DIR = ROOT / "stage3_training"
META_DIR = OUT_DIR / "metadata"
LOG_DIR = OUT_DIR / "logs"
MODEL_SNAPSHOT = Path(
    r"D:\.cache\huggingface\hub\models--obadx--muaalem-model-v3_2\snapshots\01a1ef9fbe40d144ef845101e89ff924aed3fef5"
)

SIFA_LEVELS = [
    "hams_or_jahr",
    "shidda_or_rakhawa",
    "tafkheem_or_taqeeq",
    "itbaq",
    "safeer",
    "qalqla",
    "tikraar",
    "tafashie",
    "istitala",
    "ghonna",
]


def min_ctc_frames(ids: list[int]) -> int:
    """Minimum encoder output frames needed for non-infinite CTC loss (incl. repeat blanks)."""
    if not ids:
        return 0
    return len(ids) + sum(1 for a, b in zip(ids, ids[1:]) if a == b)


def estimate_logit_frames(duration_sec: float) -> int:
    """Exact SeamlessM4T mel + stride-2 stacking + stride-2 adapter output frame formula."""
    n_samples = int(round(duration_sec * 16000))
    t_mel = max(1, (n_samples - 400) // 160 + 1)
    t_feat = t_mel // 2
    return (t_feat - 3) // 2 + 1


def fetch_metadata_rows_from_rg(
    rfilename: str,
    row_group_idx: int,
    row_indices: list[int],
    columns: list[str] | None = None,
) -> tuple[dict[int, dict], int]:
    """Fetch only lightweight text/sifat columns (zero audio bytes) for specific rows in one RG."""
    cols = columns or ["phonemes", "sifat", "uthmani"]
    pf, direct_url, file_size, footer_start, tail, bytes_fetched = hpio.fetch_parquet_footer(rfilename)
    md = pf.metadata
    rg = md.row_group(row_group_idx)
    want_set = set(cols)
    spans = []
    for c_i in range(rg.num_columns):
        col = rg.column(c_i)
        if col.path_in_schema.split(".")[0] in want_set:
            spans.append(hpio._column_chunk_span(col, file_size))
    fetch_plan = hpio.coalesce_ranges(hpio._clip_ranges_before_tail(spans, footer_start), max_gap=32768)
    segments = [(0, b"PAR1"), (footer_start, tail)]
    for s, e in fetch_plan:
        data = hpio._fetch_range(direct_url, s, e)
        bytes_fetched += len(data)
        segments.append((s, data))
    sparse = hpio.SparseHTTPFile(file_size, segments)
    pf_loaded = pq.ParquetFile(sparse)
    tbl = pf_loaded.read_row_group(row_group_idx, columns=cols)
    py_cols = {c: tbl.column(c).to_pylist() for c in cols}
    out = {}
    for idx in row_indices:
        out[idx] = {c: py_cols[c][idx] for c in cols}
    return out, bytes_fetched


def slice_chunks_exact(
    full_phonemes: str,
    full_sifat: list[dict],
    crop_phonemes: str,
    meem_char_offset_in_crop: int,
) -> tuple[list[dict], int] | None:
    """Slice exact chunk-aligned Sifat dicts matching crop_phonemes and locate target Meem chunk."""
    chunks = chunck_phonemes(full_phonemes)
    if len(chunks) != len(full_sifat):
        return None
    # Verify chunk strings match
    pos = full_phonemes.find(crop_phonemes)
    if pos == -1:
        return None
    end_pos = pos + len(crop_phonemes)
    cum_start = 0
    sub_sifat: list[dict] = []
    target_chunk_idx: int | None = None
    meem_abs = pos + int(meem_char_offset_in_crop)
    matched_start = False
    matched_end = False
    for ch, s_dict in zip(chunks, full_sifat):
        s0 = cum_start
        s1 = cum_start + len(ch)
        cum_start = s1
        if s0 == pos:
            matched_start = True
        if s1 == end_pos:
            matched_end = True
        if s0 >= pos and s1 <= end_pos:
            if s0 <= meem_abs < s1:
                target_chunk_idx = len(sub_sifat)
            sub_sifat.append(dict(s_dict))
    if not (matched_start and matched_end) or target_chunk_idx is None:
        return None
    if "".join(s["phonemes"] for s in sub_sifat) != crop_phonemes:
        return None
    if sub_sifat[target_chunk_idx]["phonemes"] != "م":
        return None
    return sub_sifat, target_chunk_idx


def is_shifted_from_izhar(r: dict) -> bool:
    """Match stage4_validation.py criterion for departure from baseline Izhar."""
    pj = str(r["muaalem_proc_junction"])
    return (
        ("۾" in pj)
        or ("م" not in pj)
        or (pj.count("م") >= 2)
        or (float(r["proc_p_ikhfa_max"]) >= 0.25)
        or (float(r["proc_shidda_rikhw_mean"]) > float(r["proc_shidda_between_mean"]))
    )


def main() -> None:
    META_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    with open(ROOT / "metadata" / "stage4_samples.csv", encoding="utf-8-sig") as f:
        samples = list(csv.DictReader(f))
    with open(ROOT / "metadata" / "stage4_pairs.csv", encoding="utf-8-sig") as f:
        pairs = list(csv.DictReader(f))
    moshafs = json.loads((ROOT / "dataset_metadata" / "moshaf_metadata.json").read_text(encoding="utf-8"))
    moshaf_by_id = {str(m["id"]): m for m in moshafs} if isinstance(moshafs, list) else moshafs

    tokenizer = MultiLevelTokenizer(str(MODEL_SNAPSHOT))
    ma_fields = set(MoshafAttributes.model_fields.keys())

    # 1. Local quran_phonetizer resolution pass
    print("[Phase 1] Phonetizing unique (moshaf_id, uthmani_text) pairs locally...", flush=True)
    local_cache: dict[tuple[str, str], tuple[str, list[dict]]] = {}
    unresolved_indices: list[int] = []

    for r in samples:
        key = (str(r["moshaf_id"]), str(r["uthmani_text"]))
        if key not in local_cache:
            m = moshaf_by_id[str(r["moshaf_id"])]
            kwargs = {k: v for k, v in m.items() if k in ma_fields and v is not None}
            out = quran_phonetizer(str(r["uthmani_text"]), MoshafAttributes(**kwargs), remove_spaces=True)
            local_cache[key] = (out.phonemes, [s.model_dump() for s in out.sifat])

    parquet_cache_path = META_DIR / "_parquet_sifat_cache.json"
    if parquet_cache_path.exists():
        parquet_cache = json.loads(parquet_cache_path.read_text(encoding="utf-8"))
    else:
        parquet_cache = {}

    need_remote: dict[tuple[str, int], list[int]] = defaultdict(list)
    row_resolution: dict[str, tuple[list[dict], int, str]] = {}

    for idx, r in enumerate(samples):
        key = (str(r["moshaf_id"]), str(r["uthmani_text"]))
        full_ph, full_sifat = local_cache[key]
        res = slice_chunks_exact(
            full_ph, full_sifat, str(r["crop_phonemes"]), int(r["meem_char_offset_in_crop"])
        )
        if res is not None:
            row_resolution[r["sample_id"]] = (res[0], res[1], "quran_phonetizer")
        else:
            unresolved_indices.append(idx)
            rfile = r["source_parquet_file"]
            rg = int(r["source_row_group_idx"])
            row_i = int(r["source_row_in_rg"])
            ckey = f"{rfile}|{rg}|{row_i}"
            if ckey not in parquet_cache:
                need_remote[(rfile, rg)].append(row_i)

    print(
        f"[Phase 1] Local phonetizer matched {len(row_resolution)}/{len(samples)}; "
        f"need authoritative HF Parquet metadata for {len(unresolved_indices)} samples "
        f"({len(need_remote)} uncached row groups).",
        flush=True,
    )

    total_bytes = 0
    for (rfile, rg), ridxs in sorted(need_remote.items()):
        uniq_rows = sorted(set(ridxs))
        fetched, b = fetch_metadata_rows_from_rg(rfile, rg, uniq_rows, columns=["phonemes", "sifat", "uthmani"])
        total_bytes += b
        for row_i, val in fetched.items():
            ckey = f"{rfile}|{rg}|{row_i}"
            parquet_cache[ckey] = val
    if need_remote:
        parquet_cache_path.write_text(json.dumps(parquet_cache, ensure_ascii=False), encoding="utf-8")
        print(f"[Phase 1] Fetched {len(need_remote)} row groups ({total_bytes/1024:.1f} KB total, zero audio).", flush=True)

    # Resolve the remaining 38 rows from authoritative parquet metadata
    for idx in unresolved_indices:
        r = samples[idx]
        ckey = f"{r['source_parquet_file']}|{int(r['source_row_group_idx'])}|{int(r['source_row_in_rg'])}"
        pq_row = parquet_cache[ckey]
        pq_ph = str(pq_row["phonemes"]).replace(" ", "")
        pq_sifat = [dict(s) for s in pq_row["sifat"]]
        res = slice_chunks_exact(
            pq_ph, pq_sifat, str(r["crop_phonemes"]), int(r["meem_char_offset_in_crop"])
        )
        if res is None:
            raise RuntimeError(
                f"Authoritative parquet row still did not match crop_phonemes for {r['sample_id']}: "
                f"crop={r['crop_phonemes']!r}, pq_ph={pq_ph!r}"
            )
        row_resolution[r["sample_id"]] = (res[0], res[1], "authoritative_parquet_sifat")

    assert len(row_resolution) == len(samples), f"Expected {len(samples)}, got {len(row_resolution)}"

    # 2. Construct & verify all 11-level target sequences across all 4,000 samples
    print("[Phase 1] Constructing & verifying all 11 CTC level sequences for 4,000 samples...", flush=True)
    resolved_path = META_DIR / "stage3_all4000_resolved_targets.jsonl"
    ctc_failures = 0
    chunk_len_failures = 0
    resolved_by_sid: dict[str, dict] = {}

    with open(resolved_path, "w", encoding="utf-8") as fout:
        for r in samples:
            sid = r["sample_id"]
            sub_sifat_base, target_chunk_idx, res_src = row_resolution[sid]
            cp = str(r["crop_phonemes"])
            off = int(r["meem_char_offset_in_crop"])
            assert cp[off] == "م"

            label = r["label"]
            target_sifat = [dict(s) for s in sub_sifat_base]
            if label == "Correct":
                target_ph = cp
            elif label == "Incorrect":
                target_ph = cp[:off] + "۾۾۾" + cp[off + 1 :]
                target_sifat[target_chunk_idx]["phonemes"] = "۾۾۾"
                target_sifat[target_chunk_idx]["shidda_or_rakhawa"] = "rikhw"
            else:
                raise ValueError(f"Unknown label: {label}")

            target_chunks = chunck_phonemes(target_ph)
            if len(target_chunks) != len(target_sifat):
                chunk_len_failures += 1
                raise RuntimeError(f"Chunk length mismatch on {sid}: {len(target_chunks)} vs {len(target_sifat)}")

            tok_out = tokenizer.tokenize(target_ph, target_sifat, to_dict=True)
            level_ids = {lvl: [int(x) for x in tok_out["input_ids"][lvl][0]] for lvl in tokenizer.levels}

            # Check CTC feasibility across ALL 11 levels
            t_logit = estimate_logit_frames(float(r["duration"]))
            min_needed_max = 0
            for lvl, ids in level_ids.items():
                mn = min_ctc_frames(ids)
                min_needed_max = max(min_needed_max, mn)
                vocab_sz = len(tokenizer.vocab[lvl])
                assert all(1 <= tid < vocab_sz for tid in ids), f"Invalid token ID in {sid}/{lvl}: {ids}"
                if mn > t_logit:
                    ctc_failures += 1
                    raise RuntimeError(f"CTC frame deficit on {sid}/{lvl}: need {mn} > {t_logit}")

            rec_out = {
                "sample_id": sid,
                "pair_id": r["pair_id"],
                "label": label,
                "sample_type": r["sample_type"],
                "audio_path": r["audio_path"],
                "duration": float(r["duration"]),
                "resolution_source": res_src,
                "target_phonemes": target_ph,
                "target_chunks": target_chunks,
                "target_chunk_idx": target_chunk_idx,
                "meem_char_offset_in_crop": off,
                "target_sifat": target_sifat,
                "level_token_ids": level_ids,
                "estimated_logit_frames": t_logit,
                "min_ctc_frames_max_across_11_heads": min_needed_max,
                "ctc_headroom_frames": t_logit - min_needed_max,
            }
            resolved_by_sid[sid] = rec_out
            fout.write(json.dumps(rec_out, ensure_ascii=False) + "\n")

    assert chunk_len_failures == 0 and ctc_failures == 0
    print(f"[Phase 1] Verified 4,000/4,000 samples across all 11 CTC levels (0 chunk failures, 0 CTC deficits).", flush=True)

    # 3. Investigate Incorrect cohorts (shifted vs borderline vs 220 unshifted) + enforce strict pair gates
    by_pair: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in samples:
        by_pair[r["pair_id"]][r["label"]] = r

    inc_rows = [r for r in samples if r["label"] == "Incorrect"]
    cohort_stats = {}
    for cohort_name, predicate in [
        ("shifted_pass", lambda r: is_shifted_from_izhar(r) and r["validation_status"] == "screen_pass_pending_human_listen"),
        ("shifted_borderline", lambda r: is_shifted_from_izhar(r) and r["validation_status"] == "manual_review_borderline_acoustics"),
        ("unshifted_explicit_172", lambda r: (not is_shifted_from_izhar(r)) and r["validation_status"] == "manual_review_muaalem_still_heard_izhar"),
        ("unshifted_masked_in_borderline_48", lambda r: (not is_shifted_from_izhar(r)) and r["validation_status"] == "manual_review_borderline_acoustics"),
        ("unshifted_all_220", lambda r: not is_shifted_from_izhar(r)),
    ]:
        sub = [r for r in inc_rows if predicate(r)]
        cohort_stats[cohort_name] = {
            "count": len(sub),
            "donor_meem_dur_ms_median": round(float(np.median([float(r["donor_meem_dur_ms"]) for r in sub])), 2) if sub else 0.0,
            "nasal_ratio_median": round(float(np.median([float(r["nasal_ratio_inserted"]) for r in sub])), 4) if sub else 0.0,
            "donor_orig_p_ikhfa_max_median": round(float(np.median([float(r["donor_orig_p_ikhfa_max"]) for r in sub])), 4) if sub else 0.0,
            "proc_p_meem_max_median": round(float(np.median([float(r["proc_p_meem_max"]) for r in sub])), 4) if sub else 0.0,
            "proc_p_ikhfa_max_median": round(float(np.median([float(r["proc_p_ikhfa_max"]) for r in sub])), 4) if sub else 0.0,
            "proc_shidda_rikhw_median": round(float(np.median([float(r["proc_shidda_rikhw_mean"]) for r in sub])), 4) if sub else 0.0,
            "proc_shidda_between_median": round(float(np.median([float(r["proc_shidda_between_mean"]) for r in sub])), 4) if sub else 0.0,
            "top_next_letters": Counter(r["next_letter"] for r in sub).most_common(6),
            "sample_types": dict(Counter(r["sample_type"] for r in sub)),
        }

    # Evaluate strict sample & matched-pair eligibility gates
    eligible_pairs = []
    excluded_rows = []
    excl_reason_counts = Counter()

    for p in pairs:
        pid = p["pair_id"]
        c = by_pair[pid]["Correct"]
        ic = by_pair[pid]["Incorrect"]
        reasons: list[str] = []

        # Shared invariants
        if c["meem_mokhfah"] != "ikhfaa" or ic["meem_mokhfah"] != "ikhfaa":
            reasons.append("not_ikhfaa_mode_moshaf")

        # Correct checks
        if c["validation_status"] != "screen_pass_pending_human_listen":
            reasons.append(f"correct_status:{c['validation_status']}")
        if float(c["proc_p_meem_max"]) < 0.85:
            reasons.append(f"correct_low_p_meem_max:{float(c['proc_p_meem_max']):.3f}<0.85")
        if "م" not in str(c["muaalem_proc_junction"]):
            reasons.append(f"correct_missing_meem_in_junction:{c['muaalem_proc_junction']}")

        # Incorrect checks (do NOT blindly assign '۾۾۾'+rikhw if realization fails!)
        ic_shifted = is_shifted_from_izhar(ic)
        if ic["validation_status"] != "screen_pass_pending_human_listen":
            reasons.append(f"incorrect_status:{ic['validation_status']}")
        if not ic_shifted:
            reasons.append("incorrect_unshifted_baseline_still_heard_izhar")
        if float(ic["donor_orig_p_ikhfa_max"]) < 0.90:
            reasons.append(f"incorrect_weak_donor_ikhfa:{float(ic['donor_orig_p_ikhfa_max']):.3f}")
        if float(ic["donor_baa_margin_ms"]) < 120.0:
            reasons.append(f"incorrect_low_baa_margin:{float(ic['donor_baa_margin_ms']):.1f}")
        if float(ic["proc_p_baa_max"]) > 0.30:
            reasons.append(f"incorrect_baa_leak:{float(ic['proc_p_baa_max']):.3f}")
        if float(ic["nasal_ratio_inserted"]) < 0.72:
            reasons.append(f"incorrect_low_nasal:{float(ic['nasal_ratio_inserted']):.3f}")
        if float(ic["donor_meem_dur_ms"]) < 320.0:
            reasons.append(f"incorrect_short_donor:{float(ic['donor_meem_dur_ms']):.1f}")

        if reasons:
            reason_str = ";".join(reasons)
            excl_reason_counts[reason_str] += 1
            for srec in (c, ic):
                excluded_rows.append(
                    {
                        "pair_id": pid,
                        "sample_id": srec["sample_id"],
                        "label": srec["label"],
                        "reader_id": srec["reader_id"],
                        "moshaf_id": srec["moshaf_id"],
                        "sample_type": srec["sample_type"],
                        "original_stage4_split": srec["split"],
                        "validation_status": srec["validation_status"],
                        "muaalem_proc_junction": srec["muaalem_proc_junction"],
                        "proc_p_meem_max": srec["proc_p_meem_max"],
                        "exclusion_stage": "phase1_quality_gate",
                        "exclusion_reason": reason_str,
                    }
                )
        else:
            eligible_pairs.append(pid)

    excl_path = META_DIR / "stage3_excluded_samples.csv"
    fieldnames = [
        "pair_id", "sample_id", "label", "reader_id", "moshaf_id", "sample_type",
        "original_stage4_split", "validation_status", "muaalem_proc_junction",
        "proc_p_meem_max", "exclusion_stage", "exclusion_reason",
    ]
    with open(excl_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(excluded_rows)

    eligible_path = META_DIR / "stage3_phase1_eligible_pairs.json"
    eligible_path.write_text(json.dumps(eligible_pairs, indent=2), encoding="utf-8")

    summary = {
        "total_stage4_samples": len(samples),
        "total_stage4_pairs": len(pairs),
        "resolved_locally_quran_phonetizer": len(samples) - len(unresolved_indices),
        "resolved_authoritative_parquet_sifat": len(unresolved_indices),
        "parquet_metadata_bytes_transferred": total_bytes,
        "chunk_parity_ok_count": len(samples) - chunk_len_failures,
        "ctc_length_ok_count": len(samples) - ctc_failures,
        "ctc_min_headroom_frames": min(v["ctc_headroom_frames"] for v in resolved_by_sid.values()),
        "eligible_pairs_count": len(eligible_pairs),
        "eligible_samples_count": 2 * len(eligible_pairs),
        "excluded_pairs_phase1_count": len(pairs) - len(eligible_pairs),
        "excluded_samples_phase1_count": len(excluded_rows),
        "incorrect_cohort_investigation": cohort_stats,
        "top_phase1_exclusion_reasons": dict(excl_reason_counts.most_common(15)),
    }
    (LOG_DIR / "phase1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[Phase 1 COMPLETE] Eligible: {len(eligible_pairs)} pairs ({2*len(eligible_pairs)} samples); "
        f"Excluded (Phase 1): {len(pairs) - len(eligible_pairs)} pairs ({len(excluded_rows)} samples).",
        flush=True,
    )
    print("Top exclusion reasons:", excl_reason_counts.most_common(8), flush=True)


if __name__ == "__main__":
    main()
