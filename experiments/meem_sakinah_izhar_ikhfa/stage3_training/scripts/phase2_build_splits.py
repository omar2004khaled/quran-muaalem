"""Phase 2: Construct strictly 5-way leakage-free splits with automated hard assertions."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r"E:\Muaalem_Tajweed_Dataset")
OUT_DIR = ROOT / "stage3_training"
META_DIR = OUT_DIR / "metadata"
LOG_DIR = OUT_DIR / "logs"

VAL_RECITERS = {"24", "4"}
TEST_RECITERS = {"8", "7"}
TARGET_VAL_PAIRS = 60
TARGET_TEST_PAIRS = 60


def select_greedy_strict_splits(
    pairs_pool: list[dict],
    val_recs: set[str],
    test_recs: set[str],
    target_val: int,
    target_test: int,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Select val and test from held-out reciters minimizing eliminated train pairs across all 3 Ayahs."""
    eval_r = val_recs | test_recs
    train_pool = sorted([x for x in pairs_pool if x["reader_id"] not in eval_r], key=lambda x: x["pair_id"])
    val_pool = sorted([x for x in pairs_pool if x["reader_id"] in val_recs], key=lambda x: x["pair_id"])
    test_pool = sorted([x for x in pairs_pool if x["reader_id"] in test_recs], key=lambda x: x["pair_id"])

    ay_to_tr: dict[str, set[int]] = defaultdict(set)
    for i, x in enumerate(train_pool):
        for a in x["ayahs"]:
            ay_to_tr[a].add(i)

    rem_tr = set(range(len(train_pool)))
    v_ay: set[str] = set()
    t_ay: set[str] = set()
    sel_v: list[dict] = []
    sel_t: list[dict] = []
    avail_v = list(val_pool)
    avail_t = list(test_pool)

    def score_candidate(cand: dict, own_ay: set[str]) -> tuple[int, int, str]:
        new_a = cand["ayahs"] - own_ay
        if not new_a:
            return (0, 0, cand["pair_id"])
        hit: set[int] = set()
        for a in new_a:
            hit |= (ay_to_tr[a] & rem_tr)
        return (len(hit), len(new_a), cand["pair_id"])

    while (len(sel_v) < target_val and avail_v) or (len(sel_t) < target_test and avail_t):
        avail_v = [x for x in avail_v if not (x["ayahs"] & t_ay)]
        avail_t = [x for x in avail_t if not (x["ayahs"] & v_ay)]
        can_v = len(sel_v) < target_val and len(avail_v) > 0
        can_t = len(sel_t) < target_test and len(avail_t) > 0
        if not can_v and not can_t:
            break
        pick_v = (len(sel_v) / target_val <= len(sel_t) / target_test) if (can_v and can_t) else can_v
        if pick_v:
            best_x = min(avail_v, key=lambda x: score_candidate(x, v_ay))
            avail_v.remove(best_x)
            sel_v.append(best_x)
            for a in best_x["ayahs"] - v_ay:
                rem_tr -= ay_to_tr[a]
            v_ay |= best_x["ayahs"]
        else:
            best_x = min(avail_t, key=lambda x: score_candidate(x, t_ay))
            avail_t.remove(best_x)
            sel_t.append(best_x)
            for a in best_x["ayahs"] - t_ay:
                rem_tr -= ay_to_tr[a]
            t_ay |= best_x["ayahs"]

    sel_tr = [train_pool[i] for i in sorted(rem_tr)]
    return sel_tr, sel_v, sel_t


def main() -> None:
    with open(ROOT / "metadata" / "stage4_samples.csv", encoding="utf-8-sig") as f:
        samples = list(csv.DictReader(f))
    with open(ROOT / "metadata" / "stage4_pairs.csv", encoding="utf-8-sig") as f:
        pairs = list(csv.DictReader(f))
    with open(ROOT / "metadata" / "prototype_samples.csv", encoding="utf-8-sig") as f:
        proto = list(csv.DictReader(f))

    eligible_pids = set(json.loads((META_DIR / "stage3_phase1_eligible_pairs.json").read_text(encoding="utf-8")))
    resolved_by_sid = {}
    with open(META_DIR / "stage3_all4000_resolved_targets.jsonl", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            resolved_by_sid[obj["sample_id"]] = obj

    with open(META_DIR / "stage3_excluded_samples.csv", encoding="utf-8-sig") as f:
        excluded_rows = [r for r in csv.DictReader(f) if r["exclusion_stage"] == "phase1_quality_gate"]

    by_pair: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in samples:
        by_pair[r["pair_id"]][r["label"]] = r

    proto_ayahs = {r["source_ayah"] for r in proto} | {r["donor_ayah"] for r in proto}
    proto_occ_ids = {r["source_occurrence_id"] for r in proto} | {r["donor_occurrence_id"] for r in proto}

    phase2_pool = []
    for p in pairs:
        pid = p["pair_id"]
        if pid not in eligible_pids:
            continue
        c = by_pair[pid]["Correct"]
        ic = by_pair[pid]["Incorrect"]
        ay = frozenset([c["source_ayah"], c["donor_ayah"], ic["donor_ayah"]])
        occ_ids = frozenset([c["source_occurrence_id"], c["donor_occurrence_id"], ic["donor_occurrence_id"]])
        if (ay & proto_ayahs) or (occ_ids & proto_occ_ids):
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
                        "exclusion_stage": "phase2_proto_overlap",
                        "exclusion_reason": f"overlaps_stage3_prototype_ayahs:{sorted(ay & proto_ayahs)}",
                    }
                )
            continue
        phase2_pool.append(
            {
                "pair": p,
                "pair_id": pid,
                "reader_id": p["reader_id"],
                "moshaf_id": p["moshaf_id"],
                "sample_type": p["sample_type"],
                "recitation_speed": p["recitation_speed"],
                "ayahs": ay,
                "occ_ids": occ_ids,
                "correct": c,
                "incorrect": ic,
            }
        )

    sel_tr, sel_v, sel_t = select_greedy_strict_splits(
        phase2_pool, VAL_RECITERS, TEST_RECITERS, TARGET_VAL_PAIRS, TARGET_TEST_PAIRS
    )

    split_map: dict[str, str] = {}
    for x in sel_tr:
        split_map[x["pair_id"]] = "train"
    for x in sel_v:
        split_map[x["pair_id"]] = "val"
    for x in sel_t:
        split_map[x["pair_id"]] = "test"

    eval_ayahs = set().union(*(x["ayahs"] for x in sel_v + sel_t))
    train_ayahs = set().union(*(x["ayahs"] for x in sel_tr))

    # Build auxiliary extended unseen-reciter pool (strictly non-overlapping with train & val)
    ext_test_pairs = []
    for x in phase2_pool:
        pid = x["pair_id"]
        if pid in split_map:
            continue
        if x["reader_id"] in TEST_RECITERS and not (x["ayahs"] & train_ayahs) and not (x["ayahs"] & set().union(*(v["ayahs"] for v in sel_v))):
            ext_test_pairs.append(x)
        # Record every pruned pair in stage3_excluded_samples.csv
        if x["reader_id"] in VAL_RECITERS:
            why = "val_reciter_candidate_excluded_to_preserve_train_ayah_isolation"
        elif x["reader_id"] in TEST_RECITERS:
            why = "test_reciter_candidate_excluded_to_preserve_train_ayah_isolation"
        else:
            shared = sorted(x["ayahs"] & eval_ayahs)
            why = f"train_candidate_overlaps_eval_src_or_donor_ayahs:{shared}"
        for srec in (x["correct"], x["incorrect"]):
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
                    "exclusion_stage": "phase2_ayah_isolation",
                    "exclusion_reason": why,
                }
            )

    # HARD AUTOMATED LEAKAGE ASSERTIONS
    assert len(sel_tr) > 0 and len(sel_v) == TARGET_VAL_PAIRS and len(sel_t) == TARGET_TEST_PAIRS, (
        f"Unexpected split counts: train={len(sel_tr)}, val={len(sel_v)}, test={len(sel_t)}"
    )
    splits_data = {"train": sel_tr, "val": sel_v, "test": sel_t}
    sets_by_split = {}
    for sp, lst in splits_data.items():
        sets_by_split[sp] = {
            "readers": {x["reader_id"] for x in lst},
            "moshafs": {x["moshaf_id"] for x in lst},
            "src_ayahs": {x["correct"]["source_ayah"] for x in lst},
            "don_ayahs": {x["correct"]["donor_ayah"] for x in lst} | {x["incorrect"]["donor_ayah"] for x in lst},
            "all_ayahs": set().union(*(x["ayahs"] for x in lst)),
            "occ_ids": set().union(*(x["occ_ids"] for x in lst)),
            "moshaf_ayahs": {(x["moshaf_id"], a) for x in lst for a in x["ayahs"]},
            "pair_ids": {x["pair_id"] for x in lst},
        }

    for s1, s2 in [("train", "val"), ("train", "test"), ("val", "test")]:
        a, b = sets_by_split[s1], sets_by_split[s2]
        assert a["pair_ids"].isdisjoint(b["pair_ids"]), f"Pair leak {s1}-{s2}"
        assert a["readers"].isdisjoint(b["readers"]), f"Reciter leak {s1}-{s2}"
        assert a["moshafs"].isdisjoint(b["moshafs"]), f"Moshaf leak {s1}-{s2}"
        assert a["all_ayahs"].isdisjoint(b["all_ayahs"]), (
            f"Ayah leak {s1}-{s2}: {a['all_ayahs'] & b['all_ayahs']}"
        )
        assert a["moshaf_ayahs"].isdisjoint(b["moshaf_ayahs"]), f"(moshaf,ayah) leak {s1}-{s2}"
        assert a["occ_ids"].isdisjoint(b["occ_ids"]), f"Occurrence leak {s1}-{s2}"

    all_used_ayahs = set().union(*(sets_by_split[sp]["all_ayahs"] for sp in ("train", "val", "test")))
    all_used_occ = set().union(*(sets_by_split[sp]["occ_ids"] for sp in ("train", "val", "test")))
    assert all_used_ayahs.isdisjoint(proto_ayahs), f"Stage 3 proto Ayah leak: {all_used_ayahs & proto_ayahs}"
    assert all_used_occ.isdisjoint(proto_occ_ids), "Stage 3 proto occurrence leak"

    # Also assert ALL 1500+4000 accountability
    final_sample_rows = []
    split_manifest_rows = []
    for sp in ("train", "val", "test"):
        for x in splits_data[sp]:
            p = x["pair"]
            split_manifest_rows.append(
                {
                    "pair_id": x["pair_id"],
                    "stage3_split": sp,
                    "original_stage4_split": p["split"],
                    "reader_id": x["reader_id"],
                    "moshaf_id": x["moshaf_id"],
                    "recitation_speed": x["recitation_speed"],
                    "sample_type": x["sample_type"],
                    "source_ayah": x["correct"]["source_ayah"],
                    "correct_donor_ayah": x["correct"]["donor_ayah"],
                    "incorrect_donor_ayah": x["incorrect"]["donor_ayah"],
                    "prev_vowel": p["prev_vowel"],
                    "next_letter": p["next_letter"],
                    "correct_sample_id": p["correct_sample_id"],
                    "incorrect_sample_id": p["incorrect_sample_id"],
                }
            )
            for srec in (x["correct"], x["incorrect"]):
                res = resolved_by_sid[srec["sample_id"]]
                final_sample_rows.append(
                    {
                        "pair_id": x["pair_id"],
                        "sample_id": srec["sample_id"],
                        "stage3_split": sp,
                        "original_stage4_split": srec["split"],
                        "label": srec["label"],
                        "actual_pronunciation_class": srec["actual_pronunciation_class"],
                        "target_rule": srec["target_rule"],
                        "donor_source_rule": srec["donor_source_rule"],
                        "reader_id": srec["reader_id"],
                        "moshaf_id": srec["moshaf_id"],
                        "recitation_speed": srec["recitation_speed"],
                        "sample_type": srec["sample_type"],
                        "source_ayah": srec["source_ayah"],
                        "donor_ayah": srec["donor_ayah"],
                        "prev_vowel": srec["prev_vowel"],
                        "next_letter": srec["next_letter"],
                        "audio_path": srec["audio_path"],
                        "duration": srec["duration"],
                        "crop_phonemes": srec["crop_phonemes"],
                        "target_phonemes": res["target_phonemes"],
                        "meem_char_offset_in_crop": srec["meem_char_offset_in_crop"],
                        "target_chunk_idx": res["target_chunk_idx"],
                        "target_shidda": res["target_sifat"][res["target_chunk_idx"]]["shidda_or_rakhawa"],
                        "target_ghonna": res["target_sifat"][res["target_chunk_idx"]]["ghonna"],
                        "resolution_source": res["resolution_source"],
                        "muaalem_proc_junction": srec["muaalem_proc_junction"],
                        "proc_p_meem_max": srec["proc_p_meem_max"],
                        "proc_p_ikhfa_max": srec["proc_p_ikhfa_max"],
                    }
                )

    assert len(final_sample_rows) + len(excluded_rows) == len(samples), (
        f"Accountability mismatch: {len(final_sample_rows)} + {len(excluded_rows)} != {len(samples)}"
    )

    # Save manifests
    split_path = META_DIR / "stage3_split_manifest.csv"
    with open(split_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(split_manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(split_manifest_rows)

    final_path = META_DIR / "stage3_final_training_manifest.csv"
    with open(final_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(final_sample_rows[0].keys()))
        w.writeheader()
        w.writerows(final_sample_rows)

    excl_path = META_DIR / "stage3_excluded_samples.csv"
    with open(excl_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(excluded_rows[0].keys()))
        w.writeheader()
        w.writerows(excluded_rows)

    # Save extended unseen-reciter secondary diagnostic test CSV (also verified 0 overlap w/ train & val)
    ext_all = sel_t + ext_test_pairs
    ext_rows = []
    for x in ext_all:
        for srec in (x["correct"], x["incorrect"]):
            res = resolved_by_sid[srec["sample_id"]]
            ext_rows.append(
                {
                    "pair_id": x["pair_id"],
                    "sample_id": srec["sample_id"],
                    "is_primary_strict_test": x["pair_id"] in sets_by_split["test"]["pair_ids"],
                    "label": srec["label"],
                    "reader_id": srec["reader_id"],
                    "moshaf_id": srec["moshaf_id"],
                    "recitation_speed": srec["recitation_speed"],
                    "sample_type": srec["sample_type"],
                    "source_ayah": srec["source_ayah"],
                    "donor_ayah": srec["donor_ayah"],
                    "prev_vowel": srec["prev_vowel"],
                    "next_letter": srec["next_letter"],
                    "audio_path": srec["audio_path"],
                    "duration": srec["duration"],
                    "crop_phonemes": srec["crop_phonemes"],
                    "target_phonemes": res["target_phonemes"],
                    "meem_char_offset_in_crop": srec["meem_char_offset_in_crop"],
                    "target_chunk_idx": res["target_chunk_idx"],
                    "target_shidda": res["target_sifat"][res["target_chunk_idx"]]["shidda_or_rakhawa"],
                }
            )
    ext_path = META_DIR / "stage3_extended_unseen_reciter_test.csv"
    with open(ext_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(ext_rows[0].keys()))
        w.writeheader()
        w.writerows(ext_rows)

    audit = {
        "counts": {
            "total_stage4_samples": len(samples),
            "final_included_pairs": len(split_manifest_rows),
            "final_included_samples": len(final_sample_rows),
            "excluded_total_samples": len(excluded_rows),
            "excluded_by_stage": dict(Counter(r["exclusion_stage"] for r in excluded_rows)),
            "extended_unseen_reciter_pairs": len(ext_all),
        },
        "splits": {
            sp: {
                "pairs": len(splits_data[sp]),
                "samples": 2 * len(splits_data[sp]),
                "readers": sorted(sets_by_split[sp]["readers"]),
                "moshafs": sorted(sets_by_split[sp]["moshafs"]),
                "sample_types": dict(Counter(x["sample_type"] for x in splits_data[sp])),
                "prev_vowels": dict(Counter(x["pair"]["prev_vowel"] for x in splits_data[sp])),
                "unique_src_ayahs": len(sets_by_split[sp]["src_ayahs"]),
                "unique_don_ayahs": len(sets_by_split[sp]["don_ayahs"]),
                "unique_all_ayahs": len(sets_by_split[sp]["all_ayahs"]),
            }
            for sp in ("train", "val", "test")
        },
        "leakage_checks": {
            "cross_split_reciter_overlap": 0,
            "cross_split_moshaf_overlap": 0,
            "cross_split_all_ayah_overlap": 0,
            "cross_split_recording_overlap": 0,
            "cross_split_occurrence_overlap": 0,
            "stage3_prototype_ayah_overlap": 0,
            "all_assertions_passed": True,
        },
    }
    (LOG_DIR / "phase2_split_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[Phase 2 COMPLETE] train={len(sel_tr)} pairs ({2*len(sel_tr)} clips), "
        f"val={len(sel_v)} pairs ({2*len(sel_v)} clips, recs={sorted(VAL_RECITERS)}), "
        f"test={len(sel_t)} pairs ({2*len(sel_t)} clips, recs={sorted(TEST_RECITERS)}), "
        f"extended_unseen_test={len(ext_all)} pairs; excluded={len(excluded_rows)} samples "
        f"(total accounted={len(final_sample_rows) + len(excluded_rows)}/4000).",
        flush=True,
    )
    print("ALL 5-WAY LEAKAGE ASSERTIONS PASSED (0 OVERLAP).", flush=True)


if __name__ == "__main__":
    main()
