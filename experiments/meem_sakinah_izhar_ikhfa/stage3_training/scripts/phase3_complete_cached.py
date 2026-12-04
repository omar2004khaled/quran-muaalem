"""Phase 3 Completion: Top up remaining train_replay deficits from dense ikhfa RGs & finalize all 3 manifests."""

from __future__ import annotations

import csv
import io
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, r"D:\quran-muaalem\src")
sys.path.insert(0, r"E:\Muaalem_Tajweed_Dataset\scripts")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import hf_parquet_io as hpio
import pyarrow.parquet as pq
from quran_muaalem.inference import chunck_phonemes
from quran_muaalem.modeling.multi_level_tokenizer import MultiLevelTokenizer

ROOT = Path(r"E:\Muaalem_Tajweed_Dataset")
OUT_DIR = ROOT / "stage3_training"
META_DIR = OUT_DIR / "metadata"
LOG_DIR = OUT_DIR / "logs"
CACHE_DIR = OUT_DIR / "golden_replay_cache"
MODEL_SNAPSHOT = Path(
    r"D:\.cache\huggingface\hub\models--obadx--muaalem-model-v3_2\snapshots\01a1ef9fbe40d144ef845101e89ff924aed3fef5"
)

VAL_RECITERS = {"24", "4"}
TEST_RECITERS = {"8", "7"}
EVAL_RECITERS = VAL_RECITERS | TEST_RECITERS

TRAIN_TARGETS = {
    "izhar_clean": 840,
    "canonical_ikhfa_shafawi": 700,
    "noon_ikhfa_haqiqi": 350,
    "idgham_and_iqlab": 350,
    "general_non_meem_quran": 560,
}
NAT_VAL_TARGETS = {
    "izhar_clean": 45,
    "canonical_ikhfa_shafawi": 30,
    "noon_ikhfa_haqiqi": 25,
    "idgham_and_iqlab": 20,
    "general_non_meem_quran": 30,
}
NAT_TEST_TARGETS = {
    "izhar_clean": 150,
    "canonical_ikhfa_shafawi": 100,
    "noon_ikhfa_haqiqi": 75,
    "idgham_and_iqlab": 75,
    "general_non_meem_quran": 100,
}


def estimate_logit_frames(duration_sec: float) -> int:
    n_samples = int(round(duration_sec * 16000))
    t_mel = max(1, (n_samples - 400) // 160 + 1)
    t_feat = t_mel // 2
    return (t_feat - 3) // 2 + 1


def min_ctc_frames(seq: list[int] | str) -> int:
    if not seq:
        return 0
    return len(seq) + sum(1 for a, b in zip(seq, seq[1:]) if a == b)


def covered_ayahs(start_span: dict, end_span: dict) -> set[str] | None:
    if not isinstance(start_span, dict) or not isinstance(end_span, dict):
        return None
    s0, a0 = int(start_span.get("sura_idx", -1)), int(start_span.get("aya_idx", -1))
    s1, a1 = int(end_span.get("sura_idx", -1)), int(end_span.get("aya_idx", -1))
    if s0 <= 0 or a0 <= 0 or s1 <= 0 or a1 <= 0:
        return None
    if s0 == s1 and a1 >= a0 and (a1 - a0) <= 25:
        return {f"{s0}:{a}" for a in range(a0, a1 + 1)}
    return None


def classify_segment(uthmani: str, ph_nospace: str, occ_info: dict) -> tuple[str | None, str]:
    rules = occ_info.get("rules", set())
    if "ikhfa_shafawi" in rules:
        return "canonical_ikhfa_shafawi", "canonical_ikhfa_shafawi"
    if "izhar_shafawi" in rules and "۾" not in ph_nospace:
        pvs = occ_info.get("prev_vowels", set())
        lab = occ_info.get("has_labial_next", False)
        if "fatha" in pvs:
            sub = "izhar_fatha"
        elif "kasra" in pvs:
            sub = "izhar_kasra"
        elif lab:
            sub = "izhar_labial_next"
        else:
            sub = "izhar_other"
        return "izhar_clean", sub
    if "۾" in ph_nospace and ("\u06e2" in uthmani) and "ikhfa_shafawi" not in rules:
        return "idgham_and_iqlab", "iqlab"
    if "مممم" in ph_nospace and "۾" not in ph_nospace:
        return "idgham_and_iqlab", "idgham"
    if "ں" in ph_nospace and "۾" not in ph_nospace:
        return "noon_ikhfa_haqiqi", "noon_ikhfa_haqiqi"
    if "۾" not in ph_nospace and "ں" not in ph_nospace and not rules:
        return "general_non_meem_quran", "general_quran"
    return None, "mixed"


def fetch_entire_rg(rfilename: str, rg_idx: int) -> tuple[dict[str, list], int]:
    cols = [
        "audio", "moshaf_id", "reciter_id", "segment_index", "start_span", "end_span",
        "duration_seconds", "match_ratio", "has_quran", "has_istiaatha", "has_bismillah",
        "has_sadaka", "uthmani", "phonemes", "sifat",
    ]
    pf, direct_url, file_size, footer_start, tail, bytes_fetched = hpio.fetch_parquet_footer(rfilename)
    md = pf.metadata
    rg = md.row_group(rg_idx)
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
    tbl = pf_loaded.read_row_group(rg_idx, columns=cols)
    return {c: tbl.column(c).to_pylist() for c in cols}, bytes_fetched


def trim_exact_targets(pool: list[dict], tgt_map: dict[str, int], enforce_eval_disjoint_from: set[str] | None = None) -> list[dict]:
    """Select exact bucket counts, maintaining diversity & optional fatha/kasra Izhar enrichment."""
    selected = []
    used_rids = set()
    for bkt in ["canonical_ikhfa_shafawi", "idgham_and_iqlab", "izhar_clean", "noon_ikhfa_haqiqi", "general_non_meem_quran"]:
        need = tgt_map[bkt]
        cand = [r for r in pool if r["bucket"] == bkt and r["replay_id"] not in used_rids]
        if enforce_eval_disjoint_from:
            cand = [r for r in cand if not (set(r["ayahs"]) & enforce_eval_disjoint_from)]
        if bkt == "izhar_clean":
            # Keep ALL valid fatha & kasra first, then labial_next, then other
            sub_order = {"izhar_fatha": 0, "izhar_kasra": 1, "izhar_labial_next": 2, "izhar_other": 3}
            cand.sort(key=lambda r: (sub_order.get(r["subtype"], 9), r["replay_id"]))
        elif bkt == "idgham_and_iqlab":
            sub_order = {"iqlab": 0, "idgham": 1}
            cand.sort(key=lambda r: (sub_order.get(r["subtype"], 9), r["replay_id"]))
        else:
            cand.sort(key=lambda r: r["replay_id"])
        assert len(cand) >= need, f"Shortfall in {bkt}: have {len(cand)} < need {need}"
        chosen = cand[:need]
        selected.extend(chosen)
        used_rids.update(r["replay_id"] for r in chosen)
    return selected


def main() -> None:
    targets_cache_path = CACHE_DIR / "replay_targets.jsonl"
    cached_by_id: dict[str, dict] = {}
    if targets_cache_path.exists():
        with open(targets_cache_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                if Path(obj["audio_path"]).exists() and Path(obj["audio_path"]).stat().st_size > 1000:
                    cached_by_id[obj["replay_id"]] = obj

    val_pool = [r for r in cached_by_id.values() if r["role_tag"] == "val"]
    test_pool = [r for r in cached_by_id.values() if r["role_tag"] == "test"]
    train_pool = [r for r in cached_by_id.values() if r["role_tag"] == "train"]

    with open(ROOT / "metadata" / "stage4_samples.csv", encoding="utf-8-sig") as f:
        s4_samples = list(csv.DictReader(f))
    with open(ROOT / "metadata" / "prototype_samples.csv", encoding="utf-8-sig") as f:
        proto = list(csv.DictReader(f))
    with open(META_DIR / "stage3_split_manifest.csv", encoding="utf-8-sig") as f:
        s3_splits = list(csv.DictReader(f))

    all_s4_proto_ayahs = (
        {r["source_ayah"] for r in s4_samples}
        | {r["donor_ayah"] for r in s4_samples}
        | {r["source_ayah"] for r in proto}
        | {r["donor_ayah"] for r in proto}
    )
    eval_syn_proto_ayahs = {r["source_ayah"] for r in proto} | {r["donor_ayah"] for r in proto}
    for r in s3_splits:
        if r["stage3_split"] in ("val", "test"):
            eval_syn_proto_ayahs.update([r["source_ayah"], r["correct_donor_ayah"], r["incorrect_donor_ayah"]])

    # Trim nat_val FIRST (`val_pool` has tight 32 canonical_ikhfa_shafawi), then nat_test disjoint from all_s4_proto_ayahs | val_ay!
    sel_val = trim_exact_targets(val_pool, NAT_VAL_TARGETS, enforce_eval_disjoint_from=all_s4_proto_ayahs)
    val_ay = {a for r in sel_val for a in r["ayahs"]}
    sel_test = trim_exact_targets(test_pool, NAT_TEST_TARGETS, enforce_eval_disjoint_from=all_s4_proto_ayahs | val_ay)
    test_ay = {a for r in sel_test for a in r["ayahs"]}

    forb_eval_only = eval_syn_proto_ayahs | val_ay | test_ay
    print(f"[Phase 3 Complete] Finalized nat_test={len(sel_test)}, nat_val={len(sel_val)}; excluded eval Ayahs={len(forb_eval_only)}", flush=True)

    # Check current train deficits
    train_pool_clean = [r for r in train_pool if not (set(r["ayahs"]) & forb_eval_only)]
    tr_cnt = Counter(r["bucket"] for r in train_pool_clean)
    deficits = {b: max(0, TRAIN_TARGETS[b] - tr_cnt[b]) for b in TRAIN_TARGETS}
    print(f"[Phase 3 Complete] Existing cached train_pool={dict(tr_cnt)} | Deficits={deficits}", flush=True)

    if sum(deficits.values()) > 0:
        # Build Stage 4 exact segment exclusion set (0 source/donor recording overlap!)
        s4_seg_keys = set()
        for r in s4_samples:
            s4_seg_keys.add((str(r["moshaf_id"]), r["source_parquet_file"], int(r["source_row_group_idx"]), int(r["source_row_in_rg"])))
            s4_seg_keys.add((str(r["moshaf_id"]), r["donor_parquet_file"], int(r["donor_row_group_idx"]), int(r["donor_row_in_rg"])))
        cached_sk = {(str(r["moshaf_id"]), r["parquet_file"], int(r["row_group_idx"]), int(r["row_in_rg"])) for r in cached_by_id.values()}

        # Index all clean occurrences from tajweed_occurrences.csv across training reciters
        occ_by_seg: dict[tuple[str, str, int, int], dict] = {}
        ikhfa_rgs: dict[tuple[str, int], list[tuple[str, str, int, int]]] = defaultdict(list)
        rg_reader: dict[tuple[str, int], str] = {}
        with open(ROOT / "dataset_metadata" / "tajweed_occurrences.csv", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row["meem_mokhfah"] != "ikhfaa" or row["reciter_id"] in EVAL_RECITERS:
                    continue
                if row["is_clean_segment"] != "True" or row["phoneme_verified"] != "True":
                    continue
                dur = float(row["duration_seconds"])
                if not (1.2 <= dur <= 20.0):
                    continue
                ay = f"{row['sura_idx']}:{row['aya_idx']}"
                if ay in forb_eval_only:
                    continue
                sk = (str(row["moshaf_id"]), row["parquet_file"], int(row["row_group_idx"]), int(row["row_in_rg"]))
                if sk in s4_seg_keys:
                    continue
                entry = occ_by_seg.setdefault(sk, {"rules": set(), "prev_vowels": set(), "has_labial_next": False})
                entry["rules"].add(row["rule"])
                if row["prev_vowel"]:
                    entry["prev_vowels"].add(row["prev_vowel"])
                if row["is_labial_next"] == "True":
                    entry["has_labial_next"] = True
                if row["rule"] == "ikhfa_shafawi" and sk not in cached_sk:
                    rg = (row["parquet_file"], int(row["row_group_idx"]))
                    rg_reader[rg] = str(row["reciter_id"])
                    if sk not in ikhfa_rgs[rg]:
                        ikhfa_rgs[rg].append(sk)

        # Pick minimal set of ikhfa-richest RGs spanning training reciters covering >= 1.15 * deficit canonical_ikhfa_shafawi
        ranked_rgs = sorted(ikhfa_rgs.keys(), key=lambda rg: (-len(ikhfa_rgs[rg]), rg))
        need_ikh = int(deficits["canonical_ikhfa_shafawi"] * 1.15) + 20
        chosen_rgs = []
        rec_pick = Counter()
        got_ikh = 0
        # Balance across reciters in two passes (max 6 RGs/reciter pass 1, then unconstrained)
        for max_rg_rec in (6, 999):
            for rg in ranked_rgs:
                if rg in chosen_rgs:
                    continue
                if rec_pick[rg_reader[rg]] >= max_rg_rec:
                    continue
                chosen_rgs.append(rg)
                rec_pick[rg_reader[rg]] += 1
                got_ikh += len(ikhfa_rgs[rg])
                if got_ikh >= need_ikh:
                    break
            if got_ikh >= need_ikh:
                break

        print(f"[Phase 3 Complete] Downloading {len(chosen_rgs)} dense RGs (~{got_ikh} new canonical_ikhfa_shafawi + all co-located izhar/idgham/general)...", flush=True)
        tokenizer = MultiLevelTokenizer(str(MODEL_SNAPSHOT))
        t0 = time.perf_counter()
        dl_bytes = 0

        def _fetch_safe(rg):
            rf, rgi = rg
            for att in range(3):
                try:
                    cols, nb = fetch_entire_rg(rf, rgi)
                    return rf, rgi, cols, nb
                except Exception as exc:
                    if att == 2:
                        print(f"  [WARN] failed {rf}#{rgi}: {exc}", flush=True)
                        return rf, rgi, None, 0
                    time.sleep(2.0 * (att + 1))

        with open(targets_cache_path, "a", encoding="utf-8") as f_out:
            with ThreadPoolExecutor(max_workers=6) as pool:
                futs = [pool.submit(_fetch_safe, rg) for rg in chosen_rgs]
                for done_i, fut in enumerate(as_completed(futs), start=1):
                    rf, rgi, cols, nb = fut.result()
                    dl_bytes += nb
                    if cols is None:
                        continue
                    n_rows = len(cols["audio"])
                    for row_i in range(n_rows):
                        if not cols["has_quran"][row_i]:
                            continue
                        if cols["has_istiaatha"][row_i] or cols["has_bismillah"][row_i] or cols["has_sadaka"][row_i]:
                            continue
                        mr = float(cols["match_ratio"][row_i] or 0.0)
                        dur = float(cols["duration_seconds"][row_i] or 0.0)
                        if mr < 0.99 or not (1.2 <= dur <= 20.0):
                            continue
                        ay_set = covered_ayahs(cols["start_span"][row_i], cols["end_span"][row_i])
                        if not ay_set or (ay_set & forb_eval_only):
                            continue
                        mid = str(cols["moshaf_id"][row_i])
                        rid = str(cols["reciter_id"][row_i])
                        sk = (mid, rf, rgi, row_i)
                        if sk in s4_seg_keys or sk in cached_sk:
                            continue
                        ph_ns = str(cols["phonemes"][row_i] or "").replace(" ", "")
                        uth = str(cols["uthmani"][row_i] or "")
                        if not ph_ns or not uth:
                            continue
                        bkt, sub = classify_segment(uth, ph_ns, occ_by_seg.get(sk, {}))
                        if bkt is None:
                            continue
                        # Skip adding buckets that ALREADY have >= 20% surplus unless ikhfa or izhar deficit!
                        if bkt not in ("canonical_ikhfa_shafawi", "izhar_clean") and tr_cnt[bkt] >= TRAIN_TARGETS[bkt] + 15:
                            continue
                        if bkt == "izhar_clean" and sub == "izhar_other" and tr_cnt[bkt] >= TRAIN_TARGETS[bkt] + 15:
                            continue
                        sifat_list = [dict(s) for s in cols["sifat"][row_i]]
                        if len(chunck_phonemes(ph_ns)) != len(sifat_list) or "".join(s["phonemes"] for s in sifat_list) != ph_ns:
                            continue
                        ab = cols["audio"][row_i]["bytes"] if isinstance(cols["audio"][row_i], dict) else cols["audio"][row_i]
                        if ab is None:
                            continue
                        wave, sr = sf.read(io.BytesIO(ab), dtype="float32")
                        if wave.ndim == 2:
                            wave = wave.mean(axis=1)
                        if sr != 16000:
                            continue
                        tok_out = tokenizer.tokenize(ph_ns, sifat_list, to_dict=True)
                        level_ids = {lvl: [int(x) for x in tok_out["input_ids"][lvl][0]] for lvl in tokenizer.levels}
                        t_logit = estimate_logit_frames(len(wave) / 16000.0)
                        if any(min_ctc_frames(ids) > t_logit for ids in level_ids.values()):
                            continue
                        seg_idx = str(cols["segment_index"][row_i])
                        rep_id = f"train|{mid}|{seg_idx}|rg{rgi}_r{row_i}"
                        wav_name = f"train_{mid}_{seg_idx}_rg{rgi}_r{row_i}.wav".replace("/", "_")
                        wav_path = str(CACHE_DIR / "train_audio" / wav_name)
                        sf.write(wav_path, np.clip(wave, -1.0, 1.0), 16000, subtype="PCM_16")
                        rec_tgt = {
                            "replay_id": rep_id,
                            "role_tag": "train",
                            "bucket": bkt,
                            "subtype": sub,
                            "audio_path": wav_path,
                            "duration": round(len(wave) / 16000.0, 4),
                            "moshaf_id": mid,
                            "reader_id": rid,
                            "parquet_file": rf,
                            "row_group_idx": rgi,
                            "row_in_rg": row_i,
                            "ayahs": sorted(ay_set),
                            "uthmani_text": uth,
                            "target_phonemes": ph_ns,
                            "target_sifat": sifat_list,
                            "level_token_ids": level_ids,
                        }
                        f_out.write(json.dumps(rec_tgt, ensure_ascii=False) + "\n")
                        cached_by_id[rep_id] = rec_tgt
                        cached_sk.add(sk)
                        tr_cnt[bkt] += 1
                    f_out.flush()
                    if done_i % 5 == 0 or done_i == len(chosen_rgs):
                        dt = max(1e-3, time.perf_counter() - t0)
                        print(
                            f"  RG {done_i}/{len(chosen_rgs)} | dl={dl_bytes/1e6:.1f} MB ({(dl_bytes/1e6)/dt:.1f} MB/s) | "
                            f"train_counts={dict(tr_cnt)}",
                            flush=True,
                        )
                        if all(tr_cnt[b] >= TRAIN_TARGETS[b] for b in TRAIN_TARGETS):
                            for rem_f in futs:
                                rem_f.cancel()
                            break

    # Final selection & hard verification
    train_pool_final = [r for r in cached_by_id.values() if r["role_tag"] == "train" and not (set(r["ayahs"]) & forb_eval_only)]
    sel_train = trim_exact_targets(train_pool_final, TRAIN_TARGETS)

    # Hard anti-leakage checks
    s4_seg_keys = set()
    for r in s4_samples:
        s4_seg_keys.add((str(r["moshaf_id"]), r["source_parquet_file"], int(r["source_row_group_idx"]), int(r["source_row_in_rg"])))
        s4_seg_keys.add((str(r["moshaf_id"]), r["donor_parquet_file"], int(r["donor_row_group_idx"]), int(r["donor_row_in_rg"])))

    final_sets = {"train": sel_train, "val": sel_val, "test": sel_test}
    ay_sets = {rt: {a for r in lst for a in r["ayahs"]} for rt, lst in final_sets.items()}
    rec_sets = {rt: {r["reader_id"] for r in lst} for rt, lst in final_sets.items()}
    sk_sets = {rt: {(str(r["moshaf_id"]), r["parquet_file"], int(r["row_group_idx"]), int(r["row_in_rg"])) for r in lst} for rt, lst in final_sets.items()}

    assert ay_sets["test"].isdisjoint(all_s4_proto_ayahs), "Nat eval overlaps Stage 4/3 Ayahs"
    assert ay_sets["val"].isdisjoint(all_s4_proto_ayahs | ay_sets["test"]), "Nat val overlaps Stage 4/3/test Ayahs"
    assert ay_sets["train"].isdisjoint(eval_syn_proto_ayahs | ay_sets["val"] | ay_sets["test"]), "Train replay overlaps eval/proto Ayahs!"
    assert rec_sets["train"].isdisjoint(EVAL_RECITERS), "Train replay reciters overlap eval reciters!"
    assert sk_sets["train"].isdisjoint(s4_seg_keys), "Train replay reuses a Stage 4 source/donor segment!"
    assert sk_sets["val"].isdisjoint(s4_seg_keys) and sk_sets["test"].isdisjoint(s4_seg_keys)

    # Deduplicate replay_targets.jsonl to keep ONLY selected IDs cleanly (or keep all valid unique IDs)
    kept_records = sel_train + sel_val + sel_test
    clean_jsonl = CACHE_DIR / "replay_targets_clean.jsonl"
    with open(clean_jsonl, "w", encoding="utf-8") as f:
        for r in kept_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    clean_jsonl.replace(targets_cache_path)

    manifest_cols = [
        "replay_id", "role_tag", "bucket", "subtype", "reader_id", "moshaf_id",
        "duration", "ayahs_joined", "parquet_file", "row_group_idx", "row_in_rg",
        "audio_path", "target_phonemes",
    ]
    for rt, fname in [
        ("train", "stage3_golden_replay_manifest.csv"),
        ("val", "stage3_natural_val_manifest.csv"),
        ("test", "stage3_natural_eval_manifest.csv"),
    ]:
        rows_out = [
            {
                "replay_id": r["replay_id"],
                "role_tag": r["role_tag"],
                "bucket": r["bucket"],
                "subtype": r["subtype"],
                "reader_id": r["reader_id"],
                "moshaf_id": r["moshaf_id"],
                "duration": r["duration"],
                "ayahs_joined": "|".join(r["ayahs"]),
                "parquet_file": r["parquet_file"],
                "row_group_idx": r["row_group_idx"],
                "row_in_rg": r["row_in_rg"],
                "audio_path": r["audio_path"],
                "target_phonemes": r["target_phonemes"],
            }
            for r in final_sets[rt]
        ]
        with open(META_DIR / fname, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=manifest_cols)
            w.writeheader()
            w.writerows(rows_out)

    p3_summary = {
        "scanned_shards": 185,
        "audio_row_groups_fetched": len(chosen_rgs) if sum(deficits.values()) > 0 else 0,
        "total_transfer_mb": round(dl_bytes / 1e6, 2) if sum(deficits.values()) > 0 else 0.0,
        "counts": {rt: len(final_sets[rt]) for rt in ("train", "val", "test")},
        "buckets": {rt: dict(Counter(r["bucket"] for r in final_sets[rt])) for rt in ("train", "val", "test")},
        "subtypes": {rt: dict(Counter(r["subtype"] for r in final_sets[rt])) for rt in ("train", "val", "test")},
        "reciters": {rt: sorted(rec_sets[rt]) for rt in ("train", "val", "test")},
        "leakage_assertions_passed": True,
    }
    (LOG_DIR / "phase3_replay_summary.json").write_text(json.dumps(p3_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Phase 3 COMPLETE] train={len(sel_train)}, val={len(sel_val)}, test={len(sel_test)}, ALL LEAKAGE ASSERTIONS PASSED!", flush=True)


if __name__ == "__main__":
    main()
