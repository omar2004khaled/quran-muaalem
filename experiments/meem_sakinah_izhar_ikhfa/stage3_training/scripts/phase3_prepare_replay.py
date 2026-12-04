"""Phase 3: Build, verify, and cache clean Golden Replay (2,800) + Natural Val (150) + Natural Eval (500)."""

from __future__ import annotations

import csv
import io
import json
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, r"D:\quran-muaalem\src")
sys.path.insert(0, r"E:\Muaalem_Tajweed_Dataset\scripts")

from quran_muaalem.inference import chunck_phonemes
from quran_muaalem.modeling.multi_level_tokenizer import MultiLevelTokenizer
import hf_parquet_io as hpio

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

TRAIN_TARGETS = {
    "izhar_clean": 865,
    "canonical_ikhfa_shafawi": 650,
    "noon_ikhfa_haqiqi": 375,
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
    return None  # Conservatively skip cross-surah spans to guarantee unambiguous Ayah isolation


def classify_segment(
    seg_key: tuple[str, str, int, int],
    uthmani: str,
    ph_nospace: str,
    occ_seg_info: dict,
) -> tuple[str | None, str]:
    """Classify clean segment into one of the 5 balanced replay buckets + subtype tag."""
    rules = occ_seg_info.get("rules", set())
    if "ikhfa_shafawi" in rules:
        return "canonical_ikhfa_shafawi", "canonical_ikhfa_shafawi"
    if "izhar_shafawi" in rules and "۾" not in ph_nospace:
        pvs = occ_seg_info.get("prev_vowels", set())
        lab = occ_seg_info.get("has_labial_next", False)
        if "fatha" in pvs:
            sub = "izhar_fatha"
        elif "kasra" in pvs:
            sub = "izhar_kasra"
        elif lab:
            sub = "izhar_labial_next"
        else:
            sub = "izhar_other"
        return "izhar_clean", sub
    has_iqlab_sign = "\u06e2" in uthmani  # small high meem (iqlab)
    if "۾" in ph_nospace and has_iqlab_sign and "ikhfa_shafawi" not in rules:
        return "idgham_and_iqlab", "iqlab"
    if "مممم" in ph_nospace and "۾" not in ph_nospace:
        return "idgham_and_iqlab", "idgham"
    if "ں" in ph_nospace and "۾" not in ph_nospace:
        return "noon_ikhfa_haqiqi", "noon_ikhfa_haqiqi"
    if "۾" not in ph_nospace and "ں" not in ph_nospace and not rules:
        return "general_non_meem_quran", "general_quran"
    return None, "mixed_excluded"


def pick_split_candidates(
    candidates: list[dict],
    targets: dict[str, int],
    forbidden_ayahs: set[str],
    seed: int,
    prefer_clustered_rgs: bool = True,
) -> tuple[list[dict], set[str]]:
    """Select exact bucket counts clustered inside ikhfa-rich RGs without Ayah overlap."""
    rng = random.Random(seed)
    rg_density = Counter((c["parquet_file"], c["row_group_idx"]) for c in candidates)
    rg_ikh_density = Counter((c["parquet_file"], c["row_group_idx"]) for c in candidates if c["bucket"] == "canonical_ikhfa_shafawi")

    selected: list[dict] = []
    used_ayahs: set[str] = set()
    used_seg_keys: set[tuple] = set()

    bucket_order = [
        "canonical_ikhfa_shafawi",
        "idgham_and_iqlab",
        "izhar_clean",
        "noon_ikhfa_haqiqi",
        "general_non_meem_quran",
    ]
    rec_usage = Counter()

    def _rg_key_standard(x, selected_rgs):
        rg = (x["parquet_file"], x["row_group_idx"])
        return (
            0 if rg in selected_rgs else 1,
            -rg_ikh_density[rg],
            -rg_density[rg] if prefer_clustered_rgs else 0,
            x["segment_key"],
        )

    for bkt in bucket_order:
        need = targets[bkt]
        pool = [c for c in candidates if c["bucket"] == bkt and not (c["ayahs"] & forbidden_ayahs)]
        rng.shuffle(pool)
        selected_rgs = {(s["parquet_file"], s["row_group_idx"]) for s in selected}

        if bkt == "izhar_clean":
            sub_pools = defaultdict(list)
            for c in pool:
                sub_pools[c["subtype"]].append(c)
            sub_quotas = [
                ("izhar_fatha", int(round(0.35 * need))),
                ("izhar_kasra", int(round(0.28 * need))),
                ("izhar_labial_next", int(round(0.25 * need))),
                ("izhar_other", need),
            ]
            chosen_bkt = []
            for stype, sq in sub_quotas:
                sp = sub_pools[stype]
                sp.sort(key=lambda x: _rg_key_standard(x, selected_rgs))
                # Prefer items inside selected_rgs across ALL reciters before opening any new RG!
                in_rg = [c for c in sp if (c["parquet_file"], c["row_group_idx"]) in selected_rgs]
                out_rg = [c for c in sp if (c["parquet_file"], c["row_group_idx"]) not in selected_rgs]
                for tier_list in (in_rg, out_rg):
                    by_rec = defaultdict(list)
                    for c in tier_list:
                        by_rec[c["reader_id"]].append(c)
                    rec_iters = sorted(by_rec.keys(), key=lambda r: (rec_usage[r], r))
                    idx_map = {r: 0 for r in rec_iters}
                    progressed = True
                    while len([x for x in chosen_bkt if x["subtype"] == stype or stype == "izhar_other"]) < sq and len(chosen_bkt) < need and progressed:
                        progressed = False
                        for r in sorted(rec_iters, key=lambda rr: (rec_usage[rr], rr)):
                            lst = by_rec[r]
                            while idx_map[r] < len(lst):
                                cand = lst[idx_map[r]]
                                idx_map[r] += 1
                                if cand["segment_key"] in used_seg_keys or (cand["ayahs"] & forbidden_ayahs):
                                    continue
                                chosen_bkt.append(cand)
                                used_seg_keys.add(cand["segment_key"])
                                used_ayahs |= cand["ayahs"]
                                rec_usage[r] += 1
                                progressed = True
                                break
                            if len(chosen_bkt) >= need:
                                break
            selected.extend(chosen_bkt[:need])
            continue

        if bkt == "idgham_and_iqlab":
            sub_iq = [c for c in pool if c["subtype"] == "iqlab"]
            sub_id = [c for c in pool if c["subtype"] == "idgham"]
            sub_iq.sort(key=lambda x: _rg_key_standard(x, selected_rgs))
            sub_id.sort(key=lambda x: _rg_key_standard(x, selected_rgs))
            iq_quota = int(round(0.45 * need))
            chosen_bkt = []
            for lst, lim in [(sub_iq, iq_quota), (sub_id, need)]:
                by_rec = defaultdict(list)
                for c in lst:
                    by_rec[c["reader_id"]].append(c)
                recs = sorted(by_rec.keys())
                imap = {r: 0 for r in recs}
                progressed = True
                while len(chosen_bkt) < min(need, lim if lst is sub_iq else need) and progressed:
                    progressed = False
                    for r in sorted(recs, key=lambda rr: (rec_usage[rr], rr)):
                        rl = by_rec[r]
                        while imap[r] < len(rl):
                            cand = rl[imap[r]]
                            imap[r] += 1
                            if cand["segment_key"] in used_seg_keys or (cand["ayahs"] & forbidden_ayahs):
                                continue
                            chosen_bkt.append(cand)
                            used_seg_keys.add(cand["segment_key"])
                            used_ayahs |= cand["ayahs"]
                            rec_usage[r] += 1
                            progressed = True
                            break
                        if len(chosen_bkt) >= (lim if lst is sub_iq else need):
                            break
            if len(chosen_bkt) < need:
                pool.sort(key=lambda x: _rg_key_standard(x, selected_rgs))
                for cand in pool:
                    if len(chosen_bkt) >= need:
                        break
                    if cand["segment_key"] not in used_seg_keys and not (cand["ayahs"] & forbidden_ayahs):
                        chosen_bkt.append(cand)
                        used_seg_keys.add(cand["segment_key"])
                        used_ayahs |= cand["ayahs"]
                        rec_usage[cand["reader_id"]] += 1
            selected.extend(chosen_bkt[:need])
            continue

        # Standard bucket: for canonical_ikhfa_shafawi pick densest RGs globally (with reciter diversity cap)
        # so subsequent buckets reuse the exact same minimal RG set with zero extra RG fetches!
        pool.sort(key=lambda x: _rg_key_standard(x, selected_rgs))
        in_rg = [c for c in pool if (c["parquet_file"], c["row_group_idx"]) in selected_rgs] if selected_rgs else pool
        out_rg = [c for c in pool if (c["parquet_file"], c["row_group_idx"]) not in selected_rgs] if selected_rgs else []
        chosen_bkt = []

        if bkt == "canonical_ikhfa_shafawi" and not selected_rgs:
            # Global dense-RG pass with per-reciter cap so all 16 reciters participate without forcing 1-clip sparse RGs
            n_recs = max(1, len({c["reader_id"] for c in pool}))
            cap_rec = max(12, int(round(1.6 * need / n_recs)))
            per_rec_bkt = Counter()
            for tier_cap in (cap_rec, need):
                for cand in pool:
                    if len(chosen_bkt) >= need:
                        break
                    if cand["segment_key"] in used_seg_keys or (cand["ayahs"] & forbidden_ayahs):
                        continue
                    if per_rec_bkt[cand["reader_id"]] >= tier_cap:
                        continue
                    chosen_bkt.append(cand)
                    used_seg_keys.add(cand["segment_key"])
                    used_ayahs |= cand["ayahs"]
                    rec_usage[cand["reader_id"]] += 1
                    per_rec_bkt[cand["reader_id"]] += 1
        else:
            for tier_list in (in_rg, out_rg):
                by_rec = defaultdict(list)
                for c in tier_list:
                    by_rec[c["reader_id"]].append(c)
                recs = sorted(by_rec.keys())
                imap = {r: 0 for r in recs}
                progressed = True
                while len(chosen_bkt) < need and progressed:
                    progressed = False
                    for r in sorted(recs, key=lambda rr: (rec_usage[rr], rr)):
                        rl = by_rec[r]
                        while imap[r] < len(rl):
                            cand = rl[imap[r]]
                            imap[r] += 1
                            if cand["segment_key"] in used_seg_keys or (cand["ayahs"] & forbidden_ayahs):
                                continue
                            chosen_bkt.append(cand)
                            used_seg_keys.add(cand["segment_key"])
                            used_ayahs |= cand["ayahs"]
                            rec_usage[r] += 1
                            progressed = True
                            break
                        if len(chosen_bkt) >= need:
                            break
        selected.extend(chosen_bkt)

    return selected, used_ayahs


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for sub in ("train_audio", "val_audio", "test_audio"):
        (CACHE_DIR / sub).mkdir(parents=True, exist_ok=True)

    # 1. Compute strict exclusion sets: ALL Stage 4 (src + don) Ayahs + Stage 3 prototype Ayahs
    with open(ROOT / "metadata" / "stage4_samples.csv", encoding="utf-8-sig") as f:
        s4_samples = list(csv.DictReader(f))
    with open(ROOT / "metadata" / "prototype_samples.csv", encoding="utf-8-sig") as f:
        proto = list(csv.DictReader(f))

    all_s4_proto_ayahs = (
        {r["source_ayah"] for r in s4_samples}
        | {r["donor_ayah"] for r in s4_samples}
        | {r["source_ayah"] for r in proto}
        | {r["donor_ayah"] for r in proto}
    )
    print(f"[Phase 3] Excluding ALL {len(all_s4_proto_ayahs)} Stage4+Stage3 Ayahs from replay/natural eval.", flush=True)

    # 2. Load occurrence index from local tajweed_occurrences.csv (zero network)
    occ_by_seg: dict[tuple[str, str, int, int], dict] = {}
    ikhfa_shard_density: dict[str, Counter] = defaultdict(Counter)
    with open(ROOT / "dataset_metadata" / "tajweed_occurrences.csv", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["meem_mokhfah"] != "ikhfaa":
                continue
            if row["is_clean_segment"] != "True" or row["phoneme_verified"] != "True":
                continue
            dur = float(row["duration_seconds"])
            if not (1.2 <= dur <= 20.0):
                continue
            ayah_k = f"{row['sura_idx']}:{row['aya_idx']}"
            if ayah_k in all_s4_proto_ayahs:
                continue
            sk = (str(row["moshaf_id"]), row["parquet_file"], int(row["row_group_idx"]), int(row["row_in_rg"]))
            entry = occ_by_seg.setdefault(sk, {"rules": set(), "prev_vowels": set(), "has_labial_next": False})
            entry["rules"].add(row["rule"])
            if row["prev_vowel"]:
                entry["prev_vowels"].add(row["prev_vowel"])
            if row["is_labial_next"] == "True":
                entry["has_labial_next"] = True
            if row["rule"] == "ikhfa_shafawi":
                ikhfa_shard_density[str(row["moshaf_id"])][row["parquet_file"]] += 1

    # 3. Select shards to scan (ALL shards of val/test reciters + top 3 richest shards per train moshaf)
    moshafs = json.loads((ROOT / "dataset_metadata" / "moshaf_metadata.json").read_text(encoding="utf-8"))
    moshaf_by_id = {str(m["id"]): m for m in moshafs} if isinstance(moshafs, list) else moshafs
    repo_struct = json.loads((ROOT / "dataset_metadata" / "repository_structure.json").read_text(encoding="utf-8"))
    folders = repo_struct["folders"]

    # Map Stage 4 exact segment keys to guarantee 0 reuse of any raw RG row
    stage4_seg_keys = set()
    for r in s4_samples:
        stage4_seg_keys.add((str(r["moshaf_id"]), r["source_parquet_file"], int(r["source_row_group_idx"]), int(r["source_row_in_rg"])))
        stage4_seg_keys.add((str(r["moshaf_id"]), r["donor_parquet_file"], int(r["donor_row_group_idx"]), int(r["donor_row_in_rg"])))

    target_moshafs = [mid for mid, m in moshaf_by_id.items() if m.get("meem_mokhfah") == "ikhfaa"]
    shards_to_scan: list[tuple[str, str, str, str]] = []  # (rfilename, moshaf_id, reader_id, role)
    for mid in sorted(target_moshafs):
        m = moshaf_by_id[mid]
        rid = str(m["reciter_id"])
        role = "nat_val" if rid in VAL_RECITERS else ("nat_test" if rid in TEST_RECITERS else "train_replay")
        files = [f["rfilename"] for f in folders[f"moshaf_{mid}"]["files"] if f["rfilename"].endswith(".parquet")]
        for rf in files:
            shards_to_scan.append((rf, mid, rid, role))

    catalog_path = CACHE_DIR / "replay_candidate_catalog.jsonl"
    scanned_meta_bytes = 0
    catalog = []
    already_scanned_rfs = set()
    if catalog_path.exists():
        print(f"[Phase 3] Loading existing cached catalog from {catalog_path}...", flush=True)
        with open(catalog_path, encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                already_scanned_rfs.add(obj["rfilename"])
                obj["ayahs"] = set(obj["ayahs"])
                obj["segment_key"] = tuple(obj["segment_key"])
                catalog.append(obj)

    remaining_shards = [s for s in shards_to_scan if s[0] not in already_scanned_rfs]
    if remaining_shards:
        print(f"[Phase 3] Scanning non-audio metadata across {len(remaining_shards)} remaining shards ({len(already_scanned_rfs)} cached)...", flush=True)
        cols = [
            "moshaf_id", "reciter_id", "segment_index", "start_span", "end_span",
            "duration_seconds", "match_ratio", "has_quran", "has_istiaatha",
            "has_bismillah", "has_sadaka", "uthmani", "phonemes",
        ]

        def _scan_one(item: tuple[str, str, str, str]) -> tuple[list[dict], int]:
            rf, mid, rid, role = item
            tbl, st = hpio.read_parquet_columns_remote(rf, cols, max_workers=4, add_rg_coords=True)
            rows_py = tbl.to_pylist()
            out_list = []
            for row in rows_py:
                if not row.get("has_quran"):
                    continue
                if row.get("has_istiaatha") or row.get("has_bismillah") or row.get("has_sadaka"):
                    continue
                mr = float(row.get("match_ratio") or 0.0)
                if mr < 0.99:
                    continue
                dur = float(row.get("duration_seconds") or 0.0)
                if not (1.2 <= dur <= 20.0):
                    continue
                ay_set = covered_ayahs(row.get("start_span"), row.get("end_span"))
                if not ay_set or (ay_set & all_s4_proto_ayahs):
                    continue
                rg_idx = int(row["row_group_idx"])
                row_i = int(row["row_in_rg"])
                sk = (mid, rf, rg_idx, row_i)
                if sk in stage4_seg_keys:
                    continue
                ph_ns = str(row.get("phonemes") or "").replace(" ", "")
                uth = str(row.get("uthmani") or "")
                if not ph_ns or not uth:
                    continue
                if estimate_logit_frames(dur) < min_ctc_frames(ph_ns) + 3:
                    continue
                bkt, sub = classify_segment(sk, uth, ph_ns, occ_by_seg.get(sk, {}))
                if bkt is None:
                    continue
                out_list.append(
                    {
                        "segment_key": list(sk),
                        "rfilename": rf,
                        "parquet_file": rf,
                        "row_group_idx": rg_idx,
                        "row_in_rg": row_i,
                        "moshaf_id": mid,
                        "reader_id": rid,
                        "role": role,
                        "segment_index": str(row["segment_index"]),
                        "duration": dur,
                        "match_ratio": mr,
                        "uthmani": uth,
                        "phonemes_nospace": ph_ns,
                        "ayahs": sorted(ay_set),
                        "bucket": bkt,
                        "subtype": sub,
                    }
                )
            return out_list, st["bytes_transferred"]

        with open(catalog_path, "a", encoding="utf-8") as f_cat:
            with ThreadPoolExecutor(max_workers=4) as pool:
                for idx_s, (recs, nbytes) in enumerate(pool.map(_scan_one, remaining_shards), start=1):
                    scanned_meta_bytes += nbytes
                    for obj in recs:
                        f_cat.write(json.dumps(obj, ensure_ascii=False) + "\n")
                        obj_mem = dict(obj)
                        obj_mem["ayahs"] = set(obj["ayahs"])
                        obj_mem["segment_key"] = tuple(obj["segment_key"])
                        catalog.append(obj_mem)
                    if idx_s % 15 == 0 or idx_s == len(remaining_shards):
                        print(
                            f"  scanned {idx_s}/{len(remaining_shards)} shards | total candidates={len(catalog)} | "
                            f"new_meta_mb={scanned_meta_bytes/1e6:.2f}",
                            flush=True,
                        )

    by_role = defaultdict(list)
    for c in catalog:
        by_role[c["role"]].append(c)

    print("[Phase 3] Available candidate counts by role & bucket:", flush=True)
    for role in ("train_replay", "nat_val", "nat_test"):
        print(f"  {role}: {dict(Counter(c['bucket'] for c in by_role[role]))}", flush=True)

    # 4. Select strictly disjoint splits: nat_test first, then nat_val, then train_replay!
    # Allow tiny surplus buffer per bucket (cap canonical_ikhfa_shafawi train buffer at available max <= 672)
    nat_test_targets_buf = {k: int(v + max(2, round(0.03 * v))) for k, v in NAT_TEST_TARGETS.items()}
    sel_test_buf, test_ay = pick_split_candidates(by_role["nat_test"], nat_test_targets_buf, all_s4_proto_ayahs, seed=42)
    sel_val_buf, val_ay = pick_split_candidates(by_role["nat_val"], {k: v + 2 for k, v in NAT_VAL_TARGETS.items()}, all_s4_proto_ayahs | test_ay, seed=43)
    train_buf_targets = {k: (672 if k == "canonical_ikhfa_shafawi" else int(v + max(5, round(0.03 * v)))) for k, v in TRAIN_TARGETS.items()}
    sel_train_buf, train_ay = pick_split_candidates(by_role["train_replay"], train_buf_targets, all_s4_proto_ayahs | test_ay | val_ay, seed=44)

    for tag, sel, tgt in [("nat_test", sel_test_buf, NAT_TEST_TARGETS), ("nat_val", sel_val_buf, NAT_VAL_TARGETS), ("train_replay", sel_train_buf, TRAIN_TARGETS)]:
        cnt = Counter(c["bucket"] for c in sel)
        print(f"  Selected buffer [{tag}]: {dict(cnt)}", flush=True)
        for bkt, req in tgt.items():
            assert cnt[bkt] >= req, f"Insufficient candidates in {tag}/{bkt}: {cnt[bkt]} < {req}"

    # 5. Coalesced Row-Group Audio + Authoritative Sifat Download & Verification
    tokenizer = MultiLevelTokenizer(str(MODEL_SNAPSHOT))
    all_selected_buf = (
        [("test", NAT_TEST_TARGETS, CACHE_DIR / "test_audio", sel_test_buf)]
        + [("val", NAT_VAL_TARGETS, CACHE_DIR / "val_audio", sel_val_buf)]
        + [("train", TRAIN_TARGETS, CACHE_DIR / "train_audio", sel_train_buf)]
    )

    # Fetch ALL buffered items inside the clustered RGs (keeps surplus buffer if rare rows fail verification!)
    items_to_fetch = []
    for role_tag, _, audio_dir, buf in all_selected_buf:
        for item in buf:
            wav_name = f"{role_tag}_{item['moshaf_id']}_{item['segment_index']}_rg{item['row_group_idx']}_r{item['row_in_rg']}.wav".replace("/", "_")
            wav_path = audio_dir / wav_name
            item["role_tag"] = role_tag
            item["wav_path"] = str(wav_path)
            items_to_fetch.append(item)

    targets_cache_path = CACHE_DIR / "replay_targets.jsonl"
    existing_targets: dict[str, dict] = {}
    if targets_cache_path.exists():
        with open(targets_cache_path, encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                if Path(obj["audio_path"]).exists() and Path(obj["audio_path"]).stat().st_size > 1000:
                    existing_targets[obj["replay_id"]] = obj

    rg_groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for item in items_to_fetch:
        rid_key = f"{item['role_tag']}|{item['moshaf_id']}|{item['segment_index']}|rg{item['row_group_idx']}_r{item['row_in_rg']}"
        item["replay_id"] = rid_key
        if rid_key not in existing_targets or not Path(item["wav_path"]).exists():
            rg_groups[(item["parquet_file"], item["row_group_idx"])].append(item)

    n_uncached = sum(len(v) for v in rg_groups.values())
    print(f"[Phase 3] Fetching {len(rg_groups)} clustered unique row groups ({n_uncached} uncached WAVs)...", flush=True)
    audio_bytes_dl = 0

    def _download_rg(key_and_items):
        (rfile, rg_idx), grp_items = key_and_items
        row_idxs = sorted({it["row_in_rg"] for it in grp_items})
        rows_map, st = hpio.fetch_rows_with_audio_from_rg(rfile, rg_idx, row_idxs, extra_columns=["phonemes", "sifat", "uthmani"])
        return grp_items, rows_map, st["bytes_transferred"]

    batch_items = list(rg_groups.items())
    import time as _time
    t_dl0 = _time.perf_counter()

    def _download_rg_safe(key_and_items):
        (rfile, rg_idx), grp_items = key_and_items
        for attempt in range(3):
            try:
                return _download_rg(((rfile, rg_idx), grp_items))
            except Exception as exc:
                if attempt == 2:
                    print(f"  [WARN] Failed RG {rfile}#{rg_idx}: {exc}", flush=True)
                    return grp_items, {}, 0
                _time.sleep(2.0 * (attempt + 1))

    with open(targets_cache_path, "a", encoding="utf-8") as f_out:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_download_rg_safe, bi) for bi in batch_items]
            for done_i, fut in enumerate(as_completed(futs), start=1):
                grp_items, rows_map, nbytes = fut.result()
                audio_bytes_dl += nbytes
                for it in grp_items:
                    row = rows_map.get(it["row_in_rg"])
                    if not row:
                        continue
                    ab = row["audio_bytes"]
                    if ab is None:
                        continue
                    wave, sr = sf.read(io.BytesIO(ab), dtype="float32")
                    if wave.ndim == 2:
                        wave = wave.mean(axis=1)
                    if sr != 16000:
                        continue
                    ph_ns = str(row["phonemes"]).replace(" ", "")
                    sifat_list = [dict(s) for s in row["sifat"]]
                    chunks = chunck_phonemes(ph_ns)
                    if len(chunks) != len(sifat_list) or "".join(s["phonemes"] for s in sifat_list) != ph_ns:
                        continue
                    tok_out = tokenizer.tokenize(ph_ns, sifat_list, to_dict=True)
                    level_ids = {lvl: [int(x) for x in tok_out["input_ids"][lvl][0]] for lvl in tokenizer.levels}
                    dur = len(wave) / 16000.0
                    t_logit = estimate_logit_frames(dur)
                    if any(min_ctc_frames(ids) > t_logit for ids in level_ids.values()):
                        continue
                    sf.write(it["wav_path"], np.clip(wave, -1.0, 1.0), 16000, subtype="PCM_16")
                    rec_tgt = {
                        "replay_id": it["replay_id"],
                        "role_tag": it["role_tag"],
                        "bucket": it["bucket"],
                        "subtype": it["subtype"],
                        "audio_path": it["wav_path"],
                        "duration": round(dur, 4),
                        "moshaf_id": it["moshaf_id"],
                        "reader_id": it["reader_id"],
                        "parquet_file": it["parquet_file"],
                        "row_group_idx": it["row_group_idx"],
                        "row_in_rg": it["row_in_rg"],
                        "ayahs": sorted(it["ayahs"]),
                        "uthmani_text": str(row["uthmani"]),
                        "target_phonemes": ph_ns,
                        "target_sifat": sifat_list,
                        "level_token_ids": level_ids,
                    }
                    f_out.write(json.dumps(rec_tgt, ensure_ascii=False) + "\n")
                    existing_targets[it["replay_id"]] = rec_tgt
                f_out.flush()
                if done_i % 5 == 0 or done_i == len(batch_items):
                    dt = max(1e-3, _time.perf_counter() - t_dl0)
                    print(
                        f"  RG {done_i}/{len(batch_items)} cached | dl_mb={audio_bytes_dl/1e6:.1f} "
                        f"| elapsed={dt:.0f}s ({(audio_bytes_dl/1e6)/dt:.1f} MB/s)",
                        flush=True,
                    )

    # Trim verified cached items AFTER verification to EXACT target counts per bucket!
    final_by_role = defaultdict(list)
    for role_tag, tgt_map, _, buf in all_selected_buf:
        kept_cnt = Counter()
        for it in buf:
            b = it["bucket"]
            if kept_cnt[b] >= tgt_map[b]:
                continue
            rec = existing_targets.get(it["replay_id"])
            if rec is not None and Path(rec["audio_path"]).exists():
                final_by_role[role_tag].append(rec)
                kept_cnt[b] += 1
        for bkt, req in tgt_map.items():
            assert kept_cnt[bkt] == req, f"Count mismatch for {role_tag}/{bkt}: got {kept_cnt[bkt]}, expected {req}"

    # Hard anti-leakage assertions across all 3 sets and Stage 4/3
    ay_sets = {
        rt: {a for r in final_by_role[rt] for a in r["ayahs"]}
        for rt in ("train", "val", "test")
    }
    rec_sets = {rt: {r["reader_id"] for r in final_by_role[rt]} for rt in ("train", "val", "test")}
    assert ay_sets["train"].isdisjoint(all_s4_proto_ayahs), "Train replay overlaps Stage 4/3 Ayahs!"
    assert ay_sets["val"].isdisjoint(all_s4_proto_ayahs), "Nat val overlaps Stage 4/3 Ayahs!"
    assert ay_sets["test"].isdisjoint(all_s4_proto_ayahs), "Nat eval overlaps Stage 4/3 Ayahs!"
    assert ay_sets["train"].isdisjoint(ay_sets["val"] | ay_sets["test"]), "Train replay overlaps nat val/eval Ayahs!"
    assert ay_sets["val"].isdisjoint(ay_sets["test"]), "Nat val overlaps nat eval Ayahs!"
    assert rec_sets["train"].isdisjoint(VAL_RECITERS | TEST_RECITERS), "Train replay uses held-out eval reciters!"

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
            for r in final_by_role[rt]
        ]
        with open(META_DIR / fname, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=manifest_cols)
            w.writeheader()
            w.writerows(rows_out)

    p3_summary = {
        "scanned_shards": len(shards_to_scan),
        "metadata_bytes_transferred": scanned_meta_bytes,
        "audio_row_groups_fetched": len(rg_groups),
        "audio_bytes_transferred": audio_bytes_dl,
        "total_transfer_mb": round((scanned_meta_bytes + audio_bytes_dl) / 1e6, 2),
        "counts": {rt: len(final_by_role[rt]) for rt in ("train", "val", "test")},
        "buckets": {rt: dict(Counter(r["bucket"] for r in final_by_role[rt])) for rt in ("train", "val", "test")},
        "subtypes": {rt: dict(Counter(r["subtype"] for r in final_by_role[rt])) for rt in ("train", "val", "test")},
        "reciters": {rt: sorted(rec_sets[rt]) for rt in ("train", "val", "test")},
        "leakage_assertions_passed": True,
    }
    (LOG_DIR / "phase3_replay_summary.json").write_text(json.dumps(p3_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Phase 3 COMPLETE] train_replay={len(final_by_role['train'])}, nat_val={len(final_by_role['val'])}, nat_test={len(final_by_role['test'])}, transfer={p3_summary['total_transfer_mb']} MB", flush=True)


if __name__ == "__main__":
    main()
