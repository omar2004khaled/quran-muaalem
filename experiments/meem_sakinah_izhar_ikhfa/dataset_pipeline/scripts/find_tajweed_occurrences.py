"""Stage 2: Scan all 211 shards (non-audio columns only) for Izhar/Ikhfa Shafawi.

Reads ONLY text/metadata columns via coalesced HTTP Range requests (~105 MB total
instead of 97.34 GB), cross-verifies every Uthmani Meem Sakinah occurrence
against the ground-truth `phonemes` column, excludes Idgham Shafawi / Iqlab /
Waqf-end Meem, records exact Parquet coordinates `(parquet_file, row_group_idx,
row_in_rg)` and `phoneme_idx`, and updates `readers.json` and `dataset_summary.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from quran_transcript import Aya

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hf_parquet_io import read_parquet_columns_remote

BASE_DIR = Path(r"E:\Muaalem_Tajweed_Dataset")
META_DIR = BASE_DIR / "dataset_metadata"
SCANS_DIR = META_DIR / "moshaf_scans"
LOG_DIR = BASE_DIR / "logs"

SUKOON = {"\u0652", "\u06e1"}
HARAKAT = {"\u064e", "\u064f", "\u0650", "\u0651", "\u064b", "\u064c", "\u064d", "\u0670", "\u0653"}
TANWEEN = {"\u064b", "\u064c", "\u064d"}
VOWEL_NAMES = {"\u064e": "fatha", "\u064f": "damma", "\u0650": "kasra"}
ARABIC_LETTERS = set("ابتثجحخدذرزسشصضطظعغفقكلمنهويءأإؤئآىةٱ")
LABIAL_NEXT = {"و", "ف"}

READ_COLS = [
    "segment_index",
    "moshaf_id",
    "reciter_id",
    "reciter_english_name",
    "duration_seconds",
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

CSV_COLUMNS = [
    "occurrence_id",
    "rule",
    "moshaf_id",
    "reciter_id",
    "reciter_english_name",
    "meem_mokhfah",
    "recitation_speed",
    "parquet_file",
    "row_group_idx",
    "row_in_rg",
    "segment_index",
    "sura_idx",
    "aya_idx",
    "end_sura_idx",
    "end_aya_idx",
    "duration_seconds",
    "match_ratio",
    "is_clean_segment",
    "is_single_ayah",
    "is_full_ayah",
    "segment_word_count",
    "word_idx",
    "word_uthmani",
    "prev_word_uthmani",
    "next_word_uthmani",
    "prev_vowel",
    "next_letter",
    "is_labial_next",
    "uthmani_meem_pos",
    "phoneme_idx",
    "phoneme_span_len",
    "phoneme_token",
    "phoneme_verified",
    "uthmani_text",
    "phonemes_nospace",
]


def setup_logging() -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / "find_tajweed_occurrences.log"
    logger = logging.getLogger("find_tajweed_occurrences")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def build_full_ayah_lookup() -> dict[tuple[int, int], str]:
    """Load canonical Uthmani text for all 6,236 Quranic Ayahs."""
    lookup: dict[tuple[int, int], str] = {}
    aya = Aya(1, 1)
    while True:
        info = aya.get()
        lookup[(int(info.sura_idx), int(info.aya_idx))] = info.uthmani.strip()
        if info.sura_idx == 114 and info.aya_idx == 6:
            break
        aya = aya.step(1)
    return lookup


def next_arabic_letter_after_tanween(uth: str, tanween_pos: int) -> tuple[int, str | None]:
    """Find next Arabic letter after tanween, skipping silent Fatha-tanween seat ا/ى."""
    n = len(uth)
    j = tanween_pos + 1
    # Skip non-letter marks/spaces first; if Fatha tanween has immediate silent ا or ى, skip it.
    while j < n and uth[j] not in ARABIC_LETTERS:
        j += 1
    if (
        uth[tanween_pos] == "\u064b"
        and j < n
        and uth[j] in ("ا", "ى")
        and (j + 1 >= n or (uth[j + 1] not in HARAKAT and uth[j + 1] not in SUKOON))
    ):
        j += 1
        while j < n and uth[j] not in ARABIC_LETTERS:
            j += 1
    if j >= n:
        return j, None
    return j, uth[j]


def extract_m_events(uth: str, meem_mode: str) -> list[dict]:
    """Walk Uthmani text left-to-right and emit all phoneme m/۾-producing events."""
    events: list[dict] = []
    n = len(uth)
    i = 0
    while i < n:
        ch = uth[i]
        if ch == "م":
            nxt = uth[i + 1] if i + 1 < n else ""
            if nxt == "\u0651":
                tok = "م" if i == 0 else "مممم"
                events.append({"tag": "shaddah_m", "tok": tok, "pos": i, "next_letter": None})
                i += 2
                continue
            if nxt in HARAKAT:
                if nxt == "\u0653":
                    if i >= 2 and uth[i - 2 : i] == "ل\u0653":
                        events.append({"tag": "muqattaat_m1", "tok": "مممم", "pos": i, "next_letter": None})
                    else:
                        events.append({"tag": "muqattaat_m1", "tok": "م", "pos": i, "next_letter": None})
                    events.append({"tag": "muqattaat_m2", "tok": "م", "pos": i, "next_letter": None})
                else:
                    events.append({"tag": "voweled_m", "tok": "م", "pos": i, "next_letter": None})
                i += 1
                continue

            j = i + (2 if nxt in SUKOON else 1)
            while j < n and uth[j] not in ARABIC_LETTERS:
                j += 1
            if j >= n:
                events.append({"tag": "waqf_end_meem", "tok": "م", "pos": i, "next_letter": None})
            else:
                nl = uth[j]
                if nl == "ب":
                    tok = "۾۾۾" if meem_mode == "ikhfaa" else "ممم"
                    events.append({"tag": "ikhfa_shafawi", "tok": tok, "pos": i, "next_letter": nl})
                elif nl == "م":
                    events.append({"tag": "idgham_shafawi", "tok": "مممم", "pos": i, "next_letter": nl})
                    i = j + (2 if (j + 1 < n and uth[j + 1] == "\u0651") else 1)
                    continue
                else:
                    events.append({"tag": "izhar_shafawi", "tok": "م", "pos": i, "next_letter": nl})
            i += 1
            continue

        if ch == "ن":
            nxt = uth[i + 1] if i + 1 < n else ""
            if nxt not in HARAKAT:
                j = i + (2 if nxt in SUKOON else 1)
                while j < n and uth[j] not in ARABIC_LETTERS:
                    j += 1
                if j < n and uth[j] == "ب":
                    tok = "۾۾۾" if meem_mode == "ikhfaa" else "ممم"
                    events.append({"tag": "iqlab", "tok": tok, "pos": i, "next_letter": "ب"})
                elif j < n and uth[j] == "م":
                    events.append({"tag": "idgham_noon_m", "tok": "مممم", "pos": i, "next_letter": "م"})
                    i = j + (2 if (j + 1 < n and uth[j + 1] == "\u0651") else 1)
                    continue
        elif ch in TANWEEN:
            j, nl = next_arabic_letter_after_tanween(uth, i)
            if nl == "ب":
                tok = "۾۾۾" if meem_mode == "ikhfaa" else "ممم"
                events.append({"tag": "iqlab", "tok": tok, "pos": i, "next_letter": "ب"})
            elif nl == "م":
                events.append({"tag": "idgham_tanween_m", "tok": "مممم", "pos": i, "next_letter": "م"})
                i = j + (2 if (j + 1 < n and uth[j + 1] == "\u0651") else 1)
                continue
        i += 1
    return events


def tokenize_words_with_spans(uth: str) -> list[tuple[int, int, str]]:
    """Return [(start_char, end_char, word), ...] for whitespace tokens in Uthmani text."""
    return [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"\S+", uth)]


def find_word_context(word_spans: list[tuple[int, int, str]], pos: int) -> tuple[int, str, str, str]:
    """Return (word_idx, word, prev_word, next_word) for Uthmani character offset."""
    for idx, (s, e, w) in enumerate(word_spans):
        if s <= pos < e:
            prev_w = word_spans[idx - 1][2] if idx > 0 else ""
            next_w = word_spans[idx + 1][2] if idx + 1 < len(word_spans) else ""
            return idx, w, prev_w, next_w
    return -1, "", "", ""


def infer_prev_vowel(uth: str, pos: int) -> str:
    """Return vowel name immediately preceding Uthmani Meem."""
    k = pos - 1
    while k >= 0 and uth[k] == "\u0640":
        k -= 1
    if k >= 0 and uth[k] in VOWEL_NAMES:
        return VOWEL_NAMES[uth[k]]
    return "other"


def verify_and_locate_phonemes(events: list[dict], ph_ns: str) -> bool:
    """Attach exact `phoneme_idx` to each event if the full m/۾ signature matches."""
    actual_positions = [(idx, ch) for idx, ch in enumerate(ph_ns) if ch in ("م", "۾")]
    actual_sig = "".join(ch for _, ch in actual_positions)
    exp_sig = "".join(ev["tok"] for ev in events)
    if actual_sig != exp_sig:
        for ev in events:
            ev["phoneme_idx"] = -1
            ev["phoneme_verified"] = False
        return False

    cursor = 0
    for ev in events:
        tok = ev["tok"]
        p_idx = actual_positions[cursor][0]
        if ph_ns[p_idx : p_idx + len(tok)] == tok:
            ev["phoneme_idx"] = p_idx
            ev["phoneme_verified"] = True
        else:
            ev["phoneme_idx"] = -1
            ev["phoneme_verified"] = False
        cursor += len(tok)
    return all(ev["phoneme_verified"] for ev in events)


def run_sanity_check(logger: logging.Logger) -> None:
    """Verify Uthmani->phoneme alignment on shard 0 of moshaf_0.0 (ikhfaa) and moshaf_6.0 (meem)."""
    for rfile, mode in [
        ("moshaf_0.0/train-00000-of-00007.parquet", "ikhfaa"),
        ("moshaf_6.0/train-00000-of-00010.parquet", "meem"),
    ]:
        tbl, st = read_parquet_columns_remote(rfile, READ_COLS, max_workers=4)
        rows = tbl.to_pylist()
        quran_rows = 0
        matched_rows = 0
        izhar_total = izhar_ver = ikhfa_total = ikhfa_ver = 0
        sample_mismatches = []
        for r in rows:
            if not r["has_quran"]:
                continue
            quran_rows += 1
            uth = r["uthmani"] or ""
            ph_ns = (r["phonemes"] or "").replace(" ", "")
            ev = extract_m_events(uth, mode)
            ok = verify_and_locate_phonemes(ev, ph_ns)
            if ok:
                matched_rows += 1
            elif len(sample_mismatches) < 5:
                sample_mismatches.append((r["segment_index"], uth[:80]))
            for e in ev:
                if e["tag"] == "izhar_shafawi":
                    izhar_total += 1
                    izhar_ver += int(e["phoneme_verified"])
                elif e["tag"] == "ikhfa_shafawi":
                    ikhfa_total += 1
                    ikhfa_ver += int(e["phoneme_verified"])
        logger.info(
            "SANITY %s (mode=%s): rows=%d exact=%d (%.2f%%) | Izhar %d/%d | Ikhfa %d/%d | bytes=%d",
            rfile,
            mode,
            quran_rows,
            matched_rows,
            100.0 * matched_rows / max(1, quran_rows),
            izhar_ver,
            izhar_total,
            ikhfa_ver,
            ikhfa_total,
            st["bytes_transferred"],
        )
        if sample_mismatches:
            logger.info("  Sample mismatches: %s", sample_mismatches)


def scan_shard(args: tuple[str, dict, dict[tuple[int, int], str]]) -> tuple[list[dict], dict]:
    """Scan a single Parquet shard and return occurrence records plus aggregate counters."""
    rfilename, moshaf_meta, full_ayahs = args
    tbl, st = read_parquet_columns_remote(rfilename, READ_COLS, max_workers=3, add_rg_coords=True)
    rows = tbl.to_pylist()
    mode = moshaf_meta["meem_mokhfah"]
    speed = moshaf_meta.get("recitation_speed") or ""
    mid = moshaf_meta["moshaf_id"]

    records: list[dict] = []
    stats = {
        "rfilename": rfilename,
        "bytes_transferred": st["bytes_transferred"],
        "file_size_bytes": st["file_size_bytes"],
        "total_segments": len(rows),
        "quran_segments": 0,
        "clean_segments": 0,
        "row_exact_phoneme_match": 0,
        "izhar_total": 0,
        "izhar_clean_verified": 0,
        "izhar_full_ayah": 0,
        "izhar_before_waw_fa": 0,
        "ikhfa_total": 0,
        "ikhfa_clean_verified": 0,
        "excluded_idgham_shafawi": 0,
        "excluded_iqlab": 0,
        "excluded_waqf_end_meem": 0,
        "izhar_prev_vowel": Counter(),
        "ikhfa_prev_vowel": Counter(),
        "izhar_next_letter": Counter(),
        "surahs": set(),
        "ayahs": set(),
    }

    for r in rows:
        has_quran = bool(r["has_quran"])
        if not has_quran:
            continue
        stats["quran_segments"] += 1
        uth = r["uthmani"] or ""
        ph_ns = (r["phonemes"] or "").replace(" ", "")
        mr = float(r["match_ratio"]) if r["match_ratio"] is not None else 0.0
        dur = float(r["duration_seconds"]) if r["duration_seconds"] is not None else 0.0
        is_clean = bool(
            has_quran
            and mr >= 0.99
            and not r["has_istiaatha"]
            and not r["has_bismillah"]
            and not r["has_sadaka"]
            and dur >= 0.5
            and bool(ph_ns)
        )
        if is_clean:
            stats["clean_segments"] += 1

        ss = r["start_span"]
        es = r["end_span"]
        sura_idx = int(ss["sura_idx"]) if ss else -1
        aya_idx = int(ss["aya_idx"]) if ss else -1
        end_sura_idx = int(es["sura_idx"]) if es else -1
        end_aya_idx = int(es["aya_idx"]) if es else -1
        if sura_idx > 0:
            stats["surahs"].add(sura_idx)
        if sura_idx > 0 and aya_idx > 0:
            stats["ayahs"].add(f"{sura_idx}:{aya_idx}")

        is_single_ayah = bool(ss and es and sura_idx == end_sura_idx and aya_idx == end_aya_idx and sura_idx > 0)
        is_full_ayah = bool(is_single_ayah and uth.strip() == full_ayahs.get((sura_idx, aya_idx), ""))

        events = extract_m_events(uth, mode)
        row_ok = verify_and_locate_phonemes(events, ph_ns)
        if row_ok:
            stats["row_exact_phoneme_match"] += 1

        word_spans = tokenize_words_with_spans(uth)
        seg_word_count = len(word_spans)
        seg_idx = str(r["segment_index"])

        occ_counter = 0
        for ev in events:
            tag = ev["tag"]
            if tag == "idgham_shafawi":
                stats["excluded_idgham_shafawi"] += 1
                continue
            if tag == "iqlab":
                stats["excluded_iqlab"] += 1
                continue
            if tag == "waqf_end_meem":
                stats["excluded_waqf_end_meem"] += 1
                continue
            if tag not in ("izhar_shafawi", "ikhfa_shafawi"):
                continue

            pos = int(ev["pos"])
            nl = ev["next_letter"] or ""
            pv = infer_prev_vowel(uth, pos)
            ph_ver = bool(ev["phoneme_verified"])
            w_idx, w_uth, prev_w, next_w = find_word_context(word_spans, pos)
            labial_next = nl in LABIAL_NEXT

            if tag == "izhar_shafawi":
                stats["izhar_total"] += 1
                if is_clean and ph_ver:
                    stats["izhar_clean_verified"] += 1
                    stats["izhar_prev_vowel"][pv] += 1
                    stats["izhar_next_letter"][nl] += 1
                    if is_full_ayah:
                        stats["izhar_full_ayah"] += 1
                    if labial_next:
                        stats["izhar_before_waw_fa"] += 1
            else:
                stats["ikhfa_total"] += 1
                if is_clean and ph_ver:
                    stats["ikhfa_clean_verified"] += 1
                    stats["ikhfa_prev_vowel"][pv] += 1

            occ_id = f"{mid}_{seg_idx}_u{pos}_o{occ_counter}"
            occ_counter += 1
            records.append(
                {
                    "occurrence_id": occ_id,
                    "rule": tag,
                    "moshaf_id": mid,
                    "reciter_id": int(r["reciter_id"]),
                    "reciter_english_name": r["reciter_english_name"],
                    "meem_mokhfah": mode,
                    "recitation_speed": speed,
                    "parquet_file": rfilename,
                    "row_group_idx": int(r["row_group_idx"]),
                    "row_in_rg": int(r["row_in_rg"]),
                    "segment_index": seg_idx,
                    "sura_idx": sura_idx,
                    "aya_idx": aya_idx,
                    "end_sura_idx": end_sura_idx,
                    "end_aya_idx": end_aya_idx,
                    "duration_seconds": round(dur, 4),
                    "match_ratio": round(mr, 5),
                    "is_clean_segment": is_clean,
                    "is_single_ayah": is_single_ayah,
                    "is_full_ayah": is_full_ayah,
                    "segment_word_count": seg_word_count,
                    "word_idx": w_idx,
                    "word_uthmani": w_uth,
                    "prev_word_uthmani": prev_w,
                    "next_word_uthmani": next_w,
                    "prev_vowel": pv,
                    "next_letter": nl,
                    "is_labial_next": labial_next,
                    "uthmani_meem_pos": pos,
                    "phoneme_idx": int(ev["phoneme_idx"]),
                    "phoneme_span_len": len(ev["tok"]),
                    "phoneme_token": ev["tok"],
                    "phoneme_verified": ph_ver,
                    "uthmani_text": uth,
                    "phonemes_nospace": ph_ns,
                }
            )
    return records, stats


def merge_moshaf_stats(shard_stats: list[dict]) -> dict:
    """Aggregate per-shard scan statistics for one moshaf."""
    surahs = set()
    ayahs = set()
    iz_pv = Counter()
    ik_pv = Counter()
    iz_nl = Counter()
    out = {
        "num_shards": len(shard_stats),
        "bytes_transferred": 0,
        "file_size_bytes": 0,
        "total_segments": 0,
        "quran_segments": 0,
        "clean_segments": 0,
        "row_exact_phoneme_match": 0,
        "izhar_total": 0,
        "izhar_clean_verified": 0,
        "izhar_full_ayah": 0,
        "izhar_before_waw_fa": 0,
        "ikhfa_total": 0,
        "ikhfa_clean_verified": 0,
        "excluded_idgham_shafawi": 0,
        "excluded_iqlab": 0,
        "excluded_waqf_end_meem": 0,
    }
    for st in shard_stats:
        for k in (
            "bytes_transferred",
            "file_size_bytes",
            "total_segments",
            "quran_segments",
            "clean_segments",
            "row_exact_phoneme_match",
            "izhar_total",
            "izhar_clean_verified",
            "izhar_full_ayah",
            "izhar_before_waw_fa",
            "ikhfa_total",
            "ikhfa_clean_verified",
            "excluded_idgham_shafawi",
            "excluded_iqlab",
            "excluded_waqf_end_meem",
        ):
            out[k] += int(st[k])
        surahs.update(st["surahs"])
        ayahs.update(st["ayahs"])
        iz_pv.update(st["izhar_prev_vowel"])
        ik_pv.update(st["ikhfa_prev_vowel"])
        iz_nl.update(st["izhar_next_letter"])

    out["surahs_available"] = len(surahs)
    out["ayahs_available"] = len(ayahs)
    out["row_phoneme_verify_pct"] = round(
        100.0 * out["row_exact_phoneme_match"] / max(1, out["quran_segments"]), 2
    )
    out["izhar_by_prev_vowel"] = dict(iz_pv)
    out["ikhfa_by_prev_vowel"] = dict(ik_pv)
    out["izhar_next_letter_top15"] = dict(iz_nl.most_common(15))
    out["izhar_next_letter_all"] = dict(iz_nl)
    out["same_moshaf_pairable_damma"] = min(iz_pv.get("damma", 0), ik_pv.get("damma", 0))
    out["same_moshaf_pairable_kasra"] = min(iz_pv.get("kasra", 0), ik_pv.get("kasra", 0))
    out["same_moshaf_pairable_fatha"] = min(iz_pv.get("fatha", 0), ik_pv.get("fatha", 0))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Find Izhar/Ikhfa Shafawi occurrences.")
    parser.add_argument("--sanity-check", action="store_true", help="Check shard 0 of moshaf_0.0 & 6.0 only.")
    parser.add_argument("--force", action="store_true", help="Re-scan moshafs even if checkpoint exists.")
    parser.add_argument("--shard-workers", type=int, default=3, help="Concurrent shards per moshaf.")
    args = parser.parse_args()

    logger = setup_logging()
    SCANS_DIR.mkdir(parents=True, exist_ok=True)

    if args.sanity_check:
        run_sanity_check(logger)
        return

    readers_doc = json.loads((META_DIR / "readers.json").read_text(encoding="utf-8"))
    summary_doc = json.loads((META_DIR / "dataset_summary.json").read_text(encoding="utf-8"))
    moshafs_map: dict[str, dict] = readers_doc["moshafs"]
    full_ayahs = build_full_ayah_lookup()
    logger.info("Loaded %d canonical Quran Ayahs for exact full-Ayah matching.", len(full_ayahs))

    t_start = time.time()
    moshaf_ids = sorted(moshafs_map.keys(), key=lambda x: [int(p) for p in x.split(".")])

    for mid in moshaf_ids:
        m_meta = moshafs_map[mid]
        csv_ckpt = SCANS_DIR / f"moshaf_{mid}.csv"
        json_ckpt = SCANS_DIR / f"moshaf_{mid}_summary.json"
        if not args.force and csv_ckpt.exists() and json_ckpt.exists():
            logger.info("Skipping moshaf_%s (checkpoint exists)", mid)
            continue

        t0 = time.time()
        shards = m_meta["shard_files"]
        logger.info(
            "Scanning moshaf_%s (%s, mode=%s, %d shards)...",
            mid,
            m_meta["reciter_english_name"],
            m_meta["meem_mokhfah"],
            len(shards),
        )
        tasks = [(rf, m_meta, full_ayahs) for rf in shards]
        if args.shard_workers > 1 and len(tasks) > 1:
            with ThreadPoolExecutor(max_workers=args.shard_workers) as pool:
                shard_results = list(pool.map(scan_shard, tasks))
        else:
            shard_results = [scan_shard(t) for t in tasks]

        all_recs = []
        shard_stats = []
        for recs, st in shard_results:
            all_recs.extend(recs)
            shard_stats.append(st)

        m_summary = merge_moshaf_stats(shard_stats)
        m_summary["moshaf_id"] = mid
        m_summary["reciter_id"] = m_meta["reciter_id"]
        m_summary["reciter_english_name"] = m_meta["reciter_english_name"]
        m_summary["meem_mokhfah"] = m_meta["meem_mokhfah"]

        tmp_csv = csv_ckpt.with_suffix(".csv.tmp")
        with open(tmp_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(all_recs)
        tmp_csv.replace(csv_ckpt)

        json_ckpt.write_text(json.dumps(m_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info(
            "  Done moshaf_%s in %.1fs | transfer=%.2f MB | Izhar=%d (clean_ver=%d) | Ikhfa=%d (clean_ver=%d) | verify=%.2f%%",
            mid,
            time.time() - t0,
            m_summary["bytes_transferred"] / 1e6,
            m_summary["izhar_total"],
            m_summary["izhar_clean_verified"],
            m_summary["ikhfa_total"],
            m_summary["ikhfa_clean_verified"],
            m_summary["row_phoneme_verify_pct"],
        )

    # Combine all checkpoints into tajweed_occurrences.csv and update readers.json & dataset_summary.json
    master_csv = META_DIR / "tajweed_occurrences.csv"
    tmp_master = master_csv.with_suffix(".csv.tmp")
    total_written = 0
    moshaf_summaries: dict[str, dict] = {}

    with open(tmp_master, "w", encoding="utf-8", newline="") as out_f:
        writer = None
        for mid in moshaf_ids:
            m_sum = json.loads((SCANS_DIR / f"moshaf_{mid}_summary.json").read_text(encoding="utf-8"))
            moshaf_summaries[mid] = m_sum
            with open(SCANS_DIR / f"moshaf_{mid}.csv", "r", encoding="utf-8", newline="") as in_f:
                reader = csv.reader(in_f)
                header = next(reader)
                if writer is None:
                    writer = csv.writer(out_f)
                    writer.writerow(header)
                for row in reader:
                    writer.writerow(row)
                    total_written += 1
    tmp_master.replace(master_csv)

    # Update readers.json with Stage 2 stats per moshaf & per reader
    for mid, m_sum in moshaf_summaries.items():
        moshafs_map[mid]["stage2_stats"] = m_sum

    for rid_str, r_obj in readers_doc["readers"].items():
        r_mids = r_obj["moshaf_ids"]
        r_obj["moshafs"] = [moshafs_map[mid] for mid in r_mids if mid in moshafs_map]
        r_obj["stage2_totals"] = {
            "total_segments": sum(moshafs_map[m]["stage2_stats"]["total_segments"] for m in r_mids),
            "clean_segments": sum(moshafs_map[m]["stage2_stats"]["clean_segments"] for m in r_mids),
            "izhar_clean_verified": sum(moshafs_map[m]["stage2_stats"]["izhar_clean_verified"] for m in r_mids),
            "izhar_full_ayah": sum(moshafs_map[m]["stage2_stats"]["izhar_full_ayah"] for m in r_mids),
            "ikhfa_clean_verified": sum(moshafs_map[m]["stage2_stats"]["ikhfa_clean_verified"] for m in r_mids),
            "excluded_idgham_shafawi": sum(moshafs_map[m]["stage2_stats"]["excluded_idgham_shafawi"] for m in r_mids),
            "excluded_iqlab": sum(moshafs_map[m]["stage2_stats"]["excluded_iqlab"] for m in r_mids),
            "excluded_waqf_end_meem": sum(moshafs_map[m]["stage2_stats"]["excluded_waqf_end_meem"] for m in r_mids),
        }

    readers_doc["stage2_updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    (META_DIR / "readers.json").write_text(
        json.dumps(readers_doc, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Aggregate global summary (all + ikhfaa-mode vs meem-mode)
    def agg_subset(mids_subset: list[str]) -> dict:
        iz_pv = Counter()
        ik_pv = Counter()
        iz_nl = Counter()
        for m in mids_subset:
            ms = moshaf_summaries[m]
            iz_pv.update(ms["izhar_by_prev_vowel"])
            ik_pv.update(ms["ikhfa_by_prev_vowel"])
            iz_nl.update(ms["izhar_next_letter_all"])
        return {
            "num_moshafs": len(mids_subset),
            "total_segments": sum(moshaf_summaries[m]["total_segments"] for m in mids_subset),
            "quran_segments": sum(moshaf_summaries[m]["quran_segments"] for m in mids_subset),
            "clean_segments": sum(moshaf_summaries[m]["clean_segments"] for m in mids_subset),
            "row_exact_phoneme_match": sum(moshaf_summaries[m]["row_exact_phoneme_match"] for m in mids_subset),
            "izhar_total": sum(moshaf_summaries[m]["izhar_total"] for m in mids_subset),
            "izhar_clean_verified": sum(moshaf_summaries[m]["izhar_clean_verified"] for m in mids_subset),
            "izhar_full_ayah": sum(moshaf_summaries[m]["izhar_full_ayah"] for m in mids_subset),
            "izhar_before_waw_fa": sum(moshaf_summaries[m]["izhar_before_waw_fa"] for m in mids_subset),
            "ikhfa_total": sum(moshaf_summaries[m]["ikhfa_total"] for m in mids_subset),
            "ikhfa_clean_verified": sum(moshaf_summaries[m]["ikhfa_clean_verified"] for m in mids_subset),
            "excluded_idgham_shafawi": sum(moshaf_summaries[m]["excluded_idgham_shafawi"] for m in mids_subset),
            "excluded_iqlab": sum(moshaf_summaries[m]["excluded_iqlab"] for m in mids_subset),
            "excluded_waqf_end_meem": sum(moshaf_summaries[m]["excluded_waqf_end_meem"] for m in mids_subset),
            "izhar_by_prev_vowel": dict(iz_pv),
            "ikhfa_by_prev_vowel": dict(ik_pv),
            "izhar_next_letter_all": dict(iz_nl),
        }

    ikhfaa_mids = readers_doc["ikhfaa_mode_moshafs"]
    meem_mids = readers_doc["meem_mode_moshafs"]
    stage2_bytes = sum(ms["bytes_transferred"] for ms in moshaf_summaries.values())
    stage1_bytes = int(summary_doc.get("stage_1_bytes_transferred", 0))

    # Disk space estimate for 4,000 samples (16 kHz mono 16-bit PCM WAV = 32,000 B/s + header)
    # 20% word (~1.5s), 60% phrase (~4.5s), 20% ayah (~12.0s) -> weighted mean ~5.4s/sample (~173 KB/sample)
    # Plus unique source Ayah WAVs (~4,000 * ~10s = ~1.28 GB) + extracted donor/target segments (~0.25 GB) + unmodified holdout (~0.20 GB)
    est_synth_mb = round(4000 * 5.4 * 32000 / 1e6, 1)
    est_source_mb = round(4000 * 10.0 * 32000 / 1e6, 1)
    est_total_gb = round((est_synth_mb + est_source_mb + 450) / 1000, 2)

    all_agg = agg_subset(moshaf_ids)
    all_agg["row_phoneme_verify_pct"] = round(
        100.0 * all_agg["row_exact_phoneme_match"] / max(1, all_agg["quran_segments"]), 2
    )

    summary_doc.update(
        {
            "stage": "stage_2_candidate_discovery",
            "stage2_completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "stage2_elapsed_seconds": round(time.time() - t_start, 2),
            "stage_2_bytes_transferred": stage2_bytes,
            "stage_2_mb_transferred": round(stage2_bytes / 1e6, 3),
            "stages_1_and_2_total_mb": round((stage1_bytes + stage2_bytes) / 1e6, 3),
            "tajweed_occurrences_csv_rows": total_written,
            "tajweed_occurrences_csv_size_mb": round(master_csv.stat().st_size / 1e6, 2),
            "all_moshafs": all_agg,
            "ikhfaa_mode_moshafs_agg": agg_subset(ikhfaa_mids),
            "meem_mode_moshafs_agg": agg_subset(meem_mids),
            "disk_space_estimate_stage3_4": {
                "synthetic_4000_wavs_mb": est_synth_mb,
                "cached_original_source_wavs_mb": est_source_mb,
                "extracted_segments_and_holdout_mb": 450.0,
                "estimated_total_footprint_gb": est_total_gb,
                "free_space_e_gb": summary_doc["disk_e"]["free_gb"],
            },
        }
    )
    (META_DIR / "dataset_summary.json").write_text(
        json.dumps(summary_doc, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(
        "Stage 2 COMPLETE in %.1fs | rows=%d | verify=%.2f%% | stage2_transfer=%.2f MB (total S1+S2=%.2f MB vs 97.34 GB)",
        time.time() - t_start,
        total_written,
        all_agg["row_phoneme_verify_pct"],
        stage2_bytes / 1e6,
        (stage1_bytes + stage2_bytes) / 1e6,
    )


if __name__ == "__main__":
    main()
