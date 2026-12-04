"""Stage 1: Index all reciters and moshafs from metadata and repository structure."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(r"E:\Muaalem_Tajweed_Dataset")
META_DIR = BASE_DIR / "dataset_metadata"
LOG_DIR = BASE_DIR / "logs"


def setup_logging() -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / "identify_readers.log"
    logger = logging.getLogger("identify_readers")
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


def main() -> None:
    logger = setup_logging()
    reciters_rows = json.loads((META_DIR / "reciters_metadata.json").read_text(encoding="utf-8"))
    moshaf_rows = json.loads((META_DIR / "moshaf_metadata.json").read_text(encoding="utf-8"))
    repo_struct = json.loads((META_DIR / "repository_structure.json").read_text(encoding="utf-8"))

    folders = repo_struct.get("folders", {})
    moshaf_by_id: dict[str, dict] = {}
    for row in moshaf_rows:
        mid = str(row["id"])
        cfg = f"moshaf_{mid}"
        finfo = folders.get(cfg, {})
        moshaf_by_id[mid] = {
            "moshaf_id": mid,
            "config_name": cfg,
            "name": row.get("name"),
            "reciter_id": int(row["reciter_id"]),
            "reciter_arabic_name": row.get("reciter_arabic_name"),
            "reciter_english_name": row.get("reciter_english_name"),
            "rewaya": row.get("rewaya"),
            "recitation_speed": row.get("recitation_speed"),
            "meem_mokhfah": row.get("meem_mokhfah"),
            "is_complete": bool(row.get("is_complete")),
            "is_annotated": bool(row.get("is_annotated")),
            "num_recitations": int(row.get("num_recitations") or 0),
            "total_duration_minutes": round(float(row.get("total_duraion_minutes") or 0.0), 2),
            "segmented_by": row.get("segmented_by"),
            "publisher": row.get("publisher"),
            "num_shards": finfo.get("num_files", 0),
            "total_size_gib": finfo.get("total_size_gib", 0.0),
            "yaml_num_examples": finfo.get("yaml_num_examples"),
            "readme_hours": finfo.get("readme_hours"),
            "shard_files": [f["rfilename"] for f in finfo.get("files", [])],
        }

    readers_index = {}
    for r in sorted(reciters_rows, key=lambda x: int(x["id"])):
        rid = int(r["id"])
        mids = sorted(str(m) for m in (r.get("moshaf_set_ids") or []))
        moshafs = [moshaf_by_id[mid] for mid in mids if mid in moshaf_by_id]
        meem_modes = sorted({m["meem_mokhfah"] for m in moshafs if m.get("meem_mokhfah")})
        readers_index[str(rid)] = {
            "reciter_id": rid,
            "arabic_name": r.get("arabic_name"),
            "english_name": r.get("english_name"),
            "country_code": r.get("country_code"),
            "moshaf_ids": mids,
            "num_moshafs": len(moshafs),
            "meem_mokhfah_modes": meem_modes,
            "all_moshafs_complete": all(m["is_complete"] for m in moshafs),
            "total_segments_yaml": sum((m["yaml_num_examples"] or 0) for m in moshafs),
            "total_hours_readme": round(sum((m["readme_hours"] or 0.0) for m in moshafs), 2),
            "moshafs": moshafs,
        }

    ikhfaa_moshafs = [m["moshaf_id"] for m in moshaf_by_id.values() if m["meem_mokhfah"] == "ikhfaa"]
    meem_moshafs = [m["moshaf_id"] for m in moshaf_by_id.values() if m["meem_mokhfah"] == "meem"]
    incomplete_moshafs = [m["moshaf_id"] for m in moshaf_by_id.values() if not m["is_complete"]]
    multi_moshaf_readers = [
        {"reciter_id": v["reciter_id"], "english_name": v["english_name"], "moshaf_ids": v["moshaf_ids"]}
        for v in readers_index.values()
        if v["num_moshafs"] > 1
    ]

    output = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_readers": len(readers_index),
        "total_moshafs": len(moshaf_by_id),
        "ikhfaa_mode_moshafs": sorted(ikhfaa_moshafs),
        "meem_mode_moshafs": sorted(meem_moshafs),
        "incomplete_moshafs": sorted(incomplete_moshafs),
        "multi_moshaf_readers": multi_moshaf_readers,
        "notes": {
            "meem_mokhfah_ikhfaa": "20 reciters / 24 moshafs pronounce Ikhfa Shafawi with concealed/partial lip closure ('۾۾۾', shidda_or_rakhawa='rikhw'). Suitable as Ikhfa donors.",
            "meem_mokhfah_meem": "2 reciters / 3 moshafs (Ayman Rushdi Swaid 6.0, Saber Abd El-Hakam 26.0 & 26.1) pronounce Ikhfa Shafawi with full lip contact ('ممم', shidda_or_rakhawa='between'). Keep separate from 'ikhfaa' Ikhfa donors.",
            "same_moshaf_rule": "Match donor and target within the SAME moshaf_id (same reciter, recording session acoustics, and recitation speed) for maximum acoustic consistency.",
        },
        "readers": readers_index,
        "moshafs": moshaf_by_id,
    }
    out_path = META_DIR / "readers.json"
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(
        "Indexed %d readers across %d moshafs (%d ikhfaa-mode, %d meem-mode, %d incomplete)",
        len(readers_index),
        len(moshaf_by_id),
        len(ikhfaa_moshafs),
        len(meem_moshafs),
        len(incomplete_moshafs),
    )


if __name__ == "__main__":
    main()
