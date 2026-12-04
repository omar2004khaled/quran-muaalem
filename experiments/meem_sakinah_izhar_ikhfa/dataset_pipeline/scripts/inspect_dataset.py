"""Stage 1: Inspect obadx/muaalem-annotated-v3 repository, metadata, and Parquet schemas.

Downloads ONLY README.md, small metadata Parquets (~35 KB), and remote Parquet
footers (zero audio downloaded). Writes repository_structure.json, parquet_schema.json,
moshaf_metadata.json, reciters_metadata.json, and initial dataset_summary.json.
"""

from __future__ import annotations

import io
import json
import logging
import re
import shutil
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_url

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hf_parquet_io import (
    DATASET_REPO_ID,
    _auth_headers,
    _request_with_retry,
    inspect_parquet_footer_summary,
)

BASE_DIR = Path(r"E:\Muaalem_Tajweed_Dataset")
META_DIR = BASE_DIR / "dataset_metadata"
LOG_DIR = BASE_DIR / "logs"


def setup_logging() -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / "inspect_dataset.log"
    logger = logging.getLogger("inspect_dataset")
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


def parse_readme_yaml_configs(readme_text: str) -> dict[str, dict]:
    """Parse per-config stats (num_examples, download_size, dataset_size) from YAML frontmatter."""
    parts = readme_text.split("---", 2)
    if len(parts) < 3:
        return {}
    yaml_text = parts[1]
    configs: dict[str, dict] = {}
    blocks = yaml_text.split("- config_name:")
    for block in blocks[1:]:
        lines = block.splitlines()
        if not lines:
            continue
        name = lines[0].strip()
        num_examples_m = re.search(r"num_examples:\s*(\d+)", block)
        download_sz_m = re.search(r"download_size:\s*(\d+)", block)
        dataset_sz_m = re.search(r"dataset_size:\s*([\d.]+)", block)
        num_bytes_m = re.search(r"num_bytes:\s*([\d.]+)", block)
        prev = configs.get(name, {"config_name": name})
        if num_examples_m:
            prev["num_examples"] = int(num_examples_m.group(1))
        if download_sz_m:
            prev["download_size_bytes"] = int(download_sz_m.group(1))
        if dataset_sz_m:
            prev["dataset_size_bytes"] = float(dataset_sz_m.group(1))
        if num_bytes_m:
            prev["split_num_bytes"] = float(num_bytes_m.group(1))
        configs[name] = prev
    return configs


def parse_readme_stats_table(readme_text: str) -> dict[str, dict]:
    """Parse the README markdown hours/length table for each Moshaf ID."""
    table_stats: dict[str, dict] = {}
    for line in readme_text.splitlines():
        m = re.match(r"^\|\s*(\d+\.\d+)\s*\|\s*([\d.]+)\s*\|\s*(\d+)\s*\|", line.strip())
        if m:
            mid, hours, length = m.group(1), float(m.group(2)), int(m.group(3))
            table_stats[mid] = {"hours": hours, "length": length}
    return table_stats


def json_safe(obj):
    """Convert non-JSON-native objects recursively."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [json_safe(x) for x in obj]
    if hasattr(obj, "item"):
        return obj.item()
    return obj


def main() -> None:
    logger = setup_logging()
    META_DIR.mkdir(parents=True, exist_ok=True)
    bytes_transferred = 0

    usage = shutil.disk_usage(BASE_DIR.drive + "\\")
    disk_info = {
        "drive": BASE_DIR.drive,
        "total_gb": round(usage.total / (1024**3), 2),
        "used_gb": round(usage.used / (1024**3), 2),
        "free_gb": round(usage.free / (1024**3), 2),
    }
    logger.info("Disk E: %s", json.dumps(disk_info))

    api = HfApi()
    info = api.dataset_info(DATASET_REPO_ID, files_metadata=True)
    by_folder: dict[str, list[dict]] = defaultdict(list)
    total_repo_bytes = 0
    for s in info.siblings:
        sz = int(s.size or 0)
        total_repo_bytes += sz
        parts = s.rfilename.split("/")
        folder = parts[0] if len(parts) > 1 else "<root>"
        by_folder[folder].append({"rfilename": s.rfilename, "size_bytes": sz})

    logger.info(
        "Repo %s | gated=%s private=%s | files=%d | total=%.3f GiB (%.3f GB SI)",
        DATASET_REPO_ID,
        info.gated,
        info.private,
        len(info.siblings),
        total_repo_bytes / (1024**3),
        total_repo_bytes / 1e9,
    )

    # 1. Fetch README.md
    readme_url = hf_hub_url(DATASET_REPO_ID, "README.md", repo_type="dataset")
    readme_resp = _request_with_retry("GET", readme_url, headers=_auth_headers())
    readme_bytes = readme_resp.content
    bytes_transferred += len(readme_bytes)
    readme_text = readme_bytes.decode("utf-8", errors="replace")
    (META_DIR / "source_README.md").write_text(readme_text, encoding="utf-8")
    yaml_configs = parse_readme_yaml_configs(readme_text)
    readme_hours = parse_readme_stats_table(readme_text)
    logger.info("Downloaded README.md (%d bytes), parsed %d YAML configs", len(readme_bytes), len(yaml_configs))

    # 2. Download small metadata Parquets (moshaf_metadata and reciters_metadata)
    small_tables = {}
    for cfg in ["moshaf_metadata", "reciters_metadata"]:
        rfile = f"{cfg}/train-00000-of-00001.parquet"
        url = hf_hub_url(DATASET_REPO_ID, rfile, repo_type="dataset")
        resp = _request_with_retry("GET", url, headers=_auth_headers())
        raw = resp.content
        bytes_transferred += len(raw)
        tbl = pq.read_table(io.BytesIO(raw))
        rows = json_safe(tbl.to_pylist())
        small_tables[cfg] = {
            "rfilename": rfile,
            "size_bytes": len(raw),
            "num_rows": len(rows),
            "schema": [{"name": f.name, "type": str(f.type)} for f in tbl.schema],
            "rows": rows,
        }
        (META_DIR / f"{cfg}.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info("Downloaded %s (%d bytes, %d rows)", rfile, len(raw), len(rows))

    # 3. Inspect Parquet footers of first shard for EVERY moshaf_* folder (+ metadata tables)
    moshaf_folders = sorted([k for k in by_folder if k.startswith("moshaf_") and k != "moshaf_metadata"])
    target_shards = [sorted(by_folder[f], key=lambda x: x["rfilename"])[0]["rfilename"] for f in moshaf_folders]
    target_shards.extend([
        "moshaf_metadata/train-00000-of-00001.parquet",
        "reciters_metadata/train-00000-of-00001.parquet",
    ])

    logger.info("Inspecting Parquet footers for %d configs (first shard per config)...", len(target_shards))
    with ThreadPoolExecutor(max_workers=6) as pool:
        footer_summaries = list(pool.map(inspect_parquet_footer_summary, target_shards))

    schema_by_config: dict[str, dict] = {}
    canonical_schema = None
    schema_mismatches = []
    for summ in footer_summaries:
        bytes_transferred += summ["footer_bytes_fetched"]
        cfg_name = summ["rfilename"].split("/")[0]
        schema_by_config[cfg_name] = summ
        if cfg_name.startswith("moshaf_") and cfg_name != "moshaf_metadata":
            field_sig = [(f["name"], f["type"]) for f in summ["arrow_schema"]]
            if canonical_schema is None:
                canonical_schema = field_sig
            elif field_sig != canonical_schema:
                schema_mismatches.append(cfg_name)

    logger.info(
        "Inspected %d moshaf_* schemas; identical=%s (mismatches=%s)",
        len(moshaf_folders),
        len(schema_mismatches) == 0,
        schema_mismatches,
    )

    # Compute audio vs metadata byte breakdown from representative moshaf_0.0 shard 0
    rep = schema_by_config["moshaf_0.0"]
    audio_comp = sum(v for k, v in rep["column_compressed_bytes"].items() if k.startswith("audio"))
    sifat_comp = sum(v for k, v in rep["column_compressed_bytes"].items() if k.startswith("sifat"))
    other_comp = sum(
        v
        for k, v in rep["column_compressed_bytes"].items()
        if not k.startswith("audio") and not k.startswith("sifat")
    )
    total_comp = audio_comp + sifat_comp + other_comp

    # Build repository_structure.json
    folder_summary = {}
    for folder in sorted(by_folder):
        files = sorted(by_folder[folder], key=lambda x: x["rfilename"])
        tot = sum(x["size_bytes"] for x in files)
        yinfo = yaml_configs.get(folder, {})
        mid = folder.replace("moshaf_", "") if folder.startswith("moshaf_") and folder != "moshaf_metadata" else None
        hinfo = readme_hours.get(mid, {}) if mid else {}
        folder_summary[folder] = {
            "num_files": len(files),
            "total_size_bytes": tot,
            "total_size_gib": round(tot / (1024**3), 4),
            "yaml_num_examples": yinfo.get("num_examples"),
            "readme_hours": hinfo.get("hours"),
            "readme_length": hinfo.get("length"),
            "files": files,
        }

    repo_structure = {
        "repo_id": DATASET_REPO_ID,
        "inspected_at_utc": datetime.now(timezone.utc).isoformat(),
        "gated": bool(info.gated),
        "private": bool(info.private),
        "total_files": len(info.siblings),
        "total_moshaf_configs": len(moshaf_folders),
        "total_parquet_shards": sum(len(by_folder[f]) for f in moshaf_folders),
        "total_size_bytes": total_repo_bytes,
        "total_size_gib": round(total_repo_bytes / (1024**3), 3),
        "total_size_gb_si": round(total_repo_bytes / 1e9, 3),
        "folders": folder_summary,
    }
    (META_DIR / "repository_structure.json").write_text(
        json.dumps(repo_structure, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    parquet_schema = {
        "repo_id": DATASET_REPO_ID,
        "inspected_at_utc": datetime.now(timezone.utc).isoformat(),
        "all_moshaf_schemas_identical": len(schema_mismatches) == 0,
        "schema_mismatch_configs": schema_mismatches,
        "canonical_moshaf_arrow_schema": schema_by_config["moshaf_0.0"]["arrow_schema"],
        "representative_shard_0_breakdown": {
            "rfilename": rep["rfilename"],
            "num_rows": rep["num_rows"],
            "num_row_groups": rep["num_row_groups"],
            "audio_compressed_bytes": audio_comp,
            "sifat_compressed_bytes": sifat_comp,
            "text_meta_compressed_bytes": other_comp,
            "audio_fraction_pct": round(100.0 * audio_comp / max(1, total_comp), 3),
            "audio_storage_mechanism": "Embedded binary bytes inside Parquet column `audio.bytes` (SNAPPY compressed in Parquet, 16 kHz mono WAV/audio container)",
            "column_compression_codecs": rep["column_compression_codec"],
        },
        "configs": schema_by_config,
    }
    (META_DIR / "parquet_schema.json").write_text(
        json.dumps(parquet_schema, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    total_segments_yaml = sum(
        (yaml_configs.get(f, {}).get("num_examples") or 0) for f in moshaf_folders
    )
    total_hours_readme = sum((readme_hours.get(f.replace("moshaf_", ""), {}).get("hours") or 0.0) for f in moshaf_folders)

    summary = {
        "stage": "stage_1_inspection",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "disk_e": disk_info,
        "repo_id": DATASET_REPO_ID,
        "total_files": len(info.siblings),
        "total_moshaf_shards": sum(len(by_folder[f]) for f in moshaf_folders),
        "total_moshaf_configs": len(moshaf_folders),
        "total_reciters": len(small_tables["reciters_metadata"]["rows"]),
        "total_segments_yaml": total_segments_yaml,
        "total_hours_readme": round(total_hours_readme, 2),
        "total_repo_size_gib": round(total_repo_bytes / (1024**3), 3),
        "total_repo_size_gb_si": round(total_repo_bytes / 1e9, 3),
        "stage_1_bytes_transferred": bytes_transferred,
        "stage_1_mb_transferred": round(bytes_transferred / 1e6, 3),
        "all_moshaf_schemas_identical": len(schema_mismatches) == 0,
    }
    (META_DIR / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    logger.info(
        "Stage 1 COMPLETE | segments=%d | hours=%.2f | stage1_transfer=%.3f MB (vs %.2f GB repo)",
        total_segments_yaml,
        total_hours_readme,
        bytes_transferred / 1e6,
        total_repo_bytes / 1e9,
    )


if __name__ == "__main__":
    main()
