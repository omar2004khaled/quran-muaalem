"""Central local data & cache path resolution defaulting to ``D:\\mosahf versions``."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

DEFAULT_DATA_ROOT = Path(os.environ.get("QURAN_MUAALEM_DATA_DIR", r"D:\mosahf versions"))
DEFAULT_HF_MODEL_ID = "obadx/muaalem-model-v3_2"


def configure_hf_cache_dir(data_root: Path | None = None) -> Path | None:
    """Point Hugging Face cache to ``<data_root>\\hf_cache`` when ``data_root`` exists."""
    root = Path(data_root) if data_root is not None else DEFAULT_DATA_ROOT
    if root.exists():
        hf_cache = root / "hf_cache"
        hf_cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(hf_cache))
        os.environ.setdefault("HF_HUB_CACHE", str(hf_cache / "hub"))
        return hf_cache
    return None


def get_default_model_path(
    env_var: str = "QURAN_MUAALEM_MODEL_PATH",
    fallback: str = DEFAULT_HF_MODEL_ID,
) -> str:
    """Return explicit env override, local cached ``muaalem-model-v3_2`` in D:, or HF ID."""
    override = os.environ.get(env_var)
    if override:
        return override
    local_model = DEFAULT_DATA_ROOT / "cached_models" / "muaalem-model-v3_2"
    if (local_model / "config.json").exists() and (local_model / "model.safetensors").exists():
        return str(local_model)
    return fallback


def get_default_generated_dataset_dir(
    dataset_name: str,
    repo_outputs_fallback: Path,
) -> Path:
    """Prefer ``D:\\mosahf versions\\generated_datasets\\<name>`` when available."""
    if DEFAULT_DATA_ROOT.exists():
        candidate = DEFAULT_DATA_ROOT / "generated_datasets" / dataset_name
        if candidate.exists() or not repo_outputs_fallback.exists():
            return candidate
    return repo_outputs_fallback


def resolve_moshaf_shards(repo_id: str, shards: Sequence[str]) -> list[Path]:
    """Resolve parquet shards locally inside ``D:\\mosahf versions`` first, else HF Hub."""
    configure_hf_cache_dir()
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    paths: list[Path] = []
    hf_dl = None
    for rel in shards:
        local_direct = DEFAULT_DATA_ROOT / Path(rel)
        if local_direct.exists() and local_direct.stat().st_size > 0:
            paths.append(local_direct)
            continue
        if hf_dl is None:
            from huggingface_hub import hf_hub_download as hf_dl
        try:
            local_p = hf_dl(repo_id, rel, repo_type="dataset", local_files_only=True)
        except Exception:
            local_p = hf_dl(repo_id, rel, repo_type="dataset")
        paths.append(Path(local_p))
    return paths


# Automatically route HF cache to D:\mosahf versions\hf_cache on import
configure_hf_cache_dir()
