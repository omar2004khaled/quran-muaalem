"""Generate 100% cross-Ayah same-moshaf Incorrect Izhar->Ikhfa samples for matched pairs."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_segments import build_matched_splice_sample


def generate_incorrect_sample(
    pair_id: str,
    sample_id: str,
    target_rec: dict,
    target_wave: np.ndarray,
    target_align: dict,
    target_bounds: dict,
    donor_rec: dict,
    donor_wave: np.ndarray,
    donor_align: dict,
    donor_bounds: dict,
    crop_info: dict,
    sample_type: str,
    original_audio_path: str,
    orig_crop_path: str,
    out_audio_dir: Path,
    extracted_izhar_dir: Path,
    extracted_ikhfa_dir: Path,
    cf_ms: float = 20.0,
) -> dict:
    """Splice a cross-Ayah same-moshaf Ikhfa donor into the exact same target location."""
    return build_matched_splice_sample(
        label="Incorrect",
        processing_method="same_reciter_ikhfa_donor_splice_hann20ms",
        donor_tag="donor_ikhfa",
        pair_id=pair_id,
        sample_id=sample_id,
        target_rec=target_rec,
        target_wave=target_wave,
        target_align=target_align,
        target_bounds=target_bounds,
        donor_rec=donor_rec,
        donor_wave=donor_wave,
        donor_align=donor_align,
        donor_bounds=donor_bounds,
        crop_info=crop_info,
        sample_type=sample_type,
        original_audio_path=original_audio_path,
        orig_crop_path=orig_crop_path,
        out_audio_dir=out_audio_dir,
        extracted_target_dir=extracted_izhar_dir,
        extracted_donor_dir=extracted_ikhfa_dir,
        cf_ms=cf_ms,
    )
