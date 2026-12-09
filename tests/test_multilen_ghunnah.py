"""Unit tests for continuous multi-length (-2..+10) splicing, augmentations, and dataset."""

from __future__ import annotations

from pathlib import Path
import sys

sys.modules.setdefault("torchvision", None)  # type: ignore[arg-type]

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quran_muaalem.ghunnah_dataset.splicer import splice_multi_length_waveform
from quran_muaalem.ghunnah_lora.augment import (
    apply_mic_room_augmentation,
    apply_speed_perturbation,
    locate_target_ghunnah_span,
    rewrite_target_phonemes,
)
from quran_muaalem.ghunnah_lora.dataset import build_clean_splits
from quran_muaalem.ghunnah_lora.multilen_dataset import (
    EVAL_DELTAS,
    MultiLengthGhunnahEvalDataset,
    MultiLengthGhunnahTrainDataset,
    ReciterDonorBank,
    build_base_normal_records,
)


def test_locate_and_rewrite_second_ghunnah_occurrence():
    # Two ن runs: first at idx 5..9, second at idx 15..19. Extended+2 adds 2 ن to the SECOND one.
    norm_ph = "وَقَالننننَابَعننننَاس"
    ext_ph = "وَقَالننننَابَعننننننَاس"
    span = locate_target_ghunnah_span(norm_ph, ext_ph, "ن", 4)
    assert norm_ph[span[0] : span[1]] == "نننن"
    assert span[0] > 10  # Must pick the SECOND occurrence, not the first!

    ph_short = rewrite_target_phonemes(norm_ph, span, "ن", 2)
    ph_long = rewrite_target_phonemes(norm_ph, span, "ن", 14)
    assert ph_short == "وَقَالننننَابَعننَاس"
    assert ph_long == "وَقَالننننَابَع" + ("ن" * 14) + "َاس"


def test_splice_multi_length_waveform_monotonic_durations():
    sr = 16000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    wav = (0.1 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    donor_2 = (0.1 * np.sin(2.0 * np.pi * 220.0 * (np.arange(int(0.28 * sr)) / sr))).astype(np.float32)
    donor_1 = donor_2[: int(0.14 * sr)]

    durs = {}
    for delta in (-2, 0, 2, 4, 6, 8, 10):
        donors = [donor_2] if delta == 0 else ([donor_2] * (delta // 2) + ([donor_1] if delta % 2 else [])) if delta > 0 else []
        res = splice_multi_length_waveform(
            audio=wav,
            ghunnah_start_sec=0.50,
            ghunnah_end_sec=1.06,
            original_symbol_count=4,
            delta_symbols=delta,
            donor_chunks=donors,
            sample_rate=sr,
        )
        assert np.all(np.isfinite(res.audio))
        g_dur = res.ghunnah_end_sec - res.ghunnah_start_sec
        durs[delta] = g_dur

    assert durs[-2] < durs[0] < durs[2] < durs[4] < durs[6] < durs[8] < durs[10]
    assert durs[10] > 1.7  # +10 symbols produces long multi-second hold


def test_speed_and_mic_augmentations_finite_and_bounded():
    sr = 16000
    rng = np.random.default_rng(7)
    wav = (0.15 * np.sin(2.0 * np.pi * 300.0 * np.arange(sr) / sr)).astype(np.float32)

    warped, speed = apply_speed_perturbation(wav, rng, speed_range=(0.80, 1.25))
    assert 0.80 <= speed <= 1.25
    assert np.all(np.isfinite(warped))

    aug = apply_mic_room_augmentation(warped, rng, sample_rate=sr, force_all=True)
    assert len(aug) == len(warped)
    assert np.all(np.isfinite(aug))
    assert float(np.max(np.abs(aug))) <= 0.99


def test_multilen_datasets_on_real_metadata_zero_leakage():
    ds_dir = Path(r"D:\grad\quran-muaalem\outputs\ghunnah_duration_dataset")
    if not (ds_dir / "metadata.csv").exists():
        return
    df = pd.read_csv(ds_dir / "metadata.csv")
    train_df, val_df, test_df, _ = build_clean_splits(df)

    val_recs = build_base_normal_records(val_df, ds_dir)
    assert len(val_recs) > 100
    val_donors = ReciterDonorBank(val_recs, max_donors_per_key=10, seed=42)
    # Build minimal vocab covering all characters in val_recs
    chars = sorted({ch for r in val_recs for ch in str(r["target_phonemes"])})
    vocab = {ch: i + 1 for i, ch in enumerate(chars)}

    eval_clean = MultiLengthGhunnahEvalDataset(
        val_recs, val_donors, vocab, eval_deltas=EVAL_DELTAS, noisy=False, max_clips_per_context=2
    )
    eval_noisy = MultiLengthGhunnahEvalDataset(
        val_recs, val_donors, vocab, eval_deltas=EVAL_DELTAS, noisy=True, max_clips_per_context=2
    )
    assert len(eval_clean) == len(eval_noisy) > 0
    s0 = eval_clean[0]
    s1 = eval_noisy[0]
    assert np.all(np.isfinite(s0["waveform"])) and np.all(np.isfinite(s1["waveform"]))
    assert s0["meta"]["delta_symbols"] == s1["meta"]["delta_symbols"]

    train_ds = MultiLengthGhunnahTrainDataset(val_recs[:20], val_donors, vocab, seed=42)
    tr_item = train_ds[0]
    assert len(tr_item["target_ids"]) == len(tr_item["meta"]["target_phonemes"])
