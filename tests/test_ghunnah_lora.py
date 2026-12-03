"""Unit tests for 24-layer LoRA ghunnah CTC training and evaluation modules."""

from __future__ import annotations

from pathlib import Path
import sys

sys.modules.setdefault("torchvision", None)  # type: ignore[arg-type]

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quran_muaalem.ghunnah_lora.dataset import build_clean_splits
from quran_muaalem.ghunnah_lora.eval_metrics import (
    compute_cer,
    decode_phonemes_with_spans,
    evaluate_predictions,
    extract_target_ghunnah_count,
)


def test_ctc_decode_and_localized_ghunnah_count():
    # Simulate an utterance with TWO noon ghunnahs:
    # - First ghunnah (4 ن) at frames 2..9 (0.2s..0.9s)
    # - Intervening word 'بَ' at frames 12..14
    # - Target second ghunnah (6 ن) at frames 20..31 (2.0s..3.1s)
    # Total 40 frames over 4.0s -> 0.1s per frame
    id_to_tok = {0: "[PAD]", 1: "ن", 2: "ب", 3: "َ"}
    frames = [0] * 40
    # First ghunnah: 4 ن at frames 2, 4, 6, 8
    for f in (2, 4, 6, 8):
        frames[f] = 1
    frames[12] = 2
    frames[14] = 3
    # Second (target) ghunnah: 6 ن at frames 20, 22, 24, 26, 28, 30
    for f in (20, 22, 24, 26, 28, 30):
        frames[f] = 1

    pred_text, emitted = decode_phonemes_with_spans(frames, id_to_tok, duration_sec=4.0, blank_id=0)
    assert pred_text == "ننننبَنننننن"

    # Targeting the SECOND ghunnah window [2.0s, 3.0s] must count ONLY 6 (not 4+6=10!)
    cnt_second = extract_target_ghunnah_count(
        emitted,
        ghunnah_symbol="ن",
        ghunnah_start_sec=2.0,
        ghunnah_end_sec=3.0,
        context_level="full_ayah",
    )
    assert cnt_second == 6

    # Targeting the FIRST ghunnah window [0.2s, 0.9s] must count ONLY 4
    cnt_first = extract_target_ghunnah_count(
        emitted,
        ghunnah_symbol="ن",
        ghunnah_start_sec=0.2,
        ghunnah_end_sec=0.9,
        context_level="multi_ayah_original",
    )
    assert cnt_first == 4

    # Regression: slow murattal ghunnah with >250ms blank gap between consecutive ن tokens
    frames_slow = [0] * 50  # 5.0s total -> 0.1s per frame
    frames_slow[5] = 2  # ب
    for f in (10, 14, 18, 22):  # 0.4s gaps between consecutive ن peaks!
        frames_slow[f] = 1
    frames_slow[26] = 3  # َ
    _, emitted_slow = decode_phonemes_with_spans(frames_slow, id_to_tok, duration_sec=5.0)
    assert extract_target_ghunnah_count(emitted_slow, "ن", 1.0, 2.3, "full_ayah") == 4


def test_cer_and_evaluation_summary():
    assert compute_cer("ءِننننَ", "ءِننننَ") == 0.0
    assert abs(compute_cer("ءِننننَ", "ءِننننننَ") - (2 / 7)) < 1e-6

    rows = [
        {
            "pair_id": "p1",
            "context_level": "full_ayah",
            "ghunnah_consonant": "ن",
            "duration_class": "normal_spliced",
            "target_symbol_count": 4,
            "pred_symbol_count": 4,
            "binary_correct": 1,
            "exact_count_correct": 1,
            "edit_distance": 0,
            "ref_char_len": 10,
        },
        {
            "pair_id": "p1",
            "context_level": "full_ayah",
            "ghunnah_consonant": "ن",
            "duration_class": "extended_plus2",
            "target_symbol_count": 6,
            "pred_symbol_count": 6,
            "binary_correct": 1,
            "exact_count_correct": 1,
            "edit_distance": 0,
            "ref_char_len": 12,
        },
    ]
    m = evaluate_predictions(rows)
    assert m["overall"]["binary_acc"] == 1.0
    assert m["overall"]["exact_count_acc"] == 1.0
    assert m["overall"]["pair_ranking_acc"] == 1.0
    assert m["overall"]["mean_pred_gap"] == 2.0
    assert m["full_and_multi_ayah"]["cer"] == 0.0


def test_clean_splits_zero_leakage():
    csv_path = Path(r"D:\grad\quran-muaalem\outputs\ghunnah_duration_dataset\metadata.csv")
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)
    train_df, val_df, test_df, summary = build_clean_splits(df)
    assert summary["zero_source_overlap"] is True
    assert summary["zero_reciter_overlap"] is True
    assert summary["zero_donor_leakage"] is True
    assert summary["val_by_context"]["multi_ayah_original"] >= 100
    assert len(train_df) > 4000
    assert len(val_df) >= 1000
