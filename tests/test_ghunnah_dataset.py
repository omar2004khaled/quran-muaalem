"""Unit tests for the Quranic ghunnah duration dataset pipeline."""

from __future__ import annotations

from pathlib import Path
import sys

sys.modules.setdefault("torchvision", None)  # type: ignore[arg-type]

import numpy as np
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quran_muaalem.ghunnah_dataset.ghunnah_detector import (
    apply_symbol_extension,
    classify_segment_context,
    detect_ghunnah_occurrences,
)
from quran_muaalem.ghunnah_dataset.splicer import (
    build_ghunnah_pair_waveforms,
    splice_three_segments,
)


def test_detect_all_ghunnah_types_and_windows():
    uth = (
        "وَمِنَ ٱلنَّاسِ مَن يَقُولُ ءَامَنَّا بِٱللَّهِ "
        "وَبِٱلْيَوْمِ ٱلْـَٔاخِرِ وَمَا هُم بِمُؤْمِنِينَ"
    )
    ph = (
        "وَمِنَ ننننَااسِ مَيييَقُۥۥلُ ءَاامَننننَاا بِللَااهِ "
        "وَبِليَومِ لءَااخِرِ وَمَاا هُ۾۾۾بِمُءمِنِۦۦن"
    )
    occs = detect_ghunnah_occurrences(ph, uthmani_text=uth, include_idgham_naqis=True)
    assert len(occs) == 4

    # 1: نننن (word 1 -> only 1 word before, so no 2-word window)
    assert occs[0].ghunnah_symbol == "ن"
    assert occs[0].ghunnah_consonant == "ن"
    assert occs[0].original_symbol_count == 4
    assert occs[0].has_window_2_words is False

    # 2: ييي (idgham naqis yaa, word 2 -> has 2 before and >=2 after)
    assert occs[1].ghunnah_symbol == "ي"
    assert occs[1].ghunnah_consonant == "ن"
    assert occs[1].ghunnah_type == "idgham_naqis_yaa"
    assert occs[1].original_symbol_count == 3
    assert occs[1].has_window_2_words is True
    assert occs[1].window_phonemes_nospace is not None

    # 3: نننن (word 3 -> has 2 before and >=2 after)
    assert occs[2].ghunnah_symbol == "ن"
    assert occs[2].ghunnah_consonant == "ن"
    assert occs[2].original_symbol_count == 4
    assert occs[2].has_window_2_words is True

    # 4: ۾۾۾ (ikhfaa shafawi meem, last word -> no 2 words after)
    assert occs[3].ghunnah_symbol == "۾"
    assert occs[3].ghunnah_consonant == "م"
    assert occs[3].ghunnah_type == "ikhfaa_shafawi"
    assert occs[3].original_symbol_count == 3
    assert occs[3].has_window_2_words is False


def test_detect_meem_shadda_and_ikhfaa_and_iqlab():
    uth = "فِى قُلُوبِهِم مَّرَضٌۭ فَزَادَهُمُ ٱللَّهُ مَرَضًۭا وَلَهُمْ عَذَابٌ أَلِيمٌۢ بِمَا"
    ph = "فِۦۦ قُلُۥۥبِهِممممَرَضُںںںفَزَاادَهُمُ للَااهُ مَرَضَوووَلَهُم عَذَاابُن ءَلِۦۦمُ۾۾۾بِمَاا"
    occs = detect_ghunnah_occurrences(ph, uthmani_text=uth)
    types = [(o.ghunnah_consonant, o.ghunnah_type, o.original_symbol_count) for o in occs]
    assert ("م", "idgham_shafawi", 4) in types
    assert ("ن", "ikhfaa_noon", 3) in types
    assert ("ن", "idgham_naqis_waw", 3) in types
    assert ("م", "iqlab", 3) in types


def test_word_initial_shaddah_does_not_shift_meem_type():
    uth = "مَّنْ خَشِىَ ٱلرَّحْمَـٰنَ بِٱلْغَيْبِ وَجَآءَ بِقَلْبٍۢ مُّنِيبٍ"
    ph = "مَن خَشِيَ ررَحمَاانَ بِلغَيبِ وَجَااااءَ بِقَلبِممممُنِۦۦبڇ"
    occs = detect_ghunnah_occurrences(ph, uthmani_text=uth)
    assert len(occs) == 1
    assert occs[0].ghunnah_consonant == "م"
    assert occs[0].ghunnah_type == "idgham_kamel_meem"


def test_symbol_extension_normal_vs_plus2():
    base = "ءَاامَننننَاا"
    start = base.index("نننن")
    end = start + 4
    norm = apply_symbol_extension(base, start, end, extra_symbols=0)
    ext = apply_symbol_extension(base, start, end, extra_symbols=2)
    assert norm == base
    assert ext == "ءَاامَننننننَاا"
    assert len(ext) == len(norm) + 2


def test_classify_segment_context():
    full_row = {
        "has_quran": True,
        "has_istiaatha": False,
        "has_bismillah": False,
        "has_sadaka": False,
        "start_span": {"sura_idx": 1, "aya_idx": 2, "uthmani": 0, "imlaey": 0},
        "end_span": {"sura_idx": 1, "aya_idx": 2, "uthmani": 4, "imlaey": 4},
    }
    info_full = classify_segment_context(full_row)
    assert info_full.is_full_ayah is True
    assert info_full.is_multi_ayah_original is False

    multi_row = {
        "has_quran": True,
        "has_istiaatha": False,
        "has_bismillah": False,
        "has_sadaka": False,
        "start_span": {"sura_idx": 51, "aya_idx": 4, "uthmani": 0, "imlaey": 0},
        "end_span": {"sura_idx": 51, "aya_idx": 6, "uthmani": 3, "imlaey": 3},
    }
    info_multi = classify_segment_context(multi_row)
    assert info_multi.is_full_ayah is False
    assert info_multi.is_multi_ayah_original is True
    assert info_multi.num_ayahs_spanned == 3


@pytest.mark.parametrize("mode", ["cross_clip", "self_shifted"])
def test_symmetric_splicing_invariants(mode: str):
    sr = 16000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    # Distinct frequency chirp so self-shifted replacement cannot be a no-op
    audio = (0.3 * np.sin(2 * np.pi * (180 + 80 * t) * t)).astype(np.float32)
    # 4-symbol ghunnah from 0.50s to 0.90s (100ms per symbol -> 2-symbol chunk = 200ms)
    bounds = [0.50, 0.60, 0.70, 0.80, 0.90]
    donor = (0.25 * np.sin(2 * np.pi * 240.0 * np.arange(int(0.20 * sr), dtype=np.float32) / sr)).astype(np.float32)

    norm_res, ext_res = build_ghunnah_pair_waveforms(
        context_audio=audio,
        local_symbol_boundaries_sec=bounds,
        sample_rate=sr,
        crossfade_ms=4.0,
        splice_mode=mode,
        donor_two_symbol_chunk=donor if mode == "cross_clip" else None,
    )

    assert norm_res.splice_mode_used == mode
    assert ext_res.splice_mode_used == mode

    # normal_spliced must preserve original duration (~2.0s minus 2*4ms crossfade)
    assert abs(norm_res.duration_sec - 2.0) < 0.015
    # extended_plus2 must be ~200ms longer than normal_spliced
    delta = ext_res.duration_sec - norm_res.duration_sec
    assert 0.185 <= delta <= 0.215

    # normal_spliced MUST genuinely differ from the unspliced original (real splice!)
    min_len = min(len(audio), len(norm_res.audio))
    assert float(np.max(np.abs(audio[:min_len] - norm_res.audio[:min_len]))) > 0.05

    # Splice timestamps must lie on/inside the ghunnah span
    assert norm_res.ghunnah_start_sec - 0.01 <= norm_res.splice_timestamp_sec <= norm_res.ghunnah_end_sec + 0.01
    assert ext_res.ghunnah_start_sec - 0.01 <= ext_res.splice_timestamp_sec <= ext_res.ghunnah_end_sec + 0.01

    # Direct sanity test of shared splice_three_segments
    joined, j1, j2 = splice_three_segments(audio[:8000], donor, audio[11200:], sample_rate=sr, crossfade_ms=4.0)
    assert j1 < j2 < len(joined)
