"""Unit tests for all 12 Tajweed Madd types, smooth stretching, and unified Ghunnah+Madd UI."""

from __future__ import annotations

import numpy as np
from quran_transcript import Aya, MoshafAttributes, quran_phonetizer

from quran_muaalem.explain_gradio import (
    analyze_ghunnah_durations,
    analyze_madd_durations,
    apply_acoustic_madd_to_phonemes,
    render_simple_ghunnah_and_madd_message_html,
)
from quran_muaalem.madd_dataset.madd_detector import detect_madd_occurrences
from quran_muaalem.madd_lora.joint_dataset import (
    _sample_madd_delta,
    smooth_stretch_span_waveform,
)


def _phon(uthmani: str) -> str:
    moshaf = MoshafAttributes(
        rewaya="hafs",
        madd_monfasel_len=4,
        madd_mottasel_len=4,
        madd_mottasel_waqf=4,
        madd_aared_len=4,
        madd_alleen_len=4,
    )
    return quran_phonetizer(uthmani, moshaf, remove_spaces=False).phonemes


def test_detect_all_major_madd_types_and_exclude_idgham_naqis():
    # Fatiha 1:7 has Tabii, Lazim Kalimi (الضالين), and Aared
    uth_f7 = Aya(1, 7).get().uthmani
    occs_f7 = detect_madd_occurrences(_phon(uth_f7), uth_f7)
    types_f7 = {o.madd_type for o in occs_f7}
    assert "madd_tabii" in types_f7
    assert "madd_lazim_kalimi" in types_f7
    assert "madd_aared" in types_f7

    # Baqara 2:1 (الٓمٓ) -> Lazim Harfi
    uth_alm = Aya(2, 1).get().uthmani
    occs_alm = detect_madd_occurrences(_phon(uth_alm), uth_alm)
    assert any(o.madd_type == "madd_lazim_harfi" and o.original_symbol_count == 6 for o in occs_alm)

    # Baqara 2:4 -> Munfasil + Tabii + Badal + Aared
    uth_b4 = Aya(2, 4).get().uthmani
    occs_b4 = detect_madd_occurrences(_phon(uth_b4), uth_b4)
    types_b4 = {o.madd_type for o in occs_b4}
    assert "madd_munfasil" in types_b4
    assert "madd_badal" in types_b4

    # Quraysh 106:1 (قُرَيْشٍ) -> Madd Leen
    uth_q1 = Aya(106, 1).get().uthmani
    occs_q1 = detect_madd_occurrences(_phon(uth_q1), uth_q1)
    assert any(o.madd_type == "madd_leen" and o.madd_symbol == "ي" for o in occs_q1)

    # Idgham Naqis with Ghunnah (`مَن يَقُولُ` -> `مَيييَقُۥۥل`) must NOT be tagged as Madd Leen!
    occs_idg = detect_madd_occurrences("مَيييَقُۥۥل", "مَن يَقُولُ")
    assert not any(o.madd_type == "madd_leen" for o in occs_idg)
    assert any(o.madd_symbol == "ۥ" for o in occs_idg)


def test_smooth_stretch_span_waveform_extends_cleanly():
    sr = 16000
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    wav = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    res = smooth_stretch_span_waveform(
        audio=wav,
        span_start_sec=0.25,
        span_end_sec=0.55,
        original_symbol_count=2,
        delta_symbols=6,
        sample_rate=sr,
    )
    assert res is not None
    assert np.all(np.isfinite(res.audio))
    assert res.duration_sec > 1.3
    assert (res.ghunnah_end_sec - res.ghunnah_start_sec) > 0.6


def test_madd_delta_sampler_respects_bounds():
    rng = np.random.default_rng(7)
    for orig_n in (1, 2, 3, 4, 6):
        deltas = [_sample_madd_delta(orig_n, rng) for _ in range(200)]
        assert all(orig_n + d >= 1 for d in deltas)
        assert all(orig_n + d <= 16 for d in deltas)
        if orig_n >= 4:
            assert any(d <= -2 for d in deltas)
        assert any(d >= 6 for d in deltas)


def test_madd_ui_analysis_short_overlong_and_acoustic_expansion():
    moshaf = MoshafAttributes(
        rewaya="hafs",
        madd_monfasel_len=4,
        madd_mottasel_len=4,
        madd_mottasel_waqf=4,
        madd_aared_len=4,
    )
    uth = Aya(1, 7).get().uthmani
    ph_out = quran_phonetizer(uth, moshaf, remove_spaces=True)
    exp = ph_out.phonemes

    # 1. Short Lazim Madd (6 -> 2): ضَاااااال -> ضَاال
    pred_short = exp.replace("ضَاااااال", "ضَاال", 1)
    m_findings = analyze_madd_durations(
        pred_short, exp, uthmani_text=uth, mappings=ph_out.mappings
    )
    lazim = [f for f in m_findings if f["madd_type"] == "madd_lazim_kalimi"]
    assert lazim and lazim[0]["status"] == "short" and lazim[0]["predicted_count"] == 2

    # 2. Normal 6-harakah Lazim (~1.25s) must NOT be falsely flagged by acoustic threshold
    normal_spans = [
        {
            "symbol": "ا",
            "ctc_count": 2,
            "start_sec": 0.1,
            "end_sec": 0.35,
            "duration_ms": 250.0,
            "voiced_duration_ms": 240.0,
            "voiced_frac": 0.95,
            "med_tok_ms": 85.0,
        },
        {
            "symbol": "ا",
            "ctc_count": 6,
            "start_sec": 2.0,
            "end_sec": 3.25,
            "duration_ms": 1250.0,
            "voiced_duration_ms": 1220.0,
            "voiced_frac": 0.98,
            "med_tok_ms": 85.0,
        },
    ]
    m_norm = analyze_madd_durations(
        exp, exp, uthmani_text=uth, mappings=ph_out.mappings, acoustic_spans=normal_spans
    )
    lazim_norm = [f for f in m_norm if f["madd_type"] == "madd_lazim_kalimi"]
    assert lazim_norm and lazim_norm[0]["status"] == "normal"

    # 3. Overlong real-mic Natural Madd (3.0s hold while CTC emitted +2) expands cleanly
    pred_over = exp.replace("صِرَااطَ", "صِرَااااطَ", 1)
    over_spans = [
        {
            "symbol": "ا",
            "ctc_count": 4,
            "start_sec": 0.1,
            "end_sec": 3.1,
            "duration_ms": 3000.0,
            "voiced_duration_ms": 2950.0,
            "voiced_frac": 0.98,
            "med_tok_ms": 85.0,
        }
    ]
    m_over = analyze_madd_durations(
        pred_over, exp, uthmani_text=uth, mappings=ph_out.mappings, acoustic_spans=over_spans
    )
    first_a = m_over[0]
    assert first_a["status"] == "extended"
    assert first_a["detection_source"] == "ctc+acoustic"
    assert first_a["delta"] >= 10

    disp_ph, _ = apply_acoustic_madd_to_phonemes(pred_over, None, m_over)
    assert "ا" * 12 in disp_ph

    g_findings = analyze_ghunnah_durations(disp_ph, exp)
    html = render_simple_ghunnah_and_madd_message_html(
        g_findings, m_over, uthmani_text=uth, mappings=ph_out.mappings
    )
    assert "المد طويل زيادة" in html
    assert "المد الطبيعي" in html
