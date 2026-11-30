import numpy as np
import pytest
import torch

from quran_muaalem.decode import phonemes_level_greedy_decode
from quran_muaalem.ghunnah_duration import (
    compute_adaptive_ghunnah_thresholds,
    expand_overlong_ghunnah,
    extract_token_spans,
)
from quran_muaalem.muaalem_typing import GhunnahDurationInfo, Sifa, SingleUnit
from quran_transcript import SifaOutput


VOCAB = {
    0: "[PAD]",
    1: "ء",
    2: "ب",
    3: "ت",
    4: "س",
    5: "ل",
    6: "م",
    7: "ن",
    8: "ا",
    9: "َ",
    10: "ُ",
    11: "ِ",
    12: "ں",
    13: "۾",
    14: "ك",
    15: "ۦ",
    16: "ه",
}
CHAR_TO_ID = {v: k for k, v in VOCAB.items()}
CHAR_TO_ID["_"] = 0


def _raw_frames_to_probs(raw_frame_str: str, token_prob: float = 0.95) -> torch.FloatTensor:
    """Build a (1, T, V) probability tensor whose argmax matches ``raw_frame_str``."""
    num_classes = len(VOCAB)
    T = len(raw_frame_str)
    probs = torch.full((1, T, num_classes), (1.0 - token_prob) / (num_classes - 1), dtype=torch.float32)
    for t, ch in enumerate(raw_frame_str):
        idx = CHAR_TO_ID[ch]
        probs[0, t, idx] = token_prob
    return probs


def _build_multi_syllable_frames(
    cv_step_frames: int,
    num_syllables: int,
    ghunnah_blank_gap: int,
    ghunnah_char: str = "ن",
) -> str:
    """Create a realistic utterance with ``num_syllables`` CV anchors + one ghunnah."""
    parts = ["____"]
    consonants = ["ب", "ت", "س", "ل", "ك"]
    vowels = ["َ", "ِ", "ُ"]
    for idx in range(num_syllables):
        c = consonants[idx % len(consonants)]
        v = vowels[idx % len(vowels)]
        # Consonant at t=0, short vowel at t=2, blanks up to cv_step_frames.
        c_gap = max(0, cv_step_frames - 3)
        parts.append(f"{c}_{v}" + ("_" * c_gap))

    # Add a mushaddad ghunnah: 3 onset spikes + blank plateau + release token + vowel.
    parts.append(f"{ghunnah_char}__{ghunnah_char}__{ghunnah_char}")
    parts.append("_" * ghunnah_blank_gap)
    parts.append(f"{ghunnah_char}_َ____")
    return "".join(parts)


def test_screenshot_normal_vs_extended_with_mid_hold_vowel():
    # Normal 127-frame murattal trace (~31-frame ghunnah span).
    normal_frames = (
        "________________________ء__ن__ن__ن_______________________ن_ُا___ا______________________________"
    )
    # Extended ~171-frame trace with an isolated stray fatha inside the blank plateau.
    extended_frames = (
        "________________________ء___ن__ن__ن________َ_____________________________________نُا___ا_____________________"
    )

    units_norm, durs_norm = phonemes_level_greedy_decode(
        _raw_frames_to_probs(normal_frames),
        VOCAB,
        recitation_speed="murattal",
        return_ghunnah_durations=True,
    )
    assert units_norm[0].text == "ءننننُاا"
    assert len(durs_norm[0]) == 1
    assert not durs_norm[0][0].is_exceeded

    # Same 31-frame ghunnah under fast `hadr` style SHOULD be flagged.
    units_hadr, durs_hadr = phonemes_level_greedy_decode(
        _raw_frames_to_probs(normal_frames),
        VOCAB,
        recitation_speed="hadr",
        return_ghunnah_durations=True,
    )
    assert durs_hadr[0][0].is_exceeded
    assert units_hadr[0].text.count("ن") > 4

    # Extended trace with stray mid-hold `َ` must bridge and expand `ن` under murattal.
    units_ext, durs_ext = phonemes_level_greedy_decode(
        _raw_frames_to_probs(extended_frames),
        VOCAB,
        recitation_speed="murattal",
        return_ghunnah_durations=True,
    )
    assert len(durs_ext[0]) == 1
    assert durs_ext[0][0].is_exceeded
    assert units_ext[0].text.count("ن") > 4
    # Isolated spurious mid-hold fatha should be removed when overlong ghunnah is bridged.
    assert "َ" not in units_ext[0].text


def test_real_innana_is_not_falsely_bridged():
    # Real word `إِنَّنَا` (`ءِننننَنَاا`): 4 noons, immediate fatha (1 blank), then next noon.
    frames = "____ء_ِ_ن__ن__ن_______________ن_َ___ن_َ_ا___ا____"
    units, durs = phonemes_level_greedy_decode(
        _raw_frames_to_probs(frames),
        VOCAB,
        recitation_speed="murattal",
        return_ghunnah_durations=True,
    )
    assert units[0].text == "ءِننننَنَاا"
    assert len(durs[0]) == 1
    assert not durs[0][0].is_exceeded


def test_reader_style_scales_meem_ghunnah():
    # 45-frame meem ghunnah: valid for slow `mujawad`, overlong for `murattal` & `hadr`.
    # 3 onset spikes span 7 frames + 37 blanks + release meem = 45 frames.
    frames = "____ب_َ___م__م__م" + ("_" * 37) + "م_َ____"
    probs = _raw_frames_to_probs(frames)

    units_mujawad, durs_mujawad = phonemes_level_greedy_decode(
        probs, VOCAB, recitation_speed="mujawad", return_ghunnah_durations=True
    )
    assert not durs_mujawad[0][0].is_exceeded
    assert units_mujawad[0].text.count("م") == 4

    units_murattal, durs_murattal = phonemes_level_greedy_decode(
        probs, VOCAB, recitation_speed="murattal", return_ghunnah_durations=True
    )
    assert durs_murattal[0][0].is_exceeded
    assert units_murattal[0].text.count("م") > 4


def test_automatic_per_reader_tempo_adjustment_within_same_style():
    # Both clips use `recitation_speed="murattal"`, but their actual speaking rates differ!
    # Fast murattal reader: 5 frames/syllable, holds ghunnah for 32 frames (24 blanks + 8) -> TOO LONG.
    fast_frames = _build_multi_syllable_frames(
        cv_step_frames=5, num_syllables=14, ghunnah_blank_gap=24, ghunnah_char="ن"
    )
    units_fast, durs_fast = phonemes_level_greedy_decode(
        _raw_frames_to_probs(fast_frames),
        VOCAB,
        recitation_speed="murattal",
        return_ghunnah_durations=True,
    )
    assert durs_fast[0][0].tempo_scale < 0.90
    assert durs_fast[0][0].max_allowed_frames < 32
    assert durs_fast[0][0].is_exceeded
    assert units_fast[0].text.count("ن") > 4

    # Slow murattal reader: 11 frames/syllable, holds ghunnah for 40 frames (32 blanks + 8) -> NORMAL!
    slow_frames = _build_multi_syllable_frames(
        cv_step_frames=11, num_syllables=14, ghunnah_blank_gap=32, ghunnah_char="ن"
    )
    units_slow, durs_slow = phonemes_level_greedy_decode(
        _raw_frames_to_probs(slow_frames),
        VOCAB,
        recitation_speed="murattal",
        return_ghunnah_durations=True,
    )
    assert durs_slow[0][0].tempo_scale > 1.15
    assert durs_slow[0][0].max_allowed_frames >= 40
    assert not durs_slow[0][0].is_exceeded
    assert units_slow[0].text.count("ن") == 4


def test_only_noon_and_meem_are_expanded():
    # Ikhfaa `ں` and iqlab `۾` must NOT be expanded per user requirement.
    frames_ikhfaa = "____ء_ِ_ں__ں__ں" + ("_" * 50) + "ت_َ____"
    units_i, durs_i = phonemes_level_greedy_decode(
        _raw_frames_to_probs(frames_ikhfaa),
        VOCAB,
        recitation_speed="murattal",
        return_ghunnah_durations=True,
    )
    assert units_i[0].text == "ءِںںںتَ"
    assert durs_i[0] == []

    frames_iqlab = "____م_ُ_۾__۾__۾" + ("_" * 50) + "ب_َ____"
    units_q, durs_q = phonemes_level_greedy_decode(
        _raw_frames_to_probs(frames_iqlab),
        VOCAB,
        recitation_speed="murattal",
        return_ghunnah_durations=True,
    )
    assert units_q[0].text == "مُ۾۾۾بَ"
    assert durs_q[0] == []


def test_waveform_voicing_guard_rejects_silent_pause():
    # 55-frame span on `نننن`: 47 blanks between 3rd and 4th `ن`.
    frames = "____ء_ن__ن__ن" + ("_" * 47) + "ن_َ____"
    probs = _raw_frames_to_probs(frames)
    num_frames = len(frames)
    sr = 16000
    samples_per_frame = int(sr * 0.02)  # 320 samples/frame

    # Case 1: Continuous nasal hum across the entire ghunnah span -> EXCEEDED.
    t = np.arange(num_frames * samples_per_frame, dtype=np.float32) / sr
    voiced_wave = 0.25 * np.sin(2 * np.pi * 220.0 * t)
    units_v, durs_v = phonemes_level_greedy_decode(
        probs,
        VOCAB,
        recitation_speed="murattal",
        waves=[voiced_wave],
        sampling_rate=sr,
        return_ghunnah_durations=True,
    )
    assert durs_v[0][0].is_exceeded
    assert units_v[0].text.count("ن") > 4

    # Case 2: Dead silence in the middle 40 blank frames (breath/pause) -> NOT exceeded.
    paused_wave = voiced_wave.copy()
    ghunnah_start = frames.index("ن")
    # Zero out 40 frames starting after the 3rd onset `ن`.
    pause_start_sample = (ghunnah_start + 8) * samples_per_frame
    pause_end_sample = (ghunnah_start + 48) * samples_per_frame
    paused_wave[pause_start_sample:pause_end_sample] = 0.0

    units_p, durs_p = phonemes_level_greedy_decode(
        probs,
        VOCAB,
        recitation_speed="murattal",
        waves=[paused_wave],
        sampling_rate=sr,
        return_ghunnah_durations=True,
    )
    assert not durs_p[0][0].is_exceeded
    assert units_p[0].text.count("ن") == 4


def test_explain_and_gradio_render_exceeded_ghunnah_cleanly():
    pytest.importorskip("diff_match_patch")
    from quran_muaalem.explain_gradio import explain_for_gradio

    def _make_sifa(group: str) -> Sifa:
        return Sifa(
            phonemes_group=group,
            hams_or_jahr=SingleUnit("jahr", 0.99, 1),
            shidda_or_rakhawa=SingleUnit("between", 0.99, 1),
            tafkheem_or_taqeeq=SingleUnit("moraqaq", 0.99, 1),
            itbaq=SingleUnit("monfateh", 0.99, 1),
            safeer=SingleUnit("no_safeer", 0.99, 1),
            qalqla=SingleUnit("not_moqalqal", 0.99, 1),
            tikraar=SingleUnit("not_mokarar", 0.99, 1),
            tafashie=SingleUnit("not_motafashie", 0.99, 1),
            istitala=SingleUnit("not_mostateel", 0.99, 1),
            ghonna=SingleUnit("maghnoon", 0.99, 1),
        )

    def _make_exp_sifa(group: str) -> SifaOutput:
        return SifaOutput(
            phonemes=group,
            hams_or_jahr="jahr",
            shidda_or_rakhawa="between",
            tafkheem_or_taqeeq="moraqaq",
            itbaq="monfateh",
            safeer="no_safeer",
            qalqla="not_moqalqal",
            tikraar="not_mokarar",
            tafashie="not_motafashie",
            istitala="not_mostateel",
            ghonna="maghnoon",
        )

    sifat = [_make_sifa("نننننَ")]
    exp_sifat = [_make_exp_sifa("ننننَ")]
    info = GhunnahDurationInfo(
        phoneme="ن",
        start_frame=28,
        end_frame=87,
        raw_frames=60,
        active_frames=60,
        max_allowed_frames=35,
        duration_sec=1.20,
        max_allowed_sec=0.70,
        recitation_speed="murattal",
        tempo_scale=1.0,
        is_exceeded=True,
        added_tokens=2,
    )

    html = explain_for_gradio(
        phonemes="نننننَ",
        exp_phonemes="ننننَ",
        sifat=sifat,
        exp_sifat=exp_sifat,
        lang="arabic",
        ghunnah_durations=[info],
    )
    assert "تنبيه إطالة الغنة" in html
    assert "1.20s" in html
    # Sifat row should be matched cleanly (not treated as an unmatched yellow insert).
    assert "color: #ffff00;" not in html


def test_real_recording5_madd_hallucination_mid_hold_and_recording2_normal():
    # Exact 40ms/frame traces from real user recordings of `إِنَّا`:
    # Recording 5 (6.31s, 158 frames): 3 noons + hallucinated `ۦۦ` + 95 blanks + release noon.
    rec5_frames = (
        "_______ء_ِ___نن__ن__ن____ۦۦۦ__ۦۦ"
        + ("_" * 95)
        + "ننََا__اا______________________"
    )
    sr = 16000
    t5 = np.arange(int(round(len(rec5_frames) * 0.04 * sr)), dtype=np.float32) / sr
    wave5 = 0.25 * np.sin(2 * np.pi * 220.0 * t5)

    units5, durs5 = phonemes_level_greedy_decode(
        _raw_frames_to_probs(rec5_frames),
        VOCAB,
        recitation_speed="murattal",
        waves=[wave5],
        sampling_rate=sr,
        return_ghunnah_durations=True,
    )
    assert len(durs5[0]) == 1
    assert durs5[0][0].is_exceeded
    assert units5[0].text.startswith("ءِننننن")
    assert units5[0].text.endswith("َاا")
    assert "ۦ" not in units5[0].text

    # Changing reader style must strictly increase extra noons for faster styles
    # and decrease extra noons for slower styles (not saturate on a low cap).
    added_by_style = {}
    for style in ("hadr", "murattal", "above_murattal", "mujawad"):
        _, style_durs = phonemes_level_greedy_decode(
            _raw_frames_to_probs(rec5_frames),
            VOCAB,
            recitation_speed=style,
            waves=[wave5],
            sampling_rate=sr,
            return_ghunnah_durations=True,
        )
        added_by_style[style] = style_durs[0][0].added_tokens
    assert (
        added_by_style["hadr"]
        > added_by_style["murattal"]
        > added_by_style["above_murattal"]
        > added_by_style["mujawad"]
        >= 1
    )

    # Recording 2 (3.56s, 89 frames): normal ~0.60s ghunnah + trailing exhale `ه`.
    rec2_frames = (
        "_____________________________ءِِ____ن__ن__ن_______ن_ََا___اا___________ه_________________"
    )
    t2 = np.arange(int(round(len(rec2_frames) * 0.04 * sr)), dtype=np.float32) / sr
    wave2 = 0.25 * np.sin(2 * np.pi * 220.0 * t2)

    units2, durs2 = phonemes_level_greedy_decode(
        _raw_frames_to_probs(rec2_frames),
        VOCAB,
        recitation_speed="murattal",
        waves=[wave2],
        sampling_rate=sr,
        return_ghunnah_durations=True,
    )
    assert len(durs2[0]) == 1
    assert not durs2[0][0].is_exceeded
    assert units2[0].text == "ءِننننَااه"
