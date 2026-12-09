"""Unit tests for UI recitation correction messages and fine-tuning job manager."""

from __future__ import annotations

from pathlib import Path
import sys
import time

sys.modules.setdefault("torchvision", None)  # type: ignore[arg-type]

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quran_transcript import Aya, MoshafAttributes, quran_phonetizer

from quran_muaalem.explain_gradio import (
    analyze_ghunnah_durations,
    apply_acoustic_ghunnah_to_phonemes,
    build_recitation_corrections,
    explain_for_gradio,
    extract_acoustic_ghunnah_spans,
    render_correction_feedback_html,
    render_simple_ghunnah_message_html,
)
from quran_muaalem.ghunnah_lora.ui_manager import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SAMPLE_DIR,
    TrainingJobManager,
    build_train_command,
    discover_lora_checkpoints,
    list_sample_listening_pairs,
    read_training_artifacts,
)
from quran_muaalem.muaalem_typing import Sifa, SingleUnit


def _default_moshaf() -> MoshafAttributes:
    return MoshafAttributes(
        rewaya="hafs",
        madd_monfasel_len=4,
        madd_mottasel_len=4,
        madd_mottasel_waqf=4,
        madd_aared_len=4,
    )


def test_correct_recitation_shows_green_verdict():
    uth = Aya(108, 1).get().uthmani
    ph = quran_phonetizer(uth, _default_moshaf(), remove_spaces=True)
    report = build_recitation_corrections(
        uthmani_text=uth,
        pred_phonemes=ph.phonemes,
        exp_phonemes=ph.phonemes,
        mappings=ph.mappings,
    )
    assert report["is_correct"] is True
    assert report["error_count"] == 0
    html = render_correction_feedback_html(report, model_label="Trained LoRA")
    assert "التلاوة صحيحة" in html
    assert "Recitation is Correct" in html


def test_overlong_ghunnah_shows_word_and_fix_without_duplicate():
    uth = Aya(108, 1).get().uthmani
    ph = quran_phonetizer(uth, _default_moshaf(), remove_spaces=True)
    pred_overlong = ph.phonemes.replace("نننن", "نننننن", 1)

    report = build_recitation_corrections(
        uthmani_text=uth,
        pred_phonemes=pred_overlong,
        exp_phonemes=ph.phonemes,
        mappings=ph.mappings,
    )
    assert report["is_correct"] is False
    assert report["error_count"] == 1
    err = report["corrections"][0]
    assert err["category"] == "ghunnah"
    assert "تطويل الغنة" in err["category_ar"]
    assert "6" in err["what_wrong_ar"] and "4" in err["how_to_fix_ar"]
    assert "<mark" in report["highlighted_uthmani_html"]

    html = render_correction_feedback_html(report, model_label="Trained LoRA")
    assert "كيف تصحّحها" in html
    assert "How to make it right" in html


def test_tajweed_madd_and_letter_substitution_corrections():
    uth = Aya(108, 1).get().uthmani
    ph = quran_phonetizer(uth, _default_moshaf(), remove_spaces=True)
    pred_wrong = ph.phonemes.replace("اااا", "اا", 1).replace("طَ", "تَ", 1)

    report = build_recitation_corrections(
        uthmani_text=uth,
        pred_phonemes=pred_wrong,
        exp_phonemes=ph.phonemes,
        mappings=ph.mappings,
    )
    assert report["is_correct"] is False
    assert report["error_count"] >= 2
    cats = {c["category"] for c in report["corrections"]}
    assert "tajweed" in cats
    assert "phoneme" in cats

    html = render_correction_feedback_html(report)
    assert "المد المنفصل" in html
    assert "طَ" in html and "تَ" in html


def test_sifat_mismatch_produces_correction_card():
    uth = Aya(108, 1).get().uthmani
    ph = quran_phonetizer(uth, _default_moshaf(), remove_spaces=True)
    # Build matching sifat list except flip tafkheem_or_taqeeq on the first mofakham letter
    pred_sifat = []
    flipped = False
    for exp_s in ph.sifat:
        kwargs = {}
        for field in (
            "hams_or_jahr",
            "shidda_or_rakhawa",
            "tafkheem_or_taqeeq",
            "itbaq",
            "safeer",
            "qalqla",
            "tikraar",
            "tafashie",
            "istitala",
            "ghonna",
        ):
            val = getattr(exp_s, field)
            if not flipped and field == "tafkheem_or_taqeeq" and val == "mofakham":
                val = "moraqaq"
                flipped = True
            kwargs[field] = SingleUnit(text=val, prob=0.99, idx=0) if val is not None else None
        pred_sifat.append(Sifa(phonemes_group=exp_s.phonemes, **kwargs))

    assert flipped is True
    report = build_recitation_corrections(
        uthmani_text=uth,
        pred_phonemes=ph.phonemes,
        exp_phonemes=ph.phonemes,
        mappings=ph.mappings,
        sifat=pred_sifat,
        exp_sifat=ph.sifat,
    )
    assert report["is_correct"] is False
    sifat_errs = [c for c in report["corrections"] if c["category"] == "sifat"]
    assert len(sifat_errs) == 1
    assert "مفخم" in sifat_errs[0]["how_to_fix_ar"]
    assert "مرقق" in sifat_errs[0]["what_wrong_ar"]


def test_ui_manager_reads_trained_artifacts_and_samples():
    cmd = build_train_command(
        dataset_dir="ds",
        output_dir="out",
        epochs=3,
        samples_per_epoch=1200,
        attn_only=True,
    )
    assert "--epochs" in cmd and "3" in cmd
    assert "--attn-only" in cmd

    if DEFAULT_OUTPUT_DIR.exists():
        art = read_training_artifacts(DEFAULT_OUTPUT_DIR)
        assert len(art["history_rows"]) == 4
        assert "95.09%" in art["report_text"]
        assert art["best_checkpoint"].endswith("best_checkpoint")

    ckpts = discover_lora_checkpoints()
    if DEFAULT_OUTPUT_DIR.exists():
        assert any(c.endswith("best_checkpoint") for c in ckpts)

    if DEFAULT_SAMPLE_DIR.exists():
        pairs = list_sample_listening_pairs(DEFAULT_SAMPLE_DIR)
        assert len(pairs) == 12
        assert all(Path(p["normal_wav"]).exists() and Path(p["extended_wav"]).exists() for p in pairs)


def test_training_job_manager_lifecycle(tmp_path: Path):
    mgr = TrainingJobManager()
    ok, msg = mgr.start([sys.executable, "-c", "print('hello training ui')"], tmp_path)
    assert ok is True
    assert "PID" in msg

    # Wait briefly for quick echo process to finish
    for _ in range(40):
        if not mgr.is_running():
            break
        time.sleep(0.05)

    snap = mgr.snapshot(tmp_path)
    assert snap["state"] == "completed"
    assert "hello training ui" in snap["live_log"]


def test_acoustic_long_ghunnah_detected_even_when_ctc_emits_4():
    import numpy as np

    uth = Aya(114, 1).get().uthmani  # قُلْ أَعُوذُ بِرَبِّ ٱلنَّاسِ
    ph = quran_phonetizer(uth, _default_moshaf(), remove_spaces=True)

    # Simulate CTC emitting 4 'ن' tokens spanning 2.0s -> 5.3s (3.3s continuous nasal hum)
    # on a 6.2s clip with 155 frames (~40ms/frame)
    sr = 16000
    dur_sec = 6.2
    wave = 0.05 * np.sin(2.0 * np.pi * 220.0 * np.arange(int(dur_sec * sr)) / sr).astype(np.float32)
    id2tok = {0: "[PAD]", 1: "ق", 2: "ن", 3: "َ", 4: "س"}
    frames = [0] * 155
    frames[10] = 1
    frames[12] = 3
    frames[50] = 2  # 2.0s
    frames[53] = 2  # 2.12s
    frames[57] = 2  # 2.28s
    frames[131] = 2  # 5.24s
    frames[133] = 3  # 5.32s
    frames[150] = 4

    spans = extract_acoustic_ghunnah_spans(frames, id2tok, dur_sec, wave=wave, sample_rate=sr)
    assert len(spans) == 1
    assert spans[0]["voiced_duration_ms"] > 3000.0
    assert spans[0]["voiced_frac"] >= 0.9

    findings = analyze_ghunnah_durations(ph.phonemes, ph.phonemes, acoustic_spans=spans)
    assert len(findings) == 1
    assert findings[0]["status"] == "extended"
    assert findings[0]["detection_source"] == "acoustic"

    report = build_recitation_corrections(
        uthmani_text=uth,
        pred_phonemes=ph.phonemes,
        exp_phonemes=ph.phonemes,
        mappings=ph.mappings,
        ghunnah_findings=findings,
    )
    assert report["is_correct"] is False
    assert report["corrections"][0]["category"] == "ghunnah"
    assert "ٱلنَّاسِ" in report["corrections"][0]["word"]
    assert "<mark" in report["highlighted_uthmani_html"]
    html = render_correction_feedback_html(report)
    assert "تطويل الغنة" in html and "كيف تصحّحها" in html

    # Verify extra ghunnah symbols are reflected in phonemes, مقارنة الحروف, and simple message
    expanded_ph, _ = apply_acoustic_ghunnah_to_phonemes(ph.phonemes, None, findings)
    assert expanded_ph.count("ن") > ph.phonemes.count("ن")
    simple_msg = render_simple_ghunnah_message_html(findings, uthmani_text=uth, mappings=ph.mappings)
    assert "الغنة طويلة زيادة" in simple_msg and "ٱلنَّاسِ" in simple_msg

    # Verify a silent gap does NOT falsely trigger acoustic overlong
    silent_wave = np.zeros(int(dur_sec * sr), dtype=np.float32)
    silent_spans = extract_acoustic_ghunnah_spans(frames, id2tok, dur_sec, wave=silent_wave, sample_rate=sr)
    silent_findings = analyze_ghunnah_durations(ph.phonemes, ph.phonemes, acoustic_spans=silent_spans)
    assert silent_findings[0]["status"] == "normal"

