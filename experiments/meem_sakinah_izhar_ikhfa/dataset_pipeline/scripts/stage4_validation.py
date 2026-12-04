"""Stage 4 matched-pair validation preserving all Stage 3 V2 gates and honest task labels."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from align_audio import TARGET_SR, MuaalemForcedAligner
from quran_muaalem.modeling.vocab import SIFAT_ATTR_TO_ARABIC
from validate_samples import (
    align_junction_and_context_cer,
    compute_artifact_parity_report,
    compute_boundary_smoothness,
    max_silent_run_ms,
)

TASK_DEF_CORRECT = "Meem Sakinah pronounced with Izhar Shafawi"
TASK_DEF_INCORRECT = "Deliberate inappropriate concealment/nasalization of Meem where Izhar is required"

LOCK_FIELDS = [
    "pair_id",
    "sample_type",
    "moshaf_id",
    "reader_id",
    "source_ayah",
    "source_occurrence_id",
    "crop_phonemes",
    "target_meem_start",
    "target_meem_end",
]


def _validate_core_metadata_and_acoustics(
    rec: dict,
    proc_wave: np.ndarray,
    orig_wave: np.ndarray,
    sr: int,
) -> tuple[bool, str]:
    """Check waveform integrity, cross-Ayah/same-moshaf constraints, and Stage 3 V2 thresholds."""
    dur = len(proc_wave) / float(sr)
    peak_abs = float(np.max(np.abs(proc_wave)))
    rms_dbfs = float(20.0 * np.log10(np.sqrt(np.mean(proc_wave.astype(np.float64) ** 2)) + 1e-12))
    rec["duration"] = round(dur, 4)
    rec["peak_abs"] = round(peak_abs, 4)
    rec["rms_dbfs"] = round(rms_dbfs, 2)

    if dur < 0.90:
        return False, f"duration_too_short:{dur:.2f}s"
    if peak_abs >= 0.99:
        return False, f"clipping:peak={peak_abs:.4f}"

    if rec["source_reader"] != rec["donor_reader"]:
        return False, "reader_mismatch"
    if rec["meem_mokhfah"] != "ikhfaa":
        return False, f"invalid_meem_mokhfah:{rec['meem_mokhfah']}"
    if rec["source_ayah"] == rec["donor_ayah"]:
        return False, f"same_ayah_donor_not_allowed:{rec['label']}"
    if rec["target_prev2_ph"] != rec["donor_prev2_ph"]:
        return False, f"prev2_ph_mismatch:{rec['target_prev2_ph']}!={rec['donor_prev2_ph']}"

    delta_f0 = rec.get("delta_f0_semitones")
    if delta_f0 is None or abs(float(delta_f0)) > 1.6:
        return False, f"pitch_mismatch_gt_1.6st:{delta_f0}"

    delta_rate = float(rec.get("delta_speaking_rate_pps", 0.0))
    if abs(delta_rate) > 1.6:
        return False, f"speaking_rate_mismatch:{delta_rate:+.2f}pps"

    gain = float(rec.get("gain_applied", 1.0))
    if gain < 0.62 or gain > 1.60:
        return False, f"gain_out_of_range:{gain:.3f}"

    l_pcorr = float(rec.get("left_phase_corr", 1.0))
    r_pcorr = float(rec.get("right_phase_corr", 1.0))
    if min(l_pcorr, r_pcorr) < 0.30:
        return False, f"low_phase_corr:L={l_pcorr:.3f},R={r_pcorr:.3f}"

    start_mid_rms = rec.get("donor_start_mid_rms_diff_db")
    if start_mid_rms is not None and float(start_mid_rms) > 2.3:
        return False, f"donor_start_vowel_bleed:{float(start_mid_rms):+.2f}dB"

    ins_dur = float(rec["donor_meem_dur_ms"])
    tgt_dur = float(rec["target_meem_dur_ms"])
    nasal_ratio = float(rec["nasal_ratio_inserted"])
    if nasal_ratio < 0.72:
        return False, f"low_nasal_energy:{nasal_ratio:.3f}"

    if rec["label"] == "Correct":
        if not (80.0 <= ins_dur <= 220.0):
            return False, f"bad_correct_duration:{ins_dur:.1f}ms"
    else:
        baa_margin = rec.get("donor_baa_margin_ms")
        if baa_margin is None or float(baa_margin) < 120.0:
            return False, f"baa_margin_too_small:{baa_margin}"
        tail_rms = rec.get("donor_tail_mid_rms_diff_db")
        tail_cent = rec.get("donor_tail_mid_cent_diff_hz")
        if tail_rms is not None and float(tail_rms) < -3.5:
            return False, f"donor_tail_rms_drop:{float(tail_rms):+.2f}dB"
        if tail_cent is not None and not (-115.0 <= float(tail_cent) <= 135.0):
            return False, f"donor_tail_cent_drift:{float(tail_cent):+.1f}Hz"
        if ins_dur < 320.0 or ins_dur > 660.0 or ins_dur < 2.0 * tgt_dur:
            return False, f"bad_incorrect_duration:ins={ins_dur:.1f}ms,tgt={tgt_dur:.1f}ms"
        orig_p_ikh = rec.get("donor_orig_p_ikhfa_max")
        if orig_p_ikh is not None and float(orig_p_ikh) < 0.90:
            return False, f"weak_orig_donor_ikhfa:{float(orig_p_ikh):.3f}"

    # Boundary smoothness & splice silence checks (identical thresholds for both classes)
    lj = int(rec["left_join_in_crop"])
    rj = int(rec["right_join_in_crop"])
    delta_smp = int(rec.get("delta_samples", 0))
    orig_rj = max(0, min(len(orig_wave) - 1, rj - delta_smp))

    left_sm = compute_boundary_smoothness(proc_wave, lj, orig_wave, lj, sr=sr)
    right_sm = compute_boundary_smoothness(proc_wave, rj, orig_wave, orig_rj, sr=sr)
    orig_l_sm = compute_boundary_smoothness(orig_wave, lj, orig_wave, lj, sr=sr)
    orig_r_sm = compute_boundary_smoothness(orig_wave, orig_rj, orig_wave, orig_rj, sr=sr)
    sil_ms = max_silent_run_ms(proc_wave, lj, rj, sr=sr)

    rec["jump_ratio_left"] = left_sm["jump_ratio"]
    rec["jump_ratio_right"] = right_sm["jump_ratio"]
    rec["jump_ratio_max"] = round(max(left_sm["jump_ratio"], right_sm["jump_ratio"]), 3)
    rec["flux_p95_left"] = left_sm["flux_p95_ratio"]
    rec["flux_p95_right"] = right_sm["flux_p95_ratio"]
    rec["flux_p95_ratio_max"] = round(max(left_sm["flux_p95_ratio"], right_sm["flux_p95_ratio"]), 3)
    rec["flux_vs_orig_left"] = left_sm["flux_vs_orig"]
    rec["flux_vs_orig_right"] = right_sm["flux_vs_orig"]
    rec["flux_vs_orig_max"] = round(max(left_sm["flux_vs_orig"], right_sm["flux_vs_orig"]), 3)
    rec["orig_jump_max"] = round(max(orig_l_sm["jump_ratio"], orig_r_sm["jump_ratio"]), 3)
    rec["orig_flux_p95_max"] = round(max(orig_l_sm["flux_p95_ratio"], orig_r_sm["flux_p95_ratio"]), 3)
    rec["max_silent_in_splice_ms"] = sil_ms

    if sil_ms > 250.0:
        return False, f"dead_silence_inside_splice:{sil_ms:.1f}ms"
    if rec["jump_ratio_max"] > 1.40:
        return False, f"jump_ratio_too_high:{rec['jump_ratio_max']}"
    if rec["flux_p95_ratio_max"] > 1.60:
        return False, f"flux_p95_too_high:{rec['flux_p95_ratio_max']}"
    if rec["flux_vs_orig_max"] > 3.50:
        return False, f"flux_vs_orig_outlier:{rec['flux_vs_orig_max']}"

    return True, "ok"


def validate_sample_stage4(
    record: dict,
    aligner: MuaalemForcedAligner,
    orig_diag: dict | None = None,
) -> tuple[dict, bool, str]:
    """Validate one generated Stage 4 sample using exact Stage 3 V2 thresholds and Stage 4 labels."""
    rec = dict(record)
    proc_path = Path(rec["audio_path"])
    orig_crop_path = Path(rec["orig_crop_path"])

    try:
        proc_wave, sr = sf.read(proc_path, dtype="float32")
        orig_wave, sr_o = sf.read(orig_crop_path, dtype="float32")
    except Exception as exc:
        return rec, False, f"audio_decode_error:{type(exc).__name__}"

    if proc_wave.ndim != 1 or orig_wave.ndim != 1 or sr != TARGET_SR or sr_o != TARGET_SR:
        return rec, False, f"invalid_format_sr:{sr}"
    if not np.all(np.isfinite(proc_wave)):
        return rec, False, "non_finite_audio"

    core_ok, core_reason = _validate_core_metadata_and_acoustics(rec, proc_wave, orig_wave, sr)
    if not core_ok:
        return rec, False, core_reason

    # Muaalem v3.2 diagnostic screening (reuse pre-computed orig_diag when available)
    if orig_diag is None:
        orig_diag = aligner.decode_greedy_phonemes(orig_wave, sr=sr)
    proc_diag = aligner.decode_greedy_phonemes(proc_wave, sr=sr)

    crop_ph = str(rec["crop_phonemes"])
    m_off = int(rec["meem_char_offset_in_crop"])
    orig_junc, orig_cer = align_junction_and_context_cer(crop_ph, orig_diag["greedy_phonemes"], m_off)
    proc_junc, proc_cer = align_junction_and_context_cer(crop_ph, proc_diag["greedy_phonemes"], m_off)

    lj = int(rec["left_join_in_crop"])
    rj = int(rec["right_join_in_crop"])
    fd = proc_diag["frame_duration_sec"]
    f0 = max(0, int(lj / sr / fd) - 1)
    f1 = min(proc_diag["num_frames"], int(rj / sr / fd) + 2)
    if f1 <= f0:
        f1 = min(proc_diag["num_frames"], f0 + 1)

    id_meem = aligner.ph_vocab["م"]
    id_ikhfa = aligner.ph_vocab["۾"]
    id_baa = aligner.ph_vocab["ب"]
    proc_p_meem_max = float(np.max(proc_diag["ph_probs"][f0:f1, id_meem]))
    proc_p_ikhfa_max = float(np.max(proc_diag["ph_probs"][f0:f1, id_ikhfa]))
    proc_p_baa_max = float(np.max(proc_diag["ph_probs"][f0:f1, id_baa]))

    fd_o = orig_diag["frame_duration_sec"]
    fo0 = max(0, int(lj / sr / fd_o) - 1)
    fo1 = min(orig_diag["num_frames"], fo0 + 4)
    orig_p_baa_max = float(np.max(orig_diag["ph_probs"][fo0:fo1, id_baa])) if fo1 > fo0 else 0.0

    s_bet_id = aligner.tokenizer.vocab["shidda_or_rakhawa"][SIFAT_ATTR_TO_ARABIC["between"]]
    s_rik_id = aligner.tokenizer.vocab["shidda_or_rakhawa"][SIFAT_ATTR_TO_ARABIC["rikhw"]]
    g_mag_id = aligner.tokenizer.vocab["ghonna"][SIFAT_ATTR_TO_ARABIC["maghnoon"]]
    proc_rikhw_mean = float(np.mean(proc_diag["shidda_probs"][f0:f1, s_rik_id]))
    proc_bet_mean = float(np.mean(proc_diag["shidda_probs"][f0:f1, s_bet_id]))
    proc_ghonna_mean = float(np.mean(proc_diag["ghonna_probs"][f0:f1, g_mag_id]))

    rec["muaalem_orig_greedy"] = orig_diag["greedy_phonemes"]
    rec["muaalem_proc_greedy"] = proc_diag["greedy_phonemes"]
    rec["muaalem_orig_junction"] = orig_junc
    rec["muaalem_proc_junction"] = proc_junc
    rec["orig_context_cer"] = orig_cer
    rec["proc_context_cer"] = proc_cer
    rec["proc_p_meem_max"] = round(proc_p_meem_max, 4)
    rec["proc_p_ikhfa_max"] = round(proc_p_ikhfa_max, 4)
    rec["proc_p_baa_max"] = round(proc_p_baa_max, 4)
    rec["proc_shidda_rikhw_mean"] = round(proc_rikhw_mean, 4)
    rec["proc_shidda_between_mean"] = round(proc_bet_mean, 4)
    rec["proc_ghonna_maghnoon_mean"] = round(proc_ghonna_mean, 4)

    if proc_cer > 0.15 or (proc_cer - orig_cer) > 0.10:
        return rec, False, f"context_corruption:orig_cer={orig_cer},proc_cer={proc_cer}"

    if rec["label"] == "Incorrect":
        if ("ب" in proc_junc and "ب" not in orig_junc) or (proc_p_baa_max > 0.50 and orig_p_baa_max <= 0.30):
            return rec, False, f"baa_leakage:p_baa={proc_p_baa_max:.3f},junc={proc_junc}"
    else:
        if "م" not in proc_junc and proc_p_meem_max < 0.50:
            return rec, False, f"correct_meem_lost:junc={proc_junc},p_meem={proc_p_meem_max:.3f}"

    delta_f0 = rec.get("delta_f0_semitones")
    borderline = (
        rec["flux_vs_orig_max"] > 2.8
        or rec["jump_ratio_max"] > 1.1
        or (delta_f0 is not None and abs(float(delta_f0)) > 1.3)
    )

    if rec["label"] == "Correct":
        rec["actual_pronunciation_class"] = "Izhar_Shafawi"
        rec["donor_source_rule"] = "izhar_shafawi_cross_ayah"
        rec["task_class_definition"] = TASK_DEF_CORRECT
        if borderline:
            rec["actual_pronunciation"] = "Izhar_Shafawi_borderline_pending_human_listen"
            rec["validation_status"] = "manual_review_borderline_acoustics"
        else:
            rec["actual_pronunciation"] = "Izhar_Shafawi_screened_pending_human_listen"
            rec["validation_status"] = "screen_pass_pending_human_listen"
    else:
        rec["actual_pronunciation_class"] = "Inappropriate_Meem_Concealment_Nasalization"
        rec["donor_source_rule"] = "ikhfa_shafawi_before_baa"
        rec["task_class_definition"] = TASK_DEF_INCORRECT
        shifted_from_izhar = (
            ("۾" in proc_junc)
            or ("م" not in proc_junc)
            or (proc_junc.count("م") >= 2)
            or (proc_p_ikhfa_max >= 0.25)
            or (proc_rikhw_mean > proc_bet_mean)
        )
        if borderline:
            rec["actual_pronunciation"] = (
                "Inappropriate_Meem_Concealment_Nasalization_borderline_pending_human_listen"
            )
            rec["validation_status"] = "manual_review_borderline_acoustics"
        elif shifted_from_izhar:
            rec["actual_pronunciation"] = (
                "Inappropriate_Meem_Concealment_Nasalization_screened_pending_human_listen"
            )
            rec["validation_status"] = "screen_pass_pending_human_listen"
        else:
            rec["actual_pronunciation"] = (
                "Inappropriate_Meem_Concealment_Nasalization_muaalem_heard_izhar_pending_human_listen"
            )
            rec["validation_status"] = "manual_review_muaalem_still_heard_izhar"

    return rec, True, "ok"


def validate_pair_atomic_stage4(
    corr_val: dict,
    inc_val: dict,
) -> tuple[dict, dict, bool, str]:
    """Validate pair-level identity, triple-way bitwise PCM16 exactness, and RMS parity."""
    c_val = dict(corr_val)
    i_val = dict(inc_val)

    for f in LOCK_FIELDS:
        if c_val[f] != i_val[f]:
            return c_val, i_val, False, f"pair_identity_mismatch:{f}"

    o_i16, _ = sf.read(c_val["orig_crop_path"], dtype="int16")
    c_i16, _ = sf.read(c_val["audio_path"], dtype="int16")
    i_i16, _ = sf.read(i_val["audio_path"], dtype="int16")
    p_len = int(c_val["prefix_exact_len"])
    s_len = int(c_val["suffix_exact_len"])
    if (
        p_len <= 0
        or s_len <= 0
        or len(o_i16) < p_len + s_len
        or len(c_i16) < p_len + s_len
        or len(i_i16) < p_len + s_len
    ):
        return c_val, i_val, False, f"invalid_exact_lens:p={p_len},s={s_len}"

    pref_diff = int(np.max(np.abs(c_i16[:p_len].astype(np.int32) - i_i16[:p_len].astype(np.int32))))
    suff_diff = int(np.max(np.abs(c_i16[-s_len:].astype(np.int32) - i_i16[-s_len:].astype(np.int32))))
    pref_orig_diff = int(
        max(
            np.max(np.abs(c_i16[:p_len].astype(np.int32) - o_i16[:p_len].astype(np.int32))),
            np.max(np.abs(i_i16[:p_len].astype(np.int32) - o_i16[:p_len].astype(np.int32))),
        )
    )
    suff_orig_diff = int(
        max(
            np.max(np.abs(c_i16[-s_len:].astype(np.int32) - o_i16[-s_len:].astype(np.int32))),
            np.max(np.abs(i_i16[-s_len:].astype(np.int32) - o_i16[-s_len:].astype(np.int32))),
        )
    )
    if pref_diff != 0 or suff_diff != 0 or pref_orig_diff != 0 or suff_orig_diff != 0:
        return (
            c_val,
            i_val,
            False,
            f"prefix_suffix_mismatch:c_i={pref_diff}/{suff_diff},vs_orig={pref_orig_diff}/{suff_orig_diff}",
        )

    rms_diff = round(abs(float(c_val["rms_dbfs"]) - float(i_val["rms_dbfs"])), 3)
    if rms_diff > 1.5:
        return c_val, i_val, False, f"pair_rms_diff_gt_1.5db:{rms_diff}"

    for rec in (c_val, i_val):
        rec["prefix_exact_samples_matched"] = p_len
        rec["suffix_exact_samples_matched"] = s_len
        rec["prefix_max_abs_diff_int16"] = pref_diff
        rec["suffix_max_abs_diff_int16"] = suff_diff
        rec["prefix_vs_orig_max_abs_diff_int16"] = pref_orig_diff
        rec["suffix_vs_orig_max_abs_diff_int16"] = suff_orig_diff
        rec["pair_rms_diff_db"] = rms_diff

    return c_val, i_val, True, "ok"
