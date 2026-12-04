"""Atomic matched-pair validation, triple bitwise exactness, paired parity, and listening UI."""

from __future__ import annotations

import difflib
import html
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.stats import mannwhitneyu, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from align_audio import TARGET_SR, MuaalemForcedAligner
from extract_segments import compute_short_time_features


def _utterance_flux(wave: np.ndarray, n_fft: int = 512, hop: int = 128) -> np.ndarray:
    """Compute normalized L2 spectral flux series across an utterance."""
    if len(wave) < n_fft + hop:
        return np.array([1.0], dtype=np.float64)
    win = np.hanning(n_fft)
    n_frm = 1 + (len(wave) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + (np.arange(n_frm) * hop)[:, None]
    mag = np.abs(np.fft.rfft(wave[idx] * win[None, :], axis=1))
    mag = mag / (np.linalg.norm(mag, axis=1, keepdims=True) + 1e-9)
    return np.sqrt(np.sum(np.diff(mag, axis=0) ** 2, axis=1))


def compute_boundary_smoothness(
    proc_wave: np.ndarray,
    join_sample: int,
    orig_wave: np.ndarray,
    orig_join_sample: int,
    sr: int = TARGET_SR,
) -> dict:
    """Measure jump ratio, P95 flux ratio, and flux ratio vs original unedited boundary."""
    diff = np.abs(np.diff(proc_wave.astype(np.float64)))
    p95 = float(np.percentile(diff, 95)) + 1e-9
    lo = max(0, int(join_sample) - 64)
    hi = min(len(diff), int(join_sample) + 64)
    local_max = float(np.max(diff[lo:hi])) if hi > lo else 0.0
    jump_ratio = local_max / p95

    hop = 128
    proc_flux = _utterance_flux(proc_wave, n_fft=512, hop=hop)
    orig_flux = _utterance_flux(orig_wave, n_fft=512, hop=hop)
    p95_flux = float(np.percentile(proc_flux, 95)) + 1e-9

    jf = int(round(join_sample / hop))
    p_lo = max(0, jf - 3)
    p_hi = min(len(proc_flux), jf + 3)
    local_flux = float(np.max(proc_flux[p_lo:p_hi])) if p_hi > p_lo else float(np.median(proc_flux))

    ojf = int(round(orig_join_sample / hop))
    o_lo = max(0, ojf - 3)
    o_hi = min(len(orig_flux), ojf + 3)
    orig_local_flux = float(np.max(orig_flux[o_lo:o_hi])) if o_hi > o_lo else float(np.median(orig_flux))

    return {
        "jump_ratio": round(jump_ratio, 3),
        "flux_p95_ratio": round(local_flux / p95_flux, 3),
        "flux_vs_orig": round(local_flux / (orig_local_flux + 1e-9), 3),
    }


def max_silent_run_ms(wave: np.ndarray, s0: int, s1: int, sr: int = TARGET_SR) -> float:
    """Return longest consecutive low-energy run (<-55 dBFS) inside [s0, s1]."""
    lo = max(0, int(s0))
    hi = min(len(wave), int(s1))
    if hi - lo < 320:
        return 0.0
    _, rms_db, _, _, _ = compute_short_time_features(wave[lo:hi], sr=sr, win_ms=20.0, hop_ms=5.0)
    cur = 0
    best = 0
    for val in rms_db:
        if val < -55.0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return round(best * 5.0, 1)


def align_junction_and_context_cer(
    ref_phonemes: str,
    pred_phonemes: str,
    meem_offset: int,
) -> tuple[str, float]:
    """Extract predicted substring strictly around target Meem junction and context CER."""
    sm = difflib.SequenceMatcher(None, ref_phonemes, pred_phonemes, autojunk=False)
    opcodes = sm.get_opcodes()
    j_lo = max(0, meem_offset - 2)
    j_hi = min(len(ref_phonemes), meem_offset + 3)
    junction_parts: list[str] = []
    ctx_ref_len = max(1, len(ref_phonemes) - 1)
    ctx_edits = 0

    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            ov_lo = max(i1, j_lo)
            ov_hi = min(i2, j_hi)
            if ov_hi > ov_lo:
                junction_parts.append(pred_phonemes[j1 + (ov_lo - i1) : j1 + (ov_hi - i1)])
        else:
            if (i2 > j_lo and i1 < j_hi) or (tag == "insert" and j_lo <= i1 <= j_hi):
                junction_parts.append(pred_phonemes[j1:j2])
            touches_meem = (i1 <= meem_offset < i2) or (
                tag == "insert" and i1 in (meem_offset, meem_offset + 1)
            )
            if not touches_meem:
                ctx_edits += max(i2 - i1, j2 - j1)

    return "".join(junction_parts), round(ctx_edits / ctx_ref_len, 4)


def validate_sample(record: dict, aligner: MuaalemForcedAligner) -> tuple[dict, bool, str]:
    """Run tightened acoustic, boundary, donor-purity, and Muaalem screening checks."""
    rec = dict(record)
    proc_path = Path(rec["audio_path"])
    orig_crop_path = Path(rec["orig_crop_path"])

    # 1. File integrity & waveform checks
    try:
        proc_wave, sr = sf.read(proc_path, dtype="float32")
        orig_wave, sr_o = sf.read(orig_crop_path, dtype="float32")
    except Exception as exc:
        return rec, False, f"audio_decode_error:{type(exc).__name__}"

    if proc_wave.ndim != 1 or orig_wave.ndim != 1 or sr != TARGET_SR or sr_o != TARGET_SR:
        return rec, False, f"invalid_format_sr:{sr}"
    if not np.all(np.isfinite(proc_wave)):
        return rec, False, "non_finite_audio"

    dur = len(proc_wave) / float(sr)
    peak_abs = float(np.max(np.abs(proc_wave)))
    rms_dbfs = float(20.0 * np.log10(np.sqrt(np.mean(proc_wave.astype(np.float64) ** 2)) + 1e-12))
    rec["duration"] = round(dur, 4)
    rec["peak_abs"] = round(peak_abs, 4)
    rec["rms_dbfs"] = round(rms_dbfs, 2)

    if dur < 0.90:
        return rec, False, f"duration_too_short:{dur:.2f}s"
    if peak_abs >= 0.99:
        return rec, False, f"clipping:peak={peak_abs:.4f}"

    # 2. Same-moshaf, cross-Ayah, and exact prev2_ph checks
    if rec["source_reader"] != rec["donor_reader"]:
        return rec, False, "reader_mismatch"
    if rec["meem_mokhfah"] != "ikhfaa":
        return rec, False, f"invalid_meem_mokhfah:{rec['meem_mokhfah']}"
    if rec["source_ayah"] == rec["donor_ayah"]:
        return rec, False, f"same_ayah_donor_not_allowed:{rec['label']}"
    if rec["target_prev2_ph"] != rec["donor_prev2_ph"]:
        return rec, False, f"prev2_ph_mismatch:{rec['target_prev2_ph']}!={rec['donor_prev2_ph']}"

    # 3. Tightened pitch, rate, gain, phase, and donor purity checks (symmetric across classes)
    delta_f0 = rec.get("delta_f0_semitones")
    if delta_f0 is None or abs(float(delta_f0)) > 1.6:
        return rec, False, f"pitch_mismatch_gt_1.6st:{delta_f0}"

    delta_rate = float(rec.get("delta_speaking_rate_pps", 0.0))
    if abs(delta_rate) > 1.6:
        return rec, False, f"speaking_rate_mismatch:{delta_rate:+.2f}pps"

    gain = float(rec.get("gain_applied", 1.0))
    if gain < 0.62 or gain > 1.60:
        return rec, False, f"gain_out_of_range:{gain:.3f}"

    l_pcorr = float(rec.get("left_phase_corr", 1.0))
    r_pcorr = float(rec.get("right_phase_corr", 1.0))
    if min(l_pcorr, r_pcorr) < 0.30:
        return rec, False, f"low_phase_corr:L={l_pcorr:.3f},R={r_pcorr:.3f}"

    start_mid_rms = rec.get("donor_start_mid_rms_diff_db")
    if start_mid_rms is not None and float(start_mid_rms) > 2.3:
        return rec, False, f"donor_start_vowel_bleed:{float(start_mid_rms):+.2f}dB"

    ins_dur = float(rec["donor_meem_dur_ms"])
    tgt_dur = float(rec["target_meem_dur_ms"])
    nasal_ratio = float(rec["nasal_ratio_inserted"])
    if nasal_ratio < 0.72:
        return rec, False, f"low_nasal_energy:{nasal_ratio:.3f}"

    if rec["label"] == "Correct":
        if not (80.0 <= ins_dur <= 220.0):
            return rec, False, f"bad_correct_duration:{ins_dur:.1f}ms"
    else:
        baa_margin = rec.get("donor_baa_margin_ms")
        if baa_margin is None or float(baa_margin) < 120.0:
            return rec, False, f"baa_margin_too_small:{baa_margin}"
        tail_rms = rec.get("donor_tail_mid_rms_diff_db")
        tail_cent = rec.get("donor_tail_mid_cent_diff_hz")
        if tail_rms is not None and float(tail_rms) < -3.5:
            return rec, False, f"donor_tail_rms_drop:{float(tail_rms):+.2f}dB"
        if tail_cent is not None and not (-115.0 <= float(tail_cent) <= 135.0):
            return rec, False, f"donor_tail_cent_drift:{float(tail_cent):+.1f}Hz"
        if ins_dur < 320.0 or ins_dur > 660.0 or ins_dur < 2.0 * tgt_dur:
            return rec, False, f"bad_incorrect_duration:ins={ins_dur:.1f}ms,tgt={tgt_dur:.1f}ms"
        orig_p_ikh = rec.get("donor_orig_p_ikhfa_max")
        if orig_p_ikh is not None and float(orig_p_ikh) < 0.90:
            return rec, False, f"weak_orig_donor_ikhfa:{float(orig_p_ikh):.3f}"

    # 4. Tightened boundary smoothness & splice silence checks (both classes identical)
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
        return rec, False, f"dead_silence_inside_splice:{sil_ms:.1f}ms"
    if rec["jump_ratio_max"] > 1.40:
        return rec, False, f"jump_ratio_too_high:{rec['jump_ratio_max']}"
    if rec["flux_p95_ratio_max"] > 1.60:
        return rec, False, f"flux_p95_too_high:{rec['flux_p95_ratio_max']}"
    if rec["flux_vs_orig_max"] > 3.50:
        return rec, False, f"flux_vs_orig_outlier:{rec['flux_vs_orig_max']}"

    # 5. Muaalem v3.2 Diagnostic Screening (strictly diagnostic, not ground truth)
    orig_diag = aligner.decode_greedy_phonemes(orig_wave, sr=sr)
    proc_diag = aligner.decode_greedy_phonemes(proc_wave, sr=sr)
    crop_ph = str(rec["crop_phonemes"])
    m_off = int(rec["meem_char_offset_in_crop"])

    orig_junc, orig_cer = align_junction_and_context_cer(crop_ph, orig_diag["greedy_phonemes"], m_off)
    proc_junc, proc_cer = align_junction_and_context_cer(crop_ph, proc_diag["greedy_phonemes"], m_off)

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

    from quran_muaalem.modeling.vocab import SIFAT_ATTR_TO_ARABIC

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

    # 6. Honest screening classification pending human listening
    borderline = (
        rec["flux_vs_orig_max"] > 2.8
        or rec["jump_ratio_max"] > 1.1
        or (delta_f0 is not None and abs(float(delta_f0)) > 1.3)
    )

    if rec["label"] == "Correct":
        if borderline:
            rec["actual_pronunciation"] = "Izhar_Shafawi_borderline_pending_human_listen"
            rec["validation_status"] = "manual_review_borderline_acoustics"
        else:
            rec["actual_pronunciation"] = "Izhar_Shafawi_screened_pending_human_listen"
            rec["validation_status"] = "screen_pass_pending_human_listen"
    else:
        shifted_from_izhar = (
            ("۾" in proc_junc)
            or ("م" not in proc_junc)
            or (proc_junc.count("م") >= 2)
            or (proc_p_ikhfa_max >= 0.25)
            or (proc_rikhw_mean > proc_bet_mean)
        )
        if borderline:
            rec["actual_pronunciation"] = "Ikhfa_Shafawi_borderline_pending_human_listen"
            rec["validation_status"] = "manual_review_borderline_acoustics"
        elif shifted_from_izhar:
            rec["actual_pronunciation"] = "Ikhfa_Shafawi_screened_pending_human_listen"
            rec["validation_status"] = "screen_pass_pending_human_listen"
        else:
            rec["actual_pronunciation"] = "Ikhfa_Shafawi_muaalem_heard_izhar_pending_human_listen"
            rec["validation_status"] = "manual_review_muaalem_still_heard_izhar"

    return rec, True, "ok"


def validate_matched_pair(
    corr_rec: dict,
    inc_rec: dict,
    aligner: MuaalemForcedAligner,
) -> tuple[dict, dict, bool, str]:
    """Atomically validate a matched Correct <-> Incorrect pair."""
    c_val, c_ok, c_reason = validate_sample(corr_rec, aligner)
    if not c_ok:
        return c_val, dict(inc_rec), False, f"correct:{c_reason}"

    i_val, i_ok, i_reason = validate_sample(inc_rec, aligner)
    if not i_ok:
        return c_val, i_val, False, f"incorrect:{i_reason}"

    lock_fields = [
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
    for f in lock_fields:
        if c_val[f] != i_val[f]:
            return c_val, i_val, False, f"pair_identity_mismatch:{f}"

    # Triple-way bitwise PCM16 exactness: Correct == Incorrect == orig_crop outside splice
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


def _paired_metric_stats(corr: pd.DataFrame, inc: pd.DataFrame, metrics: list[str]) -> dict:
    """Compute Correct/Incorrect mean, median, Mann-Whitney U, and paired Wilcoxon p-values."""
    out: dict = {}
    for m in metrics:
        c_vals = pd.to_numeric(corr[m], errors="coerce").values
        i_vals = pd.to_numeric(inc[m], errors="coerce").values
        valid_mask = np.isfinite(c_vals) & np.isfinite(i_vals)
        cv = c_vals[valid_mask]
        iv = i_vals[valid_mask]

        mw_p = None
        wx_p = None
        if len(cv) >= 2:
            _, p_mw = mannwhitneyu(cv, iv, alternative="two-sided")
            mw_p = round(float(p_mw), 4)
            diffs = cv - iv
            if np.any(diffs != 0):
                try:
                    _, p_wx = wilcoxon(cv, iv, zero_method="wilcox")
                    wx_p = round(float(p_wx), 4)
                except Exception:
                    wx_p = None
            else:
                wx_p = 1.0

        out[m] = {
            "correct_mean": round(float(np.mean(cv)), 3) if len(cv) else None,
            "correct_median": round(float(np.median(cv)), 3) if len(cv) else None,
            "incorrect_mean": round(float(np.mean(iv)), 3) if len(iv) else None,
            "incorrect_median": round(float(np.median(iv)), 3) if len(iv) else None,
            "mann_whitney_p": mw_p,
            "paired_wilcoxon_p": wx_p,
        }
    return out


def compute_artifact_parity_report(df: pd.DataFrame) -> dict:
    """Separate editing-artifact parity tests from genuine Tajweed phonetic separation."""
    work = df.copy()
    work["abs_delta_f0_semitones"] = pd.to_numeric(work["delta_f0_semitones"], errors="coerce").abs()
    corr = work[work["label"] == "Correct"].sort_values("pair_id").reset_index(drop=True)
    inc = work[work["label"] == "Incorrect"].sort_values("pair_id").reset_index(drop=True)

    artifact_metrics = [
        "jump_ratio_max",
        "flux_p95_ratio_max",
        "flux_vs_orig_max",
        "gain_applied",
        "left_phase_corr",
        "right_phase_corr",
        "proc_context_cer",
        "rms_dbfs",
        "abs_delta_f0_semitones",
    ]
    tajweed_metrics = [
        "donor_meem_dur_ms",
        "meem_centroid_proc_hz",
        "meem_band500_2000_proc",
        "duration",
    ]
    return {
        "editing_artifact_parity": _paired_metric_stats(corr, inc, artifact_metrics),
        "genuine_tajweed_contrast": _paired_metric_stats(corr, inc, tajweed_metrics),
    }


def build_paired_listening_comparisons_and_html(
    df: pd.DataFrame,
    comparisons_dir: Path,
    html_path: Path,
) -> dict[str, str]:
    """Build 1 unified A/B/C comparison WAV per matched pair and a paired HTML dashboard."""
    comparisons_dir.mkdir(parents=True, exist_ok=True)
    pause = np.zeros(int(0.5 * TARGET_SR), dtype=np.float32)
    pair_to_comp: dict[str, str] = {}
    rows_html: list[str] = []
    report_dir = html_path.parent

    def rel(p_str: str) -> str:
        try:
            p_rel = Path(p_str).resolve().relative_to(report_dir.parent.resolve()).as_posix()
            return f"../{p_rel}"
        except Exception:
            return Path(p_str).as_uri()

    for pair_id, grp in df.groupby("pair_id", sort=True):
        c_row = grp[grp["label"] == "Correct"].iloc[0]
        i_row = grp[grp["label"] == "Incorrect"].iloc[0]

        orig_w, _ = sf.read(c_row["orig_crop_path"], dtype="float32")
        corr_w, _ = sf.read(c_row["audio_path"], dtype="float32")
        inc_w, _ = sf.read(i_row["audio_path"], dtype="float32")

        combined = np.concatenate([orig_w, pause, corr_w, pause, inc_w]).astype(np.float32)
        comp_path = comparisons_dir / f"{pair_id}_compare.wav"
        sf.write(comp_path, combined, TARGET_SR, subtype="PCM_16")
        pair_to_comp[str(pair_id)] = str(comp_path)

        c_status = str(c_row["validation_status"])
        i_status = str(i_row["validation_status"])
        c_cls = "ok" if c_status.startswith("screen_pass") else "warn"
        i_cls = "ok" if i_status.startswith("screen_pass") else "warn"

        rows_html.append(
            f"""
            <tr>
              <td><strong>{html.escape(str(pair_id))}</strong><br><small>{html.escape(str(c_row['sample_type']))}</small><br>
                  <small>C&harr;I Pref/Suff diff: <code>{c_row['prefix_max_abs_diff_int16']}/{c_row['suffix_max_abs_diff_int16']}</code></small><br>
                  <small>vs Orig diff: <code>{c_row['prefix_vs_orig_max_abs_diff_int16']}/{c_row['suffix_vs_orig_max_abs_diff_int16']}</code></small><br>
                  <small>Exact: {c_row['prefix_exact_samples_matched']}+{c_row['suffix_exact_samples_matched']} smp</small></td>
              <td>{html.escape(str(c_row['source_reader']))}<br><small>moshaf {html.escape(str(c_row['moshaf_id']))}</small></td>
              <td dir="rtl" style="font-size:1.1em">{html.escape(str(c_row['word_uthmani']))} {html.escape(str(c_row['next_word_uthmani']))}<br>
                  <small>Target: {html.escape(str(c_row['source_ayah']))} | prev2=<code>{html.escape(str(c_row['target_prev2_ph']))}</code> | next={html.escape(str(c_row['next_letter']))}</small><br>
                  <small>Tgt Izhar: {c_row['target_meem_dur_ms']} ms ({c_row['target_speaking_rate_pps']} ph/s) | Orig cent={c_row['meem_centroid_orig_hz']} Hz</small></td>
              <td><span class="badge {c_cls}">{html.escape(c_status)}</span><br>
                  Donor: {html.escape(str(c_row['donor_ayah']))} (next={html.escape(str(c_row['donor_next_letter']))})<br>
                  Dur: {c_row['donor_meem_dur_ms']} ms | &Delta;F0: {c_row['delta_f0_semitones']} st | &Delta;rate: {c_row['delta_speaking_rate_pps']} ph/s<br>
                  Phase corr: {c_row['left_phase_corr']}/{c_row['right_phase_corr']} | Gain: {c_row['gain_applied']}<br>
                  Jump: {c_row['jump_ratio_max']} | FluxP95: {c_row['flux_p95_ratio_max']} | FluxOrig: {c_row['flux_vs_orig_max']}<br>
                  Cent: {c_row['meem_centroid_orig_hz']} &rarr; {c_row['meem_centroid_proc_hz']} Hz<br>
                  Muaalem: <code>{html.escape(str(c_row['muaalem_orig_junction']))}</code> &rarr; <code>{html.escape(str(c_row['muaalem_proc_junction']))}</code> (p_م={c_row['proc_p_meem_max']})</td>
              <td><span class="badge {i_cls}">{html.escape(i_status)}</span><br>
                  Donor: {html.escape(str(i_row['donor_ayah']))} (Baa margin: {i_row['donor_baa_margin_ms']} ms)<br>
                  Dur: {i_row['donor_meem_dur_ms']} ms ({i_row['donor_ghunnah_ratio']}&times;) | &Delta;F0: {i_row['delta_f0_semitones']} st | &Delta;rate: {i_row['delta_speaking_rate_pps']} ph/s<br>
                  Phase corr: {i_row['left_phase_corr']}/{i_row['right_phase_corr']} | Gain: {i_row['gain_applied']}<br>
                  Jump: {i_row['jump_ratio_max']} | FluxP95: {i_row['flux_p95_ratio_max']} | FluxOrig: {i_row['flux_vs_orig_max']}<br>
                  Cent: {i_row['meem_centroid_orig_hz']} &rarr; {i_row['meem_centroid_proc_hz']} Hz<br>
                  Muaalem: <code>{html.escape(str(i_row['muaalem_orig_junction']))}</code> &rarr; <code>{html.escape(str(i_row['muaalem_proc_junction']))}</code> (p_م={i_row['proc_p_meem_max']}, p_۾={i_row['proc_p_ikhfa_max']}, p_ب={i_row['proc_p_baa_max']})</td>
              <td><b>A/B/C Compare (Orig &rarr; Correct &rarr; Incorrect):</b><br><audio controls preload="none" src="{html.escape(rel(str(comp_path)))}"></audio><br>
                  <b>Original Crop:</b><br><audio controls preload="none" src="{html.escape(rel(str(c_row['orig_crop_path'])))}"></audio><br>
                  <b>Correct (Cross-Ayah Izhar):</b><br><audio controls preload="none" src="{html.escape(rel(str(c_row['audio_path'])))}"></audio><br>
                  <b>Incorrect (Cross-Ayah Ikhfa):</b><br><audio controls preload="none" src="{html.escape(rel(str(i_row['audio_path'])))}"></audio><br>
                  <b>Izhar / Ikhfa Donors:</b><br><audio controls preload="none" src="{html.escape(rel(str(c_row['extracted_donor_path'])))}"></audio><br><audio controls preload="none" src="{html.escape(rel(str(i_row['extracted_donor_path'])))}"></audio></td>
            </tr>
            """
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Muaalem Stage 3 Matched-Pair Listening Review (10 Pairs / 20 Samples)</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 20px; background: #fafafa; color: #222; }}
  table {{ border-collapse: collapse; width: 100%; background: #fff; font-size: 13px; }}
  th, td {{ border: 1px solid #ddd; padding: 8px; vertical-align: top; text-align: left; }}
  th {{ background: #1e293b; color: #fff; position: sticky; top: 0; }}
  .badge {{ display: inline-block; padding: 2px 6px; border-radius: 4px; font-size: 11px; margin-bottom: 4px; }}
  .ok {{ background: #dcfce7; color: #166534; }}
  .warn {{ background: #fef3c7; color: #92400e; }}
  audio {{ width: 245px; height: 28px; margin: 2px 0; }}
</style>
</head>
<body>
<h1>Muaalem Synthetic Tajweed Dataset — Stage 3 Matched-Pair Listening Review</h1>
<p>Every row is one strictly matched minimal pair (same reciter, moshaf, source Ayah, crop, and triple-way bitwise-identical prefix/suffix vs Original outside the 20 ms centered Meem crossfades).<br>
<b>A/B/C Compare WAV order:</b> <code>[Original Unedited] &rarr; 0.5s &rarr; [Correct Cross-Ayah Izhar] &rarr; 0.5s &rarr; [Incorrect Cross-Ayah Ikhfa]</code>.</p>
<table>
  <thead>
    <tr>
      <th>Pair ID &amp; Exactness</th>
      <th>Reciter</th>
      <th>Target Context</th>
      <th>Correct Member (Cross-Ayah Izhar)</th>
      <th>Incorrect Member (Cross-Ayah Ikhfa)</th>
      <th>Listening Players</th>
    </tr>
  </thead>
  <tbody>
    {''.join(rows_html)}
  </tbody>
</table>
</body>
</html>
"""
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(doc, encoding="utf-8")
    return pair_to_comp
