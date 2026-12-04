"""Acoustic boundary extraction, phonetic context helpers, centered Hann splicing, and cropping."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from align_audio import TARGET_SR, snap_to_zero_crossing

ARTIC_CLASS_MAP: dict[str, str] = {
    "ب": "labial",
    "م": "labial",
    "و": "labial",
    "ف": "labial",
    "ت": "coronal_stop",
    "د": "coronal_stop",
    "ط": "coronal_stop",
    "ض": "coronal_stop",
    "ث": "coronal_fric",
    "ذ": "coronal_fric",
    "ظ": "coronal_fric",
    "س": "coronal_fric",
    "ز": "coronal_fric",
    "ص": "coronal_fric",
    "ل": "liquid_nasal",
    "ن": "liquid_nasal",
    "ر": "liquid_nasal",
    "ج": "palatal",
    "ش": "palatal",
    "ي": "palatal",
    "ى": "palatal",
    "ك": "velar_uvular",
    "ق": "velar_uvular",
    "خ": "guttural",
    "غ": "guttural",
    "ح": "guttural",
    "ع": "guttural",
    "ه": "guttural",
    "ء": "guttural",
    "أ": "guttural",
    "إ": "guttural",
    "آ": "guttural",
    "ؤ": "guttural",
    "ئ": "guttural",
    "ا": "guttural",
}

SONORANT_NEXT_LETTERS = {"ن", "ل", "ر", "و", "ي"}


def get_artic_class(letter: str) -> str:
    """Return coarse articulatory place/manner class for an Arabic letter."""
    return ARTIC_CLASS_MAP.get(str(letter).strip(), "other")


def extract_prev2_phonemes(phonemes_nospace: str, phoneme_idx: int) -> str:
    """Return the 2 phonemes immediately preceding the target Meem."""
    idx = int(phoneme_idx)
    return str(phonemes_nospace)[max(0, idx - 2) : idx]


def compute_speaking_rate_pps(phonemes_nospace: str, duration_sec: float) -> float:
    """Compute utterance speaking rate in reference phonemes per second."""
    return round(len(str(phonemes_nospace)) / max(0.2, float(duration_sec)), 3)


def tempo_target_ikhfa_ms(target_speaking_rate_pps: float) -> tuple[float, float]:
    """Compute natural Murattal tempo-adapted (min_ms, max_ms) range for pure 2-harakah Ikhfa."""
    max_ms = float(np.clip(3500.0 / max(1.0, float(target_speaking_rate_pps)), 420.0, 620.0))
    return (320.0, round(max_ms, 1))


def compute_extended_features(
    wave: np.ndarray,
    sr: int = TARGET_SR,
    win_ms: float = 20.0,
    hop_ms: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute short-time RMS (dBFS), sub-band ratios (<500/<600/<1000/>2000 Hz), and centroid."""
    win_len = max(64, int(round(sr * win_ms / 1000.0)))
    hop_len = max(16, int(round(sr * hop_ms / 1000.0)))
    if len(wave) < win_len:
        pad = np.pad(wave, (0, win_len - len(wave)))
        frames = pad[None, :]
    else:
        n_frames = 1 + (len(wave) - win_len) // hop_len
        idx = np.arange(win_len)[None, :] + (np.arange(n_frames) * hop_len)[:, None]
        frames = wave[idx]

    window = np.hanning(win_len).astype(np.float32)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)) + 1e-12
    rms_db = 20.0 * np.log10(rms)

    spec = np.abs(np.fft.rfft(frames * window[None, :], axis=1)) ** 2
    freqs = np.fft.rfftfreq(win_len, d=1.0 / sr)
    tot = np.sum(spec, axis=1) + 1e-12
    low500 = np.sum(spec[:, freqs <= 500.0], axis=1) / tot
    low600 = np.sum(spec[:, freqs <= 600.0], axis=1) / tot
    low1000 = np.sum(spec[:, freqs <= 1000.0], axis=1) / tot
    hi2k = np.sum(spec[:, freqs >= 2000.0], axis=1) / tot
    centroid = np.sum(spec * freqs[None, :], axis=1) / tot
    times = (np.arange(len(rms_db)) * hop_len + win_len / 2.0) / float(sr)
    return times, rms_db, low500, low600, low1000, hi2k, centroid


def compute_short_time_features(
    wave: np.ndarray,
    sr: int = TARGET_SR,
    win_ms: float = 20.0,
    hop_ms: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute short-time RMS (dBFS), <600 Hz & <1000 Hz nasal ratios, and centroid."""
    times, rms_db, _, low600, low1000, _, centroid = compute_extended_features(
        wave, sr=sr, win_ms=win_ms, hop_ms=hop_ms
    )
    return times, rms_db, low600, low1000, centroid


def estimate_f0_hz(wave: np.ndarray, sr: int = TARGET_SR) -> float:
    """Estimate median fundamental frequency F0 (Hz) across voiced frames via YIN."""
    if len(wave) < 400:
        return float("nan")
    frame_len = min(1024, len(wave))
    if frame_len % 2 == 1:
        frame_len -= 1
    hop_len = min(160, max(32, frame_len // 4))
    try:
        f0 = librosa.yin(
            wave.astype(np.float32),
            fmin=65.0,
            fmax=380.0,
            sr=sr,
            frame_length=frame_len,
            hop_length=hop_len,
        )
    except Exception:
        return float("nan")
    _, rms_db, _, _, _ = compute_short_time_features(wave, sr=sr, win_ms=20.0, hop_ms=10.0)
    if np.max(rms_db) < -45.0:
        return float("nan")
    valid = f0[np.isfinite(f0) & (f0 > 70.0) & (f0 < 360.0)]
    if len(valid) == 0:
        return float("nan")
    return float(np.median(valid))


def compute_region_spectral_metrics(
    wave: np.ndarray,
    s0: int,
    s1: int,
    sr: int = TARGET_SR,
) -> dict:
    """Compute global spectral centroid, nasal low-band ratios, and 500-2000 Hz resonance ratio."""
    lo = max(0, int(s0))
    hi = min(len(wave), int(s1))
    seg = wave[lo:hi]
    if len(seg) < 64:
        return {
            "centroid_hz": 0.0,
            "low600_ratio": 0.0,
            "low1000_ratio": 0.0,
            "band500_2000_ratio": 0.0,
        }
    win = np.hanning(len(seg))
    sp = np.abs(np.fft.rfft(seg * win)) ** 2
    fr = np.fft.rfftfreq(len(seg), d=1.0 / sr)
    tot = float(np.sum(sp)) + 1e-12
    return {
        "centroid_hz": round(float(np.sum(sp * fr) / tot), 1),
        "low600_ratio": round(float(np.sum(sp[fr <= 600.0]) / tot), 4),
        "low1000_ratio": round(float(np.sum(sp[fr <= 1000.0]) / tot), 4),
        "band500_2000_ratio": round(float(np.sum(sp[(fr >= 500.0) & (fr <= 2000.0)]) / tot), 4),
    }


def _compute_segment_forensic_stats(wave: np.ndarray, s0: int, s1: int, sr: int = TARGET_SR) -> dict:
    """Summarize start/mid/tail energy, hi-freq vowel bleed, and spectral stability of a segment."""
    seg = wave[s0:s1]
    seg_rms = float(20.0 * np.log10(np.sqrt(np.mean(seg.astype(np.float64) ** 2)) + 1e-12))
    spec_stats = compute_region_spectral_metrics(wave, s0, s1, sr=sr)

    _, rms_db, _, _, _, hi2k, centroid = compute_extended_features(seg, sr=sr, win_ms=20.0, hop_ms=5.0)
    n_frm = len(rms_db)
    if n_frm >= 6:
        k = max(2, min(6, n_frm // 4))
        mid_sl = slice(k, n_frm - k) if n_frm > 2 * k else slice(0, n_frm)
        start_mid_rms_diff = float(np.median(rms_db[:k]) - np.median(rms_db[mid_sl]))
        tail_mid_rms_diff = float(np.median(rms_db[-k:]) - np.median(rms_db[mid_sl]))
        tail_mid_cent_diff = float(np.median(centroid[-k:]) - np.median(centroid[mid_sl]))
        interior_cent_std = float(np.std(centroid[mid_sl]))
        start_hi2k = float(np.median(hi2k[:k]))
        mid_hi2k = float(np.median(hi2k[mid_sl]))
    else:
        start_mid_rms_diff = 0.0
        tail_mid_rms_diff = 0.0
        tail_mid_cent_diff = 0.0
        interior_cent_std = float(np.std(centroid)) if n_frm > 0 else 0.0
        start_hi2k = float(np.median(hi2k)) if n_frm > 0 else 0.0
        mid_hi2k = start_hi2k

    return {
        "rms_db": round(seg_rms, 2),
        **spec_stats,
        "start_mid_rms_diff_db": round(start_mid_rms_diff, 2),
        "tail_mid_rms_diff_db": round(tail_mid_rms_diff, 2),
        "tail_mid_cent_diff_hz": round(tail_mid_cent_diff, 1),
        "interior_cent_std_hz": round(interior_cent_std, 1),
        "start_hi2k": round(start_hi2k, 4),
        "mid_hi2k": round(mid_hi2k, 4),
    }


def _frame_at_time(times: np.ndarray, t_sec: float) -> int:
    return int(np.argmin(np.abs(times - t_sec)))


def detect_izhar_acoustic_bounds(
    wave: np.ndarray,
    sr: int,
    align_dict: dict,
) -> dict:
    """Locate full clean Izhar Meem boundaries excluding preceding vowel bleed and stubs."""
    prev_end = align_dict.get("prev_end_sec")
    m_start = align_dict["meem_start_sec_raw"]
    m_end = align_dict["meem_end_sec_raw"]
    next_start = align_dict.get("next_start_sec")
    next_ph = str(align_dict.get("next_phoneme") or "")

    if prev_end is None or next_start is None:
        return {"valid": False, "reason": "missing_neighbor_anchor"}

    times, rms_db, _, _, low1000, hi2k, centroid = compute_extended_features(
        wave, sr=sr, win_ms=20.0, hop_ms=5.0
    )
    anchor_lo = _frame_at_time(times, max(0.0, m_start - 0.010))
    anchor_hi = max(anchor_lo, _frame_at_time(times, m_end + 0.010))
    med_rms = float(np.median(rms_db[anchor_lo : anchor_hi + 1]))
    med_l10 = float(np.median(low1000[anchor_lo : anchor_hi + 1]))
    med_hi2k = float(np.median(hi2k[anchor_lo : anchor_hi + 1]))
    med_cent = float(np.median(centroid[anchor_lo : anchor_hi + 1]))

    i0 = _frame_at_time(times, m_start)
    i1 = max(i0, _frame_at_time(times, m_end))
    hi2k_cap = max(0.06, med_hi2k + 0.035)
    l10_min = max(0.75, med_l10 - 0.12)
    cent_cap = max(620.0, med_cent + 160.0)

    def is_clean_izhar_left(fi: int) -> bool:
        return (
            rms_db[fi] <= med_rms + 2.2
            and rms_db[fi] >= med_rms - 6.0
            and hi2k[fi] <= hi2k_cap
            and low1000[fi] >= l10_min
            and centroid[fi] <= cent_cap
        )

    left_lim = max(0.02, prev_end - 0.005, m_start - 0.075)
    ilo = _frame_at_time(times, left_lim)
    t_start = m_start
    if not is_clean_izhar_left(i0):
        fwd_hi = min(i1, _frame_at_time(times, m_start + 0.025))
        for fi in range(i0, fwd_hi + 1):
            if is_clean_izhar_left(fi):
                t_start = float(times[fi])
                break
    else:
        for fi in range(i0, ilo - 1, -1):
            if is_clean_izhar_left(fi):
                t_start = float(times[fi])
            else:
                break

    right_ext = 0.055 if next_ph in SONORANT_NEXT_LETTERS else 0.075
    right_lim = min(len(wave) / float(sr) - 0.02, next_start - 0.015, m_end + right_ext)
    ihi = max(i1, _frame_at_time(times, right_lim))
    t_end = m_end
    for fi in range(i1, ihi + 1):
        ok = (
            med_rms - 6.5 <= rms_db[fi] <= med_rms + 3.0
            and low1000[fi] >= l10_min
            and hi2k[fi] <= hi2k_cap
            and centroid[fi] <= cent_cap
        )
        if ok:
            t_end = float(times[fi])
        else:
            break

    s0 = snap_to_zero_crossing(wave, int(round(t_start * sr)), max_shift_samples=128)
    s1 = snap_to_zero_crossing(wave, int(round(t_end * sr)), max_shift_samples=128)
    dur_ms = (s1 - s0) * 1000.0 / sr
    if s1 <= s0 or dur_ms < 80.0 or dur_ms > 220.0:
        return {"valid": False, "reason": f"izhar_duration_out_of_range:{dur_ms:.1f}ms"}

    f0_lo = max(0, s0 - int(0.080 * sr))
    f0_hi = min(len(wave), s1 + int(0.020 * sr))
    f0_hz = estimate_f0_hz(wave[f0_lo:f0_hi], sr=sr)
    fstats = _compute_segment_forensic_stats(wave, s0, s1, sr=sr)

    return {
        "valid": True,
        "reason": "ok",
        "start_sample": int(s0),
        "end_sample": int(s1),
        "start_sec": round(s0 / sr, 4),
        "end_sec": round(s1 / sr, 4),
        "duration_ms": round(dur_ms, 2),
        "f0_hz": round(f0_hz, 2) if np.isfinite(f0_hz) else None,
        **fstats,
    }


def detect_ikhfa_acoustic_bounds(
    wave: np.ndarray,
    sr: int,
    align_dict: dict,
    target_dur_range_ms: tuple[float, float] = (320.0, 560.0),
) -> dict:
    """Extract pure steady-state Ikhfa ghunnah without vowel bleed or pre-'ب' closure."""
    prev_end = align_dict.get("prev_end_sec")
    m_start = align_dict["meem_start_sec_raw"]
    m_end = align_dict["meem_end_sec_raw"]
    next_start = align_dict.get("next_start_sec")
    next_ph = align_dict.get("next_phoneme")

    if prev_end is None or next_start is None:
        return {"valid": False, "reason": "missing_neighbor_anchor"}
    if next_ph != "ب":
        return {"valid": False, "reason": f"donor_next_phoneme_not_baa:{next_ph}"}

    times, rms_db, low500, _, low1000, hi2k, centroid = compute_extended_features(
        wave, sr=sr, win_ms=20.0, hop_ms=5.0
    )
    i0 = _frame_at_time(times, m_start)
    i1 = max(i0 + 2, _frame_at_time(times, m_end))
    i_ref0 = min(i1, _frame_at_time(times, m_start + 0.020))

    med_rms = float(np.median(rms_db[i_ref0 : i1 + 1]))
    med_l5 = float(np.median(low500[i_ref0 : i1 + 1]))
    med_l10 = float(np.median(low1000[i_ref0 : i1 + 1]))
    med_hi2k = float(np.median(hi2k[i_ref0 : i1 + 1]))
    med_cent = float(np.median(centroid[i_ref0 : i1 + 1]))

    def is_clean_nasal(fi: int) -> bool:
        return (
            (med_rms - 5.5 <= rms_db[fi] <= med_rms + 2.2)
            and (low1000[fi] >= max(0.75, med_l10 - 0.12))
            and (hi2k[fi] <= max(0.06, med_hi2k + 0.035))
            and (centroid[fi] <= max(700.0, med_cent + 160.0))
        )

    d_start = m_start
    if not is_clean_nasal(i0):
        i_fwd_max = min(i1, _frame_at_time(times, m_start + 0.040))
        for fi in range(i0, i_fwd_max + 1):
            if is_clean_nasal(fi):
                d_start = float(times[fi])
                break
    else:
        min_left = max(0.02, prev_end + 0.025, m_start - 0.035)
        idx_l0 = _frame_at_time(times, min_left)
        for fi in range(i0, idx_l0 - 1, -1):
            if is_clean_nasal(fi):
                d_start = float(times[fi])
            else:
                break

    # Enforce >= 120 ms safety buffer before CTC 'ب' AND stop at pre-Baa bilabial closure
    hard_cap = min(len(wave) / float(sr) - 0.03, next_start - 0.120)
    if hard_cap <= d_start + 0.300:
        return {"valid": False, "reason": "donor_insufficient_gap_before_baa_120ms"}

    idx_r0 = min(i1, _frame_at_time(times, hard_cap))
    idx_r1 = _frame_at_time(times, hard_cap)
    stop_time = float(times[idx_r0])
    misses = 0
    for fi in range(idx_r0, idx_r1 + 1):
        bilabial_closing = low500[fi] > max(0.95, med_l5 + 0.10) and centroid[fi] < (med_cent - 110.0)
        ok = (
            rms_db[fi] >= med_rms - 5.5
            and low1000[fi] >= max(0.74, med_l10 - 0.13)
            and centroid[fi] <= max(700.0, med_cent + 160.0)
            and not bilabial_closing
        )
        if ok:
            stop_time = float(times[fi])
            misses = 0
        else:
            misses += 1
            if misses >= 2:
                break

    d_end_safe = min(hard_cap, stop_time) - 0.015
    natural_dur_ms = (d_end_safe - d_start) * 1000.0
    if natural_dur_ms < 320.0:
        return {"valid": False, "reason": f"donor_ghunnah_too_short:{natural_dur_ms:.1f}ms"}

    return _finalize_ikhfa_slice(
        wave=wave,
        sr=sr,
        d_start_raw_sec=float(d_start),
        d_end_safe_sec=float(d_end_safe),
        next_start_sec=float(next_start),
        target_dur_range_ms=target_dur_range_ms,
    )


def _finalize_ikhfa_slice(
    wave: np.ndarray,
    sr: int,
    d_start_raw_sec: float,
    d_end_safe_sec: float,
    next_start_sec: float,
    target_dur_range_ms: tuple[float, float],
) -> dict:
    """Snap [d_start_raw_sec .. min(d_end_safe_sec, cap)] and compute forensic acoustic metrics."""
    natural_dur_ms = (d_end_safe_sec - d_start_raw_sec) * 1000.0
    max_ms = float(target_dur_range_ms[1])
    trimmed = natural_dur_ms > max_ms
    d_end = d_start_raw_sec + (max_ms / 1000.0) if trimmed else d_end_safe_sec

    s0 = snap_to_zero_crossing(wave, int(round(d_start_raw_sec * sr)), max_shift_samples=128)
    s1 = snap_to_zero_crossing(wave, int(round(d_end * sr)), max_shift_samples=128)
    extracted_dur_ms = (s1 - s0) * 1000.0 / sr
    baa_margin_ms = (next_start_sec - (s1 / sr)) * 1000.0
    if extracted_dur_ms < float(target_dur_range_ms[0]) or baa_margin_ms < 120.0:
        return {
            "valid": False,
            "reason": f"donor_post_trim_invalid:dur={extracted_dur_ms:.1f}ms,baa_margin={baa_margin_ms:.1f}ms",
        }

    f0_hz = estimate_f0_hz(wave[s0:s1], sr=sr)
    fstats = _compute_segment_forensic_stats(wave, s0, s1, sr=sr)

    return {
        "valid": True,
        "reason": "ok",
        "start_sample": int(s0),
        "end_sample": int(s1),
        "start_sec": round(s0 / sr, 4),
        "end_sec": round(s1 / sr, 4),
        "d_start_raw_sec": float(d_start_raw_sec),
        "d_end_safe_sec": float(d_end_safe_sec),
        "next_start_sec": float(next_start_sec),
        "natural_dur_ms": round(natural_dur_ms, 2),
        "duration_ms": round(extracted_dur_ms, 2),
        "duration_trimmed": bool(trimmed),
        "baa_margin_ms": round(baa_margin_ms, 2),
        "f0_hz": round(f0_hz, 2) if np.isfinite(f0_hz) else None,
        **fstats,
    }


def trim_ikhfa_bounds_for_target(
    wave: np.ndarray,
    sr: int,
    donor_bounds: dict,
    next_start_sec: float | None,
    target_speaking_rate_pps: float,
) -> dict:
    """Trim an already-aligned Ikhfa donor's safe span to match a specific target speaking tempo."""
    if not donor_bounds.get("valid"):
        return dict(donor_bounds)
    nxt = float(next_start_sec) if next_start_sec is not None else float(donor_bounds["next_start_sec"])
    return _finalize_ikhfa_slice(
        wave=wave,
        sr=sr,
        d_start_raw_sec=float(donor_bounds["d_start_raw_sec"]),
        d_end_safe_sec=float(donor_bounds["d_end_safe_sec"]),
        next_start_sec=nxt,
        target_dur_range_ms=tempo_target_ikhfa_ms(target_speaking_rate_pps),
    )


def phase_aligned_hann_crossfade(
    a: np.ndarray,
    b: np.ndarray,
    sr: int = TARGET_SR,
    cf_ms: float = 20.0,
    max_lag_ms: float = 10.0,
) -> tuple[np.ndarray, int, int, float]:
    """Concatenate `a` and `b` keeping `a[:-cf]` fixed and phase-aligning `b` start."""
    cf = 2 * (min(int(round(sr * cf_ms / 1000.0)), len(a) // 3, len(b) // 3) // 2)
    if cf < 8:
        out = np.concatenate([a, b]).astype(np.float32)
        return out, len(a), 0, 1.0

    max_lag = min(int(round(sr * max_lag_ms / 1000.0)), max(0, len(b) - cf - 1))
    ref = a[-cf:].astype(np.float64)
    ref_norm = float(np.linalg.norm(ref)) + 1e-12

    best_lag = 0
    best_corr = -1e9
    for lag in range(0, max_lag + 1):
        cand = b[lag : lag + cf].astype(np.float64)
        cand_norm = float(np.linalg.norm(cand)) + 1e-12
        corr = float(np.dot(ref, cand)) / (ref_norm * cand_norm)
        if corr > best_corr:
            best_corr = corr
            best_lag = lag

    b_al = b[best_lag:]
    t = np.linspace(0.0, np.pi, cf, dtype=np.float32)
    fade_out = 0.5 * (1.0 + np.cos(t))
    fade_in = 1.0 - fade_out
    mid = a[-cf:] * fade_out + b_al[:cf] * fade_in
    out = np.concatenate([a[:-cf], mid, b_al[cf:]]).astype(np.float32)
    join_sample = len(a) - cf // 2
    return out, int(join_sample), int(best_lag), round(float(best_corr), 4)


def phase_aligned_hann_crossfade_trim_left(
    a: np.ndarray,
    b: np.ndarray,
    min_a_len: int,
    sr: int = TARGET_SR,
    cf_ms: float = 20.0,
    max_lag_ms: float = 10.0,
) -> tuple[np.ndarray, int, int, float]:
    """Concatenate `a` and `b` keeping `b[cf:]` fixed and phase-trimming `a` tail."""
    cf = 2 * (min(int(round(sr * cf_ms / 1000.0)), (len(a) - min_a_len) // 2, len(b) // 3) // 2)
    if cf < 8:
        out = np.concatenate([a, b]).astype(np.float32)
        return out, len(a), 0, 1.0

    max_lag = min(int(round(sr * max_lag_ms / 1000.0)), max(0, len(a) - min_a_len - cf))
    ref = b[:cf].astype(np.float64)
    ref_norm = float(np.linalg.norm(ref)) + 1e-12

    best_lag = 0
    best_corr = -1e9
    for lag in range(0, max_lag + 1):
        end_a = len(a) - lag
        cand = a[end_a - cf : end_a].astype(np.float64)
        cand_norm = float(np.linalg.norm(cand)) + 1e-12
        corr = float(np.dot(cand, ref)) / (cand_norm * ref_norm)
        if corr > best_corr:
            best_corr = corr
            best_lag = lag

    a_trimmed = a[: len(a) - best_lag]
    t = np.linspace(0.0, np.pi, cf, dtype=np.float32)
    fade_out = 0.5 * (1.0 + np.cos(t))
    fade_in = 1.0 - fade_out
    mid = a_trimmed[-cf:] * fade_out + b[:cf] * fade_in
    out = np.concatenate([a_trimmed[:-cf], mid, b[cf:]]).astype(np.float32)
    join_sample = len(a_trimmed) - cf // 2
    return out, int(join_sample), int(best_lag), round(float(best_corr), 4)


def splice_meem_segment(
    target_wave: np.ndarray,
    ts0: int,
    ts1: int,
    inserted_meem: np.ndarray,
    sr: int = TARGET_SR,
    cf_ms: float = 20.0,
    match_rms: bool = True,
) -> tuple[np.ndarray, dict]:
    """Splice at true Meem boundaries [ts0-half, ts1+half] without leaving closed Izhar stubs."""
    cf = 2 * (int(round(sr * cf_ms / 1000.0)) // 2)
    half = cf // 2
    if ts0 < cf or ts1 + cf > len(target_wave):
        raise ValueError(f"Target boundaries [{ts0}, {ts1}] too close to wave edges (len={len(target_wave)})")

    # Crossfade centered at ts0 and ts1 so target[:ts0-half] and target[ts1+half:] remain bit-exact
    prefix = target_wave[: ts0 + half]
    suffix = target_wave[ts1 - half :]

    # Remove DC offset identically for both classes before RMS matching
    ins = (inserted_meem - np.mean(inserted_meem)).astype(np.float32)

    # Match global RMS strictly against target Meem [ts0:ts1] (excluding loud preceding vowel)
    t_meem = target_wave[ts0:ts1]
    t_rms = float(np.sqrt(np.mean(t_meem.astype(np.float64) ** 2))) + 1e-9
    ins_rms = float(np.sqrt(np.mean(ins.astype(np.float64) ** 2))) + 1e-9
    gain = float(np.clip(t_rms / ins_rms, 0.5, 2.0)) if match_rms else 1.0
    ins_scaled = (ins * gain).astype(np.float32)

    # Symmetric, gentle local edge-RMS continuity ramp (+/- 2.5 dB over 40 ms edges; interior untouched)
    edge_gl = 1.0
    edge_gr = 1.0
    if match_rms and len(ins_scaled) >= 3 * cf and ts0 >= half and ts1 + half <= len(target_wave):
        t_l_rms = float(np.sqrt(np.mean(target_wave[ts0 - half : ts0 + half].astype(np.float64) ** 2))) + 1e-9
        t_r_rms = float(np.sqrt(np.mean(target_wave[ts1 - half : ts1 + half].astype(np.float64) ** 2))) + 1e-9
        i_l_rms = float(np.sqrt(np.mean(ins_scaled[:cf].astype(np.float64) ** 2))) + 1e-9
        i_r_rms = float(np.sqrt(np.mean(ins_scaled[-cf:].astype(np.float64) ** 2))) + 1e-9
        edge_gl = float(np.clip(t_l_rms / i_l_rms, 0.75, 1.33))
        edge_gr = float(np.clip(t_r_rms / i_r_rms, 0.75, 1.33))
        ramp = min(int(round(0.040 * sr)), len(ins_scaled) // 3)
        env = np.ones(len(ins_scaled), dtype=np.float32)
        env[:ramp] = np.linspace(edge_gl, 1.0, ramp, dtype=np.float32)
        env[-ramp:] = np.linspace(1.0, edge_gr, ramp, dtype=np.float32)
        ins_scaled = (ins_scaled * env).astype(np.float32)

    peak = float(np.max(np.abs(ins_scaled))) if len(ins_scaled) > 0 else 0.0
    if peak > 0.95:
        safety = 0.95 / peak
        ins_scaled = (ins_scaled * safety).astype(np.float32)
        gain *= safety

    left_merged, left_join, lag_left, corr_left = phase_aligned_hann_crossfade(
        prefix, ins_scaled, sr=sr, cf_ms=cf_ms, max_lag_ms=10.0
    )
    out_wave, right_join, lag_right, corr_right = phase_aligned_hann_crossfade_trim_left(
        left_merged, suffix, min_a_len=len(prefix), sr=sr, cf_ms=cf_ms, max_lag_ms=10.0
    )

    info = {
        "left_join_sample": int(left_join),
        "right_join_sample": int(right_join),
        "lag_left_samples": int(lag_left),
        "lag_right_samples": int(lag_right),
        "left_phase_corr": float(corr_left),
        "right_phase_corr": float(corr_right),
        "exact_prefix_end_sample": int(ts0 - half),
        "exact_suffix_start_sample": int(ts1 + half),
        "orig_prefix_end_sample": int(ts0 - half),
        "orig_suffix_start_sample": int(ts1 + half),
        "gain_applied": round(float(gain), 4),
        "edge_gain_left": round(float(edge_gl), 4),
        "edge_gain_right": round(float(edge_gr), 4),
        "delta_samples": int(len(out_wave) - len(target_wave)),
        "inserted_dur_ms": round(len(ins_scaled) * 1000.0 / sr, 2),
        "crossfade_ms": cf_ms,
    }
    return out_wave, info


def apply_end_fades(wave: np.ndarray, sr: int = TARGET_SR, fade_ms: float = 15.0) -> np.ndarray:
    """Apply smooth 15 ms cosine fade-in and fade-out on cropped sub-utterance audio."""
    out = wave.copy()
    n_fade = min(int(round(sr * fade_ms / 1000.0)), len(out) // 4)
    if n_fade < 4:
        return out
    t = np.linspace(0.0, np.pi, n_fade, dtype=np.float32)
    fi = 0.5 * (1.0 - np.cos(t))
    fo = 0.5 * (1.0 + np.cos(t))
    out[:n_fade] *= fi
    out[-n_fade:] *= fo
    return out


def compute_crop_window(
    spans: list[dict],
    phonemes_spaced: str,
    phoneme_idx: int,
    phoneme_span_len: int,
    sample_type: str,
    audio_len_samples: int,
    frame_dur: float,
    wave: np.ndarray,
    ts0: int,
    ts1: int,
    sr: int = TARGET_SR,
    cf_ms: float = 20.0,
) -> dict:
    """Compute shared crop window preserving untouched margins outside outer crossfade edges."""
    half = int(round(sr * cf_ms / 1000.0)) // 2
    if sample_type == "ayah_level":
        return {
            "crop_start_sample": 0,
            "crop_end_sample": int(audio_len_samples),
            "crop_phonemes": phonemes_spaced.replace(" ", ""),
            "crop_chunk_range": [0, len(phonemes_spaced.split())],
            "meem_char_offset_in_crop": int(phoneme_idx),
            "prefix_exact_len": int(max(0, ts0 - half)),
            "suffix_exact_len": int(max(0, audio_len_samples - (ts1 + half))),
        }

    chunks = phonemes_spaced.split()
    chunk_spans: list[tuple[int, int, str]] = []
    cur = 0
    for ch in chunks:
        chunk_spans.append((cur, cur + len(ch), ch))
        cur += len(ch)

    target_chunk_idx = 0
    for ci, (cs, ce, _) in enumerate(chunk_spans):
        if cs <= phoneme_idx < ce:
            target_chunk_idx = ci
            break

    n_chunks = len(chunk_spans)
    if sample_type == "word_level":
        lo_c = target_chunk_idx
        hi_c = min(n_chunks - 1, target_chunk_idx + 1)
        if hi_c == lo_c and lo_c > 0:
            lo_c = lo_c - 1
    elif sample_type == "phrase_level":
        lo_c = max(0, target_chunk_idx - 1)
        hi_c = min(n_chunks - 1, target_chunk_idx + 2)
        while (hi_c - lo_c + 1) < min(4, n_chunks):
            if lo_c > 0:
                lo_c -= 1
            elif hi_c < n_chunks - 1:
                hi_c += 1
            else:
                break
    else:
        raise ValueError(f"Unknown sample_type: {sample_type}")

    ns_start = chunk_spans[lo_c][0]
    ns_end = chunk_spans[hi_c][1]
    crop_phonemes = "".join(chunks[lo_c : hi_c + 1])

    pad_samples = int(round(0.090 * sr))
    fade_guard = half + int(round(0.025 * sr))
    raw_s0 = int(round(spans[ns_start]["start"] * frame_dur * sr)) - pad_samples
    raw_s1 = int(round(spans[ns_end - 1]["end"] * frame_dur * sr)) + pad_samples
    raw_s0 = min(raw_s0, ts0 - fade_guard)
    raw_s1 = max(raw_s1, ts1 + fade_guard)

    s0 = snap_to_zero_crossing(wave, max(0, raw_s0), max_shift_samples=160)
    s1 = snap_to_zero_crossing(wave, min(audio_len_samples, raw_s1), max_shift_samples=160)
    s0 = min(s0, max(0, ts0 - fade_guard))
    s1 = max(s1, min(audio_len_samples, ts1 + fade_guard))

    min_samples = int(round(0.90 * sr))
    if (s1 - s0) < min_samples:
        need = min_samples - (s1 - s0)
        s0 = max(0, s0 - need // 2)
        s1 = min(audio_len_samples, s0 + min_samples)

    return {
        "crop_start_sample": int(s0),
        "crop_end_sample": int(s1),
        "crop_phonemes": crop_phonemes,
        "crop_chunk_range": [int(lo_c), int(hi_c + 1)],
        "meem_char_offset_in_crop": int(phoneme_idx - ns_start),
        "prefix_exact_len": int(max(0, (ts0 - half) - s0)),
        "suffix_exact_len": int(max(0, s1 - (ts1 + half))),
    }


def apply_matched_crop_after_splice(
    spliced_wave: np.ndarray,
    crop_info: dict,
    delta_samples: int,
    sample_type: str,
    sr: int = TARGET_SR,
) -> tuple[np.ndarray, int, int]:
    """Apply exact matched crop window on spliced wave accounting for splice delta_samples."""
    s0 = int(crop_info["crop_start_sample"])
    s1 = min(len(spliced_wave), int(crop_info["crop_end_sample"]) + int(delta_samples))
    cropped = spliced_wave[s0:s1]
    if sample_type != "ayah_level":
        cropped = apply_end_fades(cropped, sr=sr, fade_ms=15.0)
    return cropped, int(s0), int(s1)


def build_matched_splice_sample(
    label: str,
    processing_method: str,
    donor_tag: str,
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
    extracted_target_dir: Path,
    extracted_donor_dir: Path,
    cf_ms: float = 20.0,
) -> dict:
    """Apply the identical splice, crop, spectral telemetry, and metadata build for both classes."""
    ts0 = int(target_bounds["start_sample"])
    ts1 = int(target_bounds["end_sample"])
    ds0 = int(donor_bounds["start_sample"])
    ds1 = int(donor_bounds["end_sample"])

    target_meem_seg = target_wave[ts0:ts1].copy()
    donor_seg = donor_wave[ds0:ds1].copy()

    extracted_target_dir.mkdir(parents=True, exist_ok=True)
    extracted_donor_dir.mkdir(parents=True, exist_ok=True)
    target_seg_path = extracted_target_dir / f"{pair_id}_target_izhar.wav"
    donor_seg_path = extracted_donor_dir / f"{sample_id}_{donor_tag}.wav"
    sf.write(target_seg_path, target_meem_seg, TARGET_SR, subtype="PCM_16")
    sf.write(donor_seg_path, donor_seg, TARGET_SR, subtype="PCM_16")

    spliced_wave, splice_info = splice_meem_segment(
        target_wave=target_wave,
        ts0=ts0,
        ts1=ts1,
        inserted_meem=donor_seg,
        sr=TARGET_SR,
        cf_ms=cf_ms,
        match_rms=True,
    )

    orig_spec = compute_region_spectral_metrics(target_wave, ts0, ts1, sr=TARGET_SR)
    proc_spec = compute_region_spectral_metrics(
        spliced_wave, splice_info["left_join_sample"], splice_info["right_join_sample"], sr=TARGET_SR
    )

    proc_cropped, p_s0, _ = apply_matched_crop_after_splice(
        spliced_wave=spliced_wave,
        crop_info=crop_info,
        delta_samples=int(splice_info["delta_samples"]),
        sample_type=sample_type,
        sr=TARGET_SR,
    )

    out_audio_dir.mkdir(parents=True, exist_ok=True)
    proc_path = out_audio_dir / f"{sample_id}.wav"
    sf.write(proc_path, proc_cropped, TARGET_SR, subtype="PCM_16")

    t_f0 = target_bounds.get("f0_hz")
    d_f0 = donor_bounds.get("f0_hz")
    delta_f0 = (
        round(12.0 * math.log2(d_f0 / t_f0), 3)
        if (t_f0 and d_f0 and t_f0 > 0 and d_f0 > 0)
        else None
    )

    t_rate = compute_speaking_rate_pps(str(target_rec["phonemes_nospace"]), float(target_rec["duration_seconds"]))
    d_rate = compute_speaking_rate_pps(str(donor_rec["phonemes_nospace"]), float(donor_rec["duration_seconds"]))
    align_conf = round(
        min(float(target_align["meem_alignment_confidence"]), float(donor_align["meem_alignment_confidence"])),
        4,
    )
    donor_post = donor_align.get("unforced_posteriors_on_window", {})

    return {
        "pair_id": pair_id,
        "sample_id": sample_id,
        "audio_path": str(proc_path),
        "reader_id": int(target_rec["reciter_id"]),
        "surah_number": int(target_rec["sura_idx"]),
        "ayah_number": int(target_rec["aya_idx"]),
        "source_reader": str(target_rec["reciter_english_name"]),
        "source_ayah": f"{target_rec['sura_idx']}:{target_rec['aya_idx']}",
        "donor_reader": str(donor_rec["reciter_english_name"]),
        "donor_ayah": f"{donor_rec['sura_idx']}:{donor_rec['aya_idx']}",
        "target_rule": "Izhar_Shafawi",
        "actual_pronunciation": "pending_validation",
        "label": label,
        "sample_type": sample_type,
        "synthetic": True,
        "original_audio_path": original_audio_path,
        "target_meem_start": target_bounds["start_sec"],
        "target_meem_end": target_bounds["end_sec"],
        "donor_meem_start": donor_bounds["start_sec"],
        "donor_meem_end": donor_bounds["end_sec"],
        "processing_method": processing_method,
        "sample_rate": TARGET_SR,
        "duration": round(len(proc_cropped) / float(TARGET_SR), 4),
        "alignment_confidence": align_conf,
        "validation_status": "pending_validation",
        # Matched pair & rich phonetic context diagnostics
        "moshaf_id": str(target_rec["moshaf_id"]),
        "meem_mokhfah": str(target_rec["meem_mokhfah"]),
        "source_occurrence_id": str(target_rec["occurrence_id"]),
        "donor_occurrence_id": str(donor_rec["occurrence_id"]),
        "word_uthmani": str(target_rec["word_uthmani"]),
        "next_word_uthmani": str(target_rec["next_word_uthmani"]),
        "prev_vowel": str(target_rec["prev_vowel"]),
        "next_letter": str(target_rec["next_letter"]),
        "target_prev2_ph": extract_prev2_phonemes(str(target_rec["phonemes_nospace"]), int(target_rec["phoneme_idx"])),
        "donor_prev2_ph": extract_prev2_phonemes(str(donor_rec["phonemes_nospace"]), int(donor_rec["phoneme_idx"])),
        "target_next_artic_class": get_artic_class(str(target_rec["next_letter"])),
        "donor_next_letter": str(donor_rec["next_letter"]),
        "donor_next_artic_class": get_artic_class(str(donor_rec["next_letter"])),
        "target_speaking_rate_pps": t_rate,
        "donor_speaking_rate_pps": d_rate,
        "delta_speaking_rate_pps": round(d_rate - t_rate, 3),
        "donor_alignment_confidence": round(float(donor_align["meem_alignment_confidence"]), 4),
        "donor_orig_p_ikhfa_max": donor_post.get("p_ikhfa_max"),
        "donor_orig_p_meem_max": donor_post.get("p_meem_max"),
        "uthmani_text": str(target_rec["uthmani_text"]),
        "orig_crop_path": orig_crop_path,
        "extracted_target_path": str(target_seg_path),
        "extracted_donor_path": str(donor_seg_path),
        "crop_phonemes": str(crop_info["crop_phonemes"]),
        "meem_char_offset_in_crop": int(crop_info["meem_char_offset_in_crop"]),
        "prefix_exact_len": int(crop_info["prefix_exact_len"]),
        "suffix_exact_len": int(crop_info["suffix_exact_len"]),
        "left_join_in_crop": int(splice_info["left_join_sample"] - p_s0),
        "right_join_in_crop": int(splice_info["right_join_sample"] - p_s0),
        "left_phase_corr": splice_info["left_phase_corr"],
        "right_phase_corr": splice_info["right_phase_corr"],
        "edge_gain_left": splice_info["edge_gain_left"],
        "edge_gain_right": splice_info["edge_gain_right"],
        "target_meem_dur_ms": target_bounds["duration_ms"],
        "donor_meem_dur_ms": donor_bounds["duration_ms"],
        "donor_ghunnah_ratio": round(float(donor_bounds["duration_ms"]) / max(1.0, float(target_bounds["duration_ms"])), 3),
        "donor_natural_dur_ms": donor_bounds.get("natural_dur_ms", donor_bounds["duration_ms"]),
        "donor_baa_margin_ms": donor_bounds.get("baa_margin_ms"),
        "donor_start_mid_rms_diff_db": donor_bounds.get("start_mid_rms_diff_db"),
        "donor_tail_mid_rms_diff_db": donor_bounds.get("tail_mid_rms_diff_db"),
        "donor_tail_mid_cent_diff_hz": donor_bounds.get("tail_mid_cent_diff_hz"),
        "meem_centroid_orig_hz": orig_spec["centroid_hz"],
        "meem_centroid_proc_hz": proc_spec["centroid_hz"],
        "meem_band500_2000_orig": orig_spec["band500_2000_ratio"],
        "meem_band500_2000_proc": proc_spec["band500_2000_ratio"],
        "target_f0_hz": t_f0,
        "donor_f0_hz": d_f0,
        "delta_f0_semitones": delta_f0,
        "gain_applied": splice_info["gain_applied"],
        "crossfade_ms": cf_ms,
        "nasal_ratio_inserted": donor_bounds["low600_ratio"],
        "delta_samples": int(splice_info["delta_samples"]),
    }
