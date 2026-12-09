"""Real-world audio augmentations & exact target phoneme rewriting for multi-length ghunnah training."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt


def locate_target_ghunnah_span(
    normal_phonemes: str,
    extended_plus2_phonemes: str,
    ghunnah_symbol: str,
    original_symbol_count: int,
) -> tuple[int, int]:
    """Locate exact ``(start, end)`` indices of the target ghunnah run in ``normal_phonemes``.

    Because ``extended_plus2_phonemes`` differs from ``normal_phonemes`` exclusively by
    inserting two copies of ``ghunnah_symbol`` into the target ghunnah run, finding the
    first mismatch uniquely identifies the exact occurrence even in multi-ayah clips with
    multiple ghunnahs.
    """
    n = len(normal_phonemes)
    m = len(extended_plus2_phonemes)
    if m == n + 2:
        diff_idx = 0
        while diff_idx < n and normal_phonemes[diff_idx] == extended_plus2_phonemes[diff_idx]:
            diff_idx += 1
        # Expand around diff_idx - 1 (or diff_idx) to capture the full contiguous run of ghunnah_symbol
        anchor = max(0, min(n - 1, diff_idx - 1))
        if anchor < n and normal_phonemes[anchor] != ghunnah_symbol and diff_idx < n and normal_phonemes[diff_idx] == ghunnah_symbol:
            anchor = diff_idx
        if anchor < n and normal_phonemes[anchor] == ghunnah_symbol:
            s = anchor
            while s > 0 and normal_phonemes[s - 1] == ghunnah_symbol:
                s -= 1
            e = anchor + 1
            while e < n and normal_phonemes[e] == ghunnah_symbol:
                e += 1
            if (e - s) == original_symbol_count:
                return s, e

    # Fallback: search for exact run of `ghunnah_symbol * original_symbol_count`
    needle = ghunnah_symbol * original_symbol_count
    pos = normal_phonemes.find(needle)
    if pos >= 0:
        return pos, pos + original_symbol_count
    raise ValueError(
        f"Could not locate target ghunnah {needle!r} in {normal_phonemes!r}"
    )


def rewrite_target_phonemes(
    normal_phonemes: str,
    span: tuple[int, int],
    ghunnah_symbol: str,
    new_count: int,
) -> str:
    """Replace the target ghunnah run at ``span`` with ``new_count`` copies of ``ghunnah_symbol``."""
    s, e = span
    cnt = max(1, int(new_count))
    return normal_phonemes[:s] + (ghunnah_symbol * cnt) + normal_phonemes[e:]


def apply_speed_perturbation(
    wav: np.ndarray,
    rng: np.random.Generator,
    speed_range: tuple[float, float] = (0.80, 1.25),
) -> tuple[np.ndarray, float]:
    """Globally warp utterance speed by a random factor in ``speed_range`` (fast linear resample).

    Speed > 1.0 makes the utterance faster (shorter); speed < 1.0 makes it slower (longer).
    Target symbol count stays unchanged, forcing the encoder to judge ghunnah length
    relative to the speaker's own tempo.
    """
    arr = np.asarray(wav, dtype=np.float32)
    if len(arr) < 64:
        return arr.copy(), 1.0
    speed = float(rng.uniform(speed_range[0], speed_range[1]))
    new_len = max(32, int(round(len(arr) / speed)))
    old_x = np.linspace(0.0, 1.0, len(arr), dtype=np.float64)
    new_x = np.linspace(0.0, 1.0, new_len, dtype=np.float64)
    warped = np.interp(new_x, old_x, arr.astype(np.float64)).astype(np.float32)
    return warped, speed


def _generate_colored_noise(n_samples: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Generate realistic room/mic background noise (white + pink + optional 50/60Hz hum)."""
    white = rng.standard_normal(n_samples).astype(np.float32)
    kind = int(rng.integers(0, 3))
    if kind == 0:
        noise = white
    elif kind == 1:
        # Approximate pink (1/f) noise in frequency domain
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / sr)
        scale = 1.0 / np.sqrt(np.maximum(freqs, 20.0))
        noise = np.fft.irfft(spec * scale, n=n_samples).astype(np.float32)
    else:
        # Room hum (50/60 Hz + harmonics) mixed with soft broadband hiss
        t = np.arange(n_samples, dtype=np.float32) / float(sr)
        base_hz = 50.0 if rng.random() < 0.5 else 60.0
        hum = (
            0.6 * np.sin(2.0 * np.pi * base_hz * t + float(rng.uniform(0, 2 * np.pi)))
            + 0.3 * np.sin(2.0 * np.pi * 2 * base_hz * t + float(rng.uniform(0, 2 * np.pi)))
            + 0.15 * np.sin(2.0 * np.pi * 3 * base_hz * t)
        ).astype(np.float32)
        noise = 0.65 * white + 0.35 * hum
    rms = float(np.sqrt(np.mean(noise * noise) + 1e-12))
    return (noise / rms).astype(np.float32)


def _apply_mic_eq(wav: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Simulate real consumer microphones (phone/laptop/headset bandpass + spectral tilt)."""
    nyq = 0.5 * sr
    low_hz = float(rng.uniform(70.0, 280.0))
    high_hz = float(rng.uniform(3400.0, 7400.0))
    low_n = max(0.005, min(0.45, low_hz / nyq))
    high_n = max(low_n + 0.1, min(0.96, high_hz / nyq))
    sos = butter(2, [low_n, high_n], btype="bandpass", output="sos")
    out = sosfilt(sos, wav.astype(np.float64)).astype(np.float32)
    return out


def _apply_light_reverb(wav: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Apply lightweight synthetic room reverb (RT60 ~ 0.08–0.32s, wet mix 6%–24%)."""
    rt60 = float(rng.uniform(0.08, 0.32))
    ir_len = max(64, int(round(rt60 * sr)))
    t = np.arange(ir_len, dtype=np.float32) / float(sr)
    decay = np.exp(-6.908 * t / rt60).astype(np.float32)
    ir = rng.standard_normal(ir_len).astype(np.float32) * decay
    ir[0] = 1.0
    ir_norm = float(np.sqrt(np.sum(ir * ir) + 1e-12))
    ir = ir / ir_norm

    wet = float(rng.uniform(0.06, 0.24))
    rev = fftconvolve(wav.astype(np.float32), ir, mode="full")[: len(wav)]
    return ((1.0 - wet) * wav + wet * rev).astype(np.float32)


def apply_mic_room_augmentation(
    wav: np.ndarray,
    rng: np.random.Generator,
    sample_rate: int = 16000,
    snr_db_range: tuple[float, float] = (10.0, 30.0),
    force_all: bool = False,
) -> np.ndarray:
    """Apply realistic mic EQ, light room reverb, additive noise (10–30 dB SNR), and gain jitter."""
    out = np.asarray(wav, dtype=np.float32).copy()
    if len(out) < 64:
        return out

    # 1) Light room reverb
    if force_all or rng.random() < 0.65:
        out = _apply_light_reverb(out, sample_rate, rng)

    # 2) Consumer mic bandpass / EQ
    if force_all or rng.random() < 0.70:
        out = _apply_mic_eq(out, sample_rate, rng)

    # 3) Additive noise at 10–30 dB SNR
    if force_all or rng.random() < 0.85:
        sig_rms = float(np.sqrt(np.mean(out * out) + 1e-12))
        if sig_rms > 1e-5:
            snr_db = float(rng.uniform(snr_db_range[0], snr_db_range[1]))
            noise = _generate_colored_noise(len(out), sample_rate, rng)
            target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
            out = (out + noise * target_noise_rms).astype(np.float32)

    # 4) Random gain jitter (-10 dB to +5 dB) with safe peak limiting
    gain_db = float(rng.uniform(-10.0, 5.0))
    out = (out * (10.0 ** (gain_db / 20.0))).astype(np.float32)
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > 0.98:
        out = (out * (0.98 / peak)).astype(np.float32)
    return out
