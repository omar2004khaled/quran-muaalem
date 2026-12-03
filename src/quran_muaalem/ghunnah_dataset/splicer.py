"""Symmetric audio splicing engine for normal_spliced vs extended_plus2 ghunnah pairs.

CRITICAL DESIGN INVARIANT (Anti-Shortcut Hygiene):
Both ``normal_spliced`` and ``extended_plus2`` MUST pass through the exact same
``splice_three_segments`` function with identical boundary crossfade and RMS handling.
No extra smoothing, denoising, or filtering is ever applied to only one class.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

SpliceMode = Literal["cross_clip", "self_shifted"]


@dataclass(frozen=True)
class SpliceResult:
    """Output waveform and updated timestamps after a symmetric 3-part splice."""

    audio: np.ndarray
    ghunnah_start_sec: float
    ghunnah_end_sec: float
    splice_timestamp_sec: float
    splice_end_timestamp_sec: float
    duration_sec: float
    splice_mode_used: str


def _match_chunk_rms(
    chunk: np.ndarray,
    reference: np.ndarray,
    max_gain_db: float = 9.0,
) -> np.ndarray:
    """Scale ``chunk`` RMS to match ``reference`` RMS (applied identically to both classes)."""
    chunk_f = np.asarray(chunk, dtype=np.float32)
    ref_f = np.asarray(reference, dtype=np.float32)
    chunk_rms = float(np.sqrt(np.mean(chunk_f * chunk_f) + 1e-12))
    ref_rms = float(np.sqrt(np.mean(ref_f * ref_f) + 1e-12))
    if chunk_rms < 1e-6 or ref_rms < 1e-6:
        return chunk_f.copy()
    max_gain = float(10.0 ** (max_gain_db / 20.0))
    gain = float(np.clip(ref_rms / chunk_rms, 1.0 / max_gain, max_gain))
    out = chunk_f * gain
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > 0.99:
        out = out * (0.99 / peak)
    return out.astype(np.float32, copy=False)


def _join_two_segments(
    left: np.ndarray,
    right: np.ndarray,
    fade_samples: int,
) -> tuple[np.ndarray, int]:
    """Concatenate ``left`` and ``right`` with a raised-cosine crossfade of ``fade_samples``.

    Returns ``(joined_audio, splice_center_sample_index)``.
    """
    left = np.asarray(left, dtype=np.float32)
    right = np.asarray(right, dtype=np.float32)

    if len(left) == 0:
        return right.copy(), 0
    if len(right) == 0:
        return left.copy(), len(left)

    actual_fade = min(int(fade_samples), len(left) // 2, len(right) // 2)
    if actual_fade <= 1:
        splice_idx = len(left)
        return np.concatenate([left, right]).astype(np.float32, copy=False), splice_idx

    # Equal-sum raised-cosine crossfade (Hann half-window)
    t = np.linspace(0.0, np.pi, actual_fade, dtype=np.float32)
    fade_out = 0.5 * (1.0 + np.cos(t))
    fade_in = 1.0 - fade_out

    overlap = left[-actual_fade:] * fade_out + right[:actual_fade] * fade_in
    out = np.concatenate([left[:-actual_fade], overlap, right[actual_fade:]]).astype(
        np.float32, copy=False
    )
    splice_center = len(left) - (actual_fade // 2)
    return out, splice_center


def splice_three_segments(
    prefix: np.ndarray,
    middle: np.ndarray,
    suffix: np.ndarray,
    sample_rate: int = 16000,
    crossfade_ms: float = 4.0,
) -> tuple[np.ndarray, int, int]:
    """THE SINGLE SHARED SPLICING FUNCTION used identically for both duration classes.

    Joins ``prefix + middle + suffix`` using identical boundary crossfading at both seams.

    Returns:
        ``(spliced_audio, join1_sample_idx, join2_sample_idx)``
    """
    fade_samples = max(0, int(round(crossfade_ms * sample_rate / 1000.0)))
    left_mid, join1_idx = _join_two_segments(prefix, middle, fade_samples)
    full, join2_idx = _join_two_segments(left_mid, suffix, fade_samples)
    return full, join1_idx, join2_idx


def extract_two_symbol_chunk(
    audio: np.ndarray,
    symbol_boundaries_sec: list[float],
    sample_rate: int = 16000,
    position: Literal["first", "last"] = "first",
) -> np.ndarray:
    """Extract a 2-symbol ghunnah chunk from an aligned waveform."""
    n_syms = len(symbol_boundaries_sec) - 1
    if n_syms < 3:
        raise ValueError(f"Need at least 3 ghunnah symbols to extract a 2-symbol chunk, got {n_syms}")

    n_samples = len(audio)
    if position == "first":
        s_idx = int(round(symbol_boundaries_sec[0] * sample_rate))
        e_idx = int(round(symbol_boundaries_sec[2] * sample_rate))
    elif position == "last":
        s_idx = int(round(symbol_boundaries_sec[n_syms - 2] * sample_rate))
        e_idx = int(round(symbol_boundaries_sec[n_syms] * sample_rate))
    else:
        raise ValueError(f"Unknown position: {position}")

    s_idx = max(0, min(n_samples, s_idx))
    e_idx = max(s_idx + 1, min(n_samples, e_idx))
    return np.asarray(audio[s_idx:e_idx], dtype=np.float32).copy()


def build_ghunnah_pair_waveforms(
    context_audio: np.ndarray,
    local_symbol_boundaries_sec: list[float],
    sample_rate: int = 16000,
    crossfade_ms: float = 4.0,
    splice_mode: SpliceMode = "cross_clip",
    donor_two_symbol_chunk: np.ndarray | None = None,
) -> tuple[SpliceResult, SpliceResult]:
    """Generate a matched ``(normal_spliced, extended_plus2)`` pair for one context clip.

    Both classes call ``splice_three_segments`` identically:
      - In ``cross_clip`` mode (when ``donor_two_symbol_chunk`` is provided):
          * ``normal_spliced`` removes the first 2 ghunnah symbols and splices in
            ``donor_two_symbol_chunk`` (preserving original N-symbol duration).
          * ``extended_plus2`` keeps all N symbols and appends the EXACT SAME
            ``donor_two_symbol_chunk`` at the end of the ghunnah span (N + 2 symbols).
      - In ``self_shifted`` mode (or fallback when no cross-clip donor is available):
          * ``normal_spliced`` removes the first 2 ghunnah symbols ``[0:2]`` and splices
            in the last 2 ghunnah symbols ``[N-2:N]`` (guaranteed non-identity splice
            since ``N >= 3``, preserving original N-symbol duration).
          * ``extended_plus2`` keeps all N symbols and appends the first 2 ghunnah
            symbols ``[0:2]`` at the end of the ghunnah span (guaranteed non-identity
            splice, extending to N + 2 symbols).
    """
    audio = np.asarray(context_audio, dtype=np.float32)
    n_samples = len(audio)
    n_syms = len(local_symbol_boundaries_sec) - 1
    if n_syms < 3:
        raise ValueError(f"Expected >= 3 ghunnah symbols, got {n_syms}")

    g_start_idx = max(0, min(n_samples, int(round(local_symbol_boundaries_sec[0] * sample_rate))))
    cut2_idx = max(g_start_idx + 1, min(n_samples, int(round(local_symbol_boundaries_sec[2] * sample_rate))))
    g_end_idx = max(cut2_idx + 1, min(n_samples, int(round(local_symbol_boundaries_sec[n_syms] * sample_rate))))

    host_ghunnah = audio[g_start_idx:g_end_idx]
    removed_first2_len = cut2_idx - g_start_idx
    if removed_first2_len < 16 or (g_end_idx - g_start_idx) < 32:
        raise ValueError("Ghunnah waveform span is too short to splice safely")

    use_cross = splice_mode == "cross_clip" and donor_two_symbol_chunk is not None and len(donor_two_symbol_chunk) >= 16

    if use_cross:
        assert donor_two_symbol_chunk is not None
        # Apply identical RMS matching to the single shared donor chunk used in BOTH classes
        matched_chunk = _match_chunk_rms(donor_two_symbol_chunk, host_ghunnah)
        normal_chunk = matched_chunk
        extended_chunk = matched_chunk
        mode_used = "cross_clip"
    else:
        # Shifted self-splice: normal uses last 2 symbols at the start; extended uses first 2 at the end.
        # Force exact same sample length as removed_first2_len so normal preserves original duration
        # and extended adds exactly +2 symbols' worth of samples.
        last2_start = max(g_start_idx, g_end_idx - removed_first2_len)
        raw_last2 = audio[last2_start:g_end_idx]
        raw_first2 = audio[g_start_idx:cut2_idx]
        normal_chunk = _match_chunk_rms(raw_last2, host_ghunnah)
        extended_chunk = _match_chunk_rms(raw_first2, host_ghunnah)
        mode_used = "self_shifted"

    # 1. normal_spliced: remove first 2 symbols [g_start_idx:cut2_idx], splice normal_chunk in
    norm_prefix = audio[:g_start_idx]
    norm_suffix = audio[cut2_idx:]
    norm_audio, norm_j1, norm_j2 = splice_three_segments(
        norm_prefix,
        normal_chunk,
        norm_suffix,
        sample_rate=sample_rate,
        crossfade_ms=crossfade_ms,
    )
    # Track where the ghunnah starts and ends in norm_audio
    norm_remaining_ghunnah_len = g_end_idx - cut2_idx
    # Actual offset shift of norm_suffix relative to its original start (cut2_idx):
    # len(norm_audio) - len(norm_suffix) is the start index of norm_suffix in norm_audio
    norm_suffix_start_in_out = len(norm_audio) - len(norm_suffix)
    norm_g_start_idx = max(0, norm_j1)
    norm_g_end_idx = min(len(norm_audio), norm_suffix_start_in_out + norm_remaining_ghunnah_len)

    normal_result = SpliceResult(
        audio=norm_audio,
        ghunnah_start_sec=norm_g_start_idx / float(sample_rate),
        ghunnah_end_sec=norm_g_end_idx / float(sample_rate),
        splice_timestamp_sec=norm_j1 / float(sample_rate),
        splice_end_timestamp_sec=norm_j2 / float(sample_rate),
        duration_sec=len(norm_audio) / float(sample_rate),
        splice_mode_used=mode_used,
    )

    # 2. extended_plus2: keep all N symbols, append extended_chunk at g_end_idx
    ext_prefix = audio[:g_end_idx]
    ext_suffix = audio[g_end_idx:]
    ext_audio, ext_j1, ext_j2 = splice_three_segments(
        ext_prefix,
        extended_chunk,
        ext_suffix,
        sample_rate=sample_rate,
        crossfade_ms=crossfade_ms,
    )
    ext_suffix_start_in_out = len(ext_audio) - len(ext_suffix)
    ext_g_start_idx = g_start_idx
    ext_g_end_idx = min(len(ext_audio), ext_suffix_start_in_out)

    extended_result = SpliceResult(
        audio=ext_audio,
        ghunnah_start_sec=ext_g_start_idx / float(sample_rate),
        ghunnah_end_sec=ext_g_end_idx / float(sample_rate),
        splice_timestamp_sec=ext_j1 / float(sample_rate),
        splice_end_timestamp_sec=ext_j2 / float(sample_rate),
        duration_sec=len(ext_audio) / float(sample_rate),
        splice_mode_used=mode_used,
    )

    return normal_result, extended_result
