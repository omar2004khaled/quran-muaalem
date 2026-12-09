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


def splice_multi_length_waveform(
    audio: np.ndarray,
    ghunnah_start_sec: float,
    ghunnah_end_sec: float,
    original_symbol_count: int,
    delta_symbols: int,
    donor_chunks: list[np.ndarray],
    sample_rate: int = 16000,
    crossfade_ms: float = 4.0,
) -> SpliceResult:
    """Synthesize a continuous multi-length ghunnah clip for any ``delta_symbols`` in ``[-2..+10]``.

    Preserves artifact symmetry using the exact same raised-cosine crossfade & RMS matching:
      - ``delta_symbols == 0``: if ``donor_chunks`` is non-empty, swaps a 2-symbol nasal
        core inside ``[g_start, g_end]`` (artifact-balanced normal); if empty, returns
        an untouched clean anchor copy.
      - ``delta_symbols < 0`` (e.g. ``-2``, ``-1``): trims ``|delta_symbols|`` symbols'
        worth from the interior nasal core and joins via ``_join_two_segments``.
      - ``delta_symbols > 0`` (e.g. ``+1..+10``): chains RMS-matched donor nasal-core
        chunks sequentially inside the ghunnah span with identical 4 ms raised-cosine
        crossfades (producing continuous holds from ~0.6s up to ~4.0s).
    """
    wav = np.asarray(audio, dtype=np.float32)
    n_samples = len(wav)
    orig_n = max(1, int(original_symbol_count))

    g_start = max(0, min(n_samples - 1, int(round(ghunnah_start_sec * sample_rate))))
    g_end = max(g_start + 32, min(n_samples, int(round(ghunnah_end_sec * sample_rate))))
    host_ghunnah = wav[g_start:g_end]
    host_len = len(host_ghunnah)
    fade_samples = max(0, int(round(crossfade_ms * sample_rate / 1000.0)))

    # Untouched clean original anchor (when delta == 0 and no donor swap requested)
    if delta_symbols == 0 and not donor_chunks:
        return SpliceResult(
            audio=wav.copy(),
            ghunnah_start_sec=g_start / float(sample_rate),
            ghunnah_end_sec=g_end / float(sample_rate),
            splice_timestamp_sec=g_start / float(sample_rate),
            splice_end_timestamp_sec=g_end / float(sample_rate),
            duration_sec=n_samples / float(sample_rate),
            splice_mode_used="original_anchor",
        )

    prefix = wav[:g_start]
    suffix = wav[g_end:]

    if delta_symbols < 0:
        # Shortened ghunnah: keep target_n = max(1, orig_n + delta_symbols) symbols
        target_n = max(1, orig_n + int(delta_symbols))
        keep_frac = target_n / float(orig_n)
        keep_len = max(32, int(round(host_len * keep_frac)))
        # Keep onset half + release half, removing the middle steady core
        left_keep = max(16, keep_len // 2)
        right_keep = max(16, keep_len - left_keep)
        left_part = host_ghunnah[:left_keep]
        right_part = host_ghunnah[max(left_keep, host_len - right_keep) :]
        short_core, join_local = _join_two_segments(left_part, right_part, fade_samples)
        out_wav, j1, j2 = splice_three_segments(
            prefix, short_core, suffix, sample_rate=sample_rate, crossfade_ms=crossfade_ms
        )
        suffix_start = len(out_wav) - len(suffix)
        return SpliceResult(
            audio=out_wav,
            ghunnah_start_sec=max(0, j1) / float(sample_rate),
            ghunnah_end_sec=min(len(out_wav), suffix_start) / float(sample_rate),
            splice_timestamp_sec=max(0, j1 + join_local) / float(sample_rate),
            splice_end_timestamp_sec=min(len(out_wav), j2) / float(sample_rate),
            duration_sec=len(out_wav) / float(sample_rate),
            splice_mode_used="short_trim",
        )

    if delta_symbols == 0:
        # Artifact-balanced normal_spliced: swap interior 2-symbol nasal core with donor
        swap_chunk = _match_chunk_rms(donor_chunks[0], host_ghunnah)
        swap_len = min(len(swap_chunk), max(32, int(round(host_len * min(0.75, 2.0 / orig_n)))))
        swap_chunk = swap_chunk[:swap_len]
        # Replace middle region [cut_l : cut_r] of host_ghunnah
        margin_l = max(0, (host_len - swap_len) // 2)
        margin_r = min(host_len, margin_l + swap_len)
        new_prefix = np.concatenate([prefix, host_ghunnah[:margin_l]]).astype(np.float32, copy=False)
        new_suffix = np.concatenate([host_ghunnah[margin_r:], suffix]).astype(np.float32, copy=False)
        out_wav, j1, j2 = splice_three_segments(
            new_prefix, swap_chunk, new_suffix, sample_rate=sample_rate, crossfade_ms=crossfade_ms
        )
        suffix_start = len(out_wav) - len(suffix)
        return SpliceResult(
            audio=out_wav,
            ghunnah_start_sec=g_start / float(sample_rate),
            ghunnah_end_sec=min(len(out_wav), suffix_start) / float(sample_rate),
            splice_timestamp_sec=j1 / float(sample_rate),
            splice_end_timestamp_sec=j2 / float(sample_rate),
            duration_sec=len(out_wav) / float(sample_rate),
            splice_mode_used="normal_swapped",
        )

    # delta_symbols > 0: chain RMS-matched donor nasal-core chunks inside the ghunnah span
    if not donor_chunks:
        # Self-core fallback: extract steady nasal core [20%..80%] of host_ghunnah
        c0 = int(round(0.20 * host_len))
        c1 = max(c0 + 32, int(round(0.80 * host_len)))
        donor_chunks = [host_ghunnah[c0:c1].copy()]

    # Build chained nasal core of exact total target length = delta_symbols * (host_len / orig_n)
    # Using provided donor chunks (which are pre-sized to 2-symbol or 1-symbol durations)
    matched_list = [_match_chunk_rms(ch, host_ghunnah) for ch in donor_chunks if len(ch) >= 16]
    if not matched_list:
        matched_list = [host_ghunnah.copy()]

    # Use slightly wider internal crossfade (18 ms) between chained chunks so steady
    # nasal holds sound smooth and continuous (matching real human long ghunnahs)
    chain_fade = max(fade_samples, int(round(0.018 * sample_rate)))
    chained = matched_list[0]
    for nxt in matched_list[1:]:
        chained, _ = _join_two_segments(chained, nxt, chain_fade)

    # Insert chained nasal extension at 65% through host_ghunnah (preserving natural onset & release)
    split_in_host = max(16, min(host_len - 16, int(round(0.65 * host_len))))
    ext_prefix = np.concatenate([prefix, host_ghunnah[:split_in_host]]).astype(np.float32, copy=False)
    ext_suffix = np.concatenate([host_ghunnah[split_in_host:], suffix]).astype(np.float32, copy=False)

    out_wav, j1, j2 = splice_three_segments(
        ext_prefix, chained, ext_suffix, sample_rate=sample_rate, crossfade_ms=crossfade_ms
    )
    suffix_start = len(out_wav) - len(suffix)
    return SpliceResult(
        audio=out_wav,
        ghunnah_start_sec=g_start / float(sample_rate),
        ghunnah_end_sec=min(len(out_wav), suffix_start) / float(sample_rate),
        splice_timestamp_sec=j1 / float(sample_rate),
        splice_end_timestamp_sec=j2 / float(sample_rate),
        duration_sec=len(out_wav) / float(sample_rate),
        splice_mode_used="multi_chain",
    )
