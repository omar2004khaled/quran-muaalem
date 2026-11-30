"""Adaptive, reader-style-normalized ghunnah max-duration detection.

Replaces a single fixed frame cutoff with a two-layer adaptive threshold:
1. Reader-style prior from `MoshafAttributes.recitation_speed`
   (`hadr`, `murattal`, `above_murattal`, `mujawad`).
2. Per-utterance tempo self-calibration from non-ghunnah speech units and
   non-final madd anchors in the same audio, smoothly blended with Bayesian
   shrinkage so both 1-word and full-aya clips behave reliably.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
import torch

from .modeling.vocab import PAD_TOKEN_IDX
from .muaalem_typing import GhunnahDurationInfo

logger = logging.getLogger(__name__)

RecitationSpeed = Literal["hadr", "murattal", "above_murattal", "mujawad"]

# Dimensionless tempo multipliers relative to standard murattal (1.00).
STYLE_TEMPO_SCALES: dict[str, float] = {
    "hadr": 0.70,
    "murattal": 1.00,
    "above_murattal": 1.20,
    "mujawad": 1.55,
}

# Reference constants calibrated at murattal (scale = 1.0) & ~20 ms/frame.
DEFAULT_FRAME_DURATION_SEC: float = 0.02
BASE_MAX_GHUNNAH_SEC: float = 0.70  # ~35 frames @ 20 ms / ~18 frames @ 40 ms
BASE_EXTRA_TOKEN_STEP_SEC: float = 0.35  # ~1 extra haraka per extra ن/م
MURATTAL_BASELINE_HARAKA_SEC: float = 0.15  # ~7.5 frames @ 20 ms per 1 haraka

# Bayesian shrinkage & safety clamp bounds around the reader style prior.
TEMPO_SHRINKAGE_K: float = 6.0
MIN_ANCHORS_FOR_TEMPO: int = 4
MIN_STYLE_MULTIPLIER: float = 0.65
MAX_STYLE_MULTIPLIER: float = 1.45
MAX_EXTRA_TOKENS: int = 16

# Phonetic character sets (quran-transcript alphabet).
GHUNNAH_CHARS: tuple[str, ...] = ("ن", "م")
SHORT_VOWEL_CHARS: frozenset[str] = frozenset({"َ", "ُ", "ِ", "۪", "ؙ"})
MADD_CHARS: frozenset[str] = frozenset({"ا", "ۦ", "ۥ", "ـ"})
MID_HOLD_INTRUDER_CHARS: frozenset[str] = SHORT_VOWEL_CHARS | MADD_CHARS
NON_ANCHOR_SPECIAL_CHARS: frozenset[str] = frozenset({"ں", "۾", "ۜ", "ڇ"})

# Acoustic voicing gate defaults (relative to 90th-percentile frame RMS).
VOICING_RMS_RATIO: float = 0.08
MIN_VOICING_RMS_FLOOR: float = 1e-4


@dataclass(frozen=True)
class AdaptiveGhunnahThresholds:
    """Computed thresholds for a single utterance."""

    recitation_speed: str
    style_scale: float
    observed_scale: float | None
    anchor_count: int
    effective_scale: float
    frame_duration_sec: float
    max_ghunnah_frames: int
    frames_per_extra_token: int
    max_ghunnah_sec: float


def normalize_recitation_speed(recitation_speed: str | None) -> str:
    """Return a valid recitation speed key, defaulting to ``murattal``."""
    if recitation_speed is None:
        return "murattal"
    key = str(recitation_speed).strip().lower()
    if key not in STYLE_TEMPO_SCALES:
        logger.warning(
            "Unknown recitation_speed=%r; falling back to 'murattal'.",
            recitation_speed,
        )
        return "murattal"
    return key


def extract_token_spans(
    seq: torch.LongTensor,
    blank_id: int = PAD_TOKEN_IDX,
) -> list[tuple[int, int, int]]:
    """Extract ``(token_id, start_frame, end_frame)`` spans from raw CTC frames."""
    spans: list[tuple[int, int, int]] = []
    seq_list = seq.tolist()
    n = len(seq_list)
    i = 0
    while i < n:
        curr = seq_list[i]
        if curr == blank_id:
            i += 1
            continue
        start = i
        while i + 1 < n and seq_list[i + 1] == curr:
            i += 1
        spans.append((curr, start, i))
        i += 1
    return spans


def infer_frame_duration_sec(
    num_frames: int,
    wave: Sequence[float] | np.ndarray | torch.Tensor | None = None,
    sampling_rate: int | None = None,
    default_frame_duration_sec: float = DEFAULT_FRAME_DURATION_SEC,
) -> float:
    """Infer seconds per CTC frame from waveform length when available."""
    if wave is None or not sampling_rate or num_frames <= 0:
        return default_frame_duration_sec
    audio_len = len(wave)
    if audio_len <= 0:
        return default_frame_duration_sec
    frame_dur = (audio_len / float(sampling_rate)) / float(num_frames)
    # Guard against degenerate inputs while supporting 10ms–80ms frame strides.
    if 0.005 <= frame_dur <= 0.10:
        return frame_dur
    return default_frame_duration_sec


def _compute_active_voice_mask(
    wave: Sequence[float] | np.ndarray | torch.Tensor | None,
    num_frames: int,
    rms_ratio: float = VOICING_RMS_RATIO,
) -> np.ndarray | None:
    """Return a boolean array of length ``num_frames`` marking voiced/active frames."""
    if wave is None or num_frames <= 0:
        return None

    if isinstance(wave, torch.Tensor):
        wav = wave.detach().cpu().float().numpy()
    else:
        wav = np.asarray(wave, dtype=np.float32)

    if wav.ndim > 1:
        wav = wav.reshape(-1)
    if wav.size < num_frames:
        return None

    edges = np.linspace(0, wav.size, num_frames + 1, dtype=np.int64)
    frame_rms = np.empty(num_frames, dtype=np.float32)
    for idx in range(num_frames):
        s = int(edges[idx])
        e = int(edges[idx + 1])
        if e <= s:
            frame_rms[idx] = 0.0
        else:
            seg = wav[s:e]
            frame_rms[idx] = float(np.sqrt(np.mean(seg * seg)))

    speech_ref = float(np.percentile(frame_rms, 90))
    if speech_ref < MIN_VOICING_RMS_FLOOR:
        return None

    threshold = max(MIN_VOICING_RMS_FLOOR, speech_ref * rms_ratio)
    return frame_rms >= threshold


def estimate_reader_tempo_scale(
    spans: list[tuple[int, int, int]],
    phonemes_level_vocab: dict[int, str],
    frame_duration_sec: float = DEFAULT_FRAME_DURATION_SEC,
    ghunnah_chars: tuple[str, ...] = GHUNNAH_CHARS,
) -> tuple[float | None, int]:
    """Estimate a reader's tempo multiplier relative to murattal from non-ghunnah anchors.

    Uses two anchor types inside the same utterance:
    1. Non-final madd runs (``اا``, ``ۦۦ``, ``ۥۥ``, etc.): span divided by
       repeated madd count directly estimates seconds per haraka.
    2. Non-ghunnah CV syllable units (consonant + short vowel followed by the
       next token): onset-to-onset duration estimates seconds per haraka.

    Returns:
        ``(observed_scale, anchor_count)`` where ``observed_scale`` is ``None``
        if no valid anchors exist in the utterance.
    """
    n = len(spans)
    if n < 3:
        return None, 0

    chars = [phonemes_level_vocab.get(int(tok_id), "") for tok_id, _, _ in spans]
    anchors_sec: list[float] = []

    i = 0
    while i < n:
        ch = chars[i]
        # Skip ghunnah runs and special non-anchor tokens.
        if ch in ghunnah_chars or ch in NON_ANCHOR_SPECIAL_CHARS:
            j = i
            while j + 1 < n and chars[j + 1] == ch:
                j += 1
            i = j + 1
            continue

        # Anchor 1: non-final madd cluster of length >= 2 (each char = 1 haraka).
        if ch in MADD_CHARS:
            j = i
            while j + 1 < n and chars[j + 1] == ch:
                j += 1
            madd_len = j - i + 1
            if madd_len >= 2 and j + 1 < n:
                # Ignore trailing exhale `ه` after a wide gap at the end of a clip.
                is_trailing_breath = (
                    j + 1 == n - 1
                    and chars[j + 1] == "ه"
                    and (spans[j + 1][1] - spans[j][2] - 1) * frame_duration_sec >= 0.20
                )
                if not is_trailing_breath and chars[j + 1] not in ghunnah_chars:
                    span_frames = spans[j + 1][1] - spans[i][1]
                    per_haraka_sec = (span_frames * frame_duration_sec) / float(madd_len)
                    if 0.04 <= per_haraka_sec <= 0.45:
                        # Madd directly encodes haraka count; add twice as a stronger anchor.
                        anchors_sec.append(per_haraka_sec)
                        anchors_sec.append(per_haraka_sec)
            i = j + 1
            continue

        # Anchor 2: non-ghunnah consonant + short vowel (CV unit = ~1 haraka).
        if ch not in SHORT_VOWEL_CHARS and i + 2 < n and chars[i + 1] in SHORT_VOWEL_CHARS:
            next_idx = i + 2
            # Do not cross into a madd tail or into a ghunnah onset.
            if chars[next_idx] not in MADD_CHARS and chars[next_idx] not in ghunnah_chars:
                unit_frames = spans[next_idx][1] - spans[i][1]
                unit_sec = unit_frames * frame_duration_sec
                if 0.05 <= unit_sec <= 0.50:
                    anchors_sec.append(unit_sec)
            i += 2
            continue

        i += 1

    # Fallback: if too few CV/madd anchors, collect clean consonant-to-consonant steps.
    if len(anchors_sec) < 3:
        for idx in range(n - 1):
            c_curr = chars[idx]
            c_next = chars[idx + 1]
            if (
                c_curr in ghunnah_chars
                or c_next in ghunnah_chars
                or c_curr in SHORT_VOWEL_CHARS
                or c_curr in MADD_CHARS
                or c_curr in NON_ANCHOR_SPECIAL_CHARS
                or c_next in SHORT_VOWEL_CHARS
                or c_next in MADD_CHARS
                or c_next in NON_ANCHOR_SPECIAL_CHARS
            ):
                continue
            step_sec = (spans[idx + 1][1] - spans[idx][1]) * frame_duration_sec
            if 0.05 <= step_sec <= 0.45:
                anchors_sec.append(step_sec)

    if not anchors_sec:
        return None, 0

    median_haraka_sec = float(np.median(anchors_sec))
    observed_scale = median_haraka_sec / MURATTAL_BASELINE_HARAKA_SEC
    return observed_scale, len(anchors_sec)


def compute_adaptive_ghunnah_thresholds(
    spans: list[tuple[int, int, int]],
    phonemes_level_vocab: dict[int, str],
    recitation_speed: str | None = "murattal",
    frame_duration_sec: float = DEFAULT_FRAME_DURATION_SEC,
    ghunnah_chars: tuple[str, ...] = GHUNNAH_CHARS,
    max_ghunnah_frames_override: int | None = None,
    frames_per_extra_token_override: int | None = None,
    shrinkage_k: float = TEMPO_SHRINKAGE_K,
) -> AdaptiveGhunnahThresholds:
    """Compute reader-style + per-utterance adaptive ghunnah thresholds."""
    speed_key = normalize_recitation_speed(recitation_speed)
    style_scale = STYLE_TEMPO_SCALES[speed_key]

    observed_scale, anchor_count = estimate_reader_tempo_scale(
        spans=spans,
        phonemes_level_vocab=phonemes_level_vocab,
        frame_duration_sec=frame_duration_sec,
        ghunnah_chars=ghunnah_chars,
    )

    if observed_scale is not None and anchor_count >= MIN_ANCHORS_FOR_TEMPO:
        weight = anchor_count / (anchor_count + shrinkage_k)
        blended_scale = weight * observed_scale + (1.0 - weight) * style_scale
        effective_scale = min(
            max(blended_scale, style_scale * MIN_STYLE_MULTIPLIER),
            style_scale * MAX_STYLE_MULTIPLIER,
        )
    else:
        effective_scale = style_scale

    max_sec = BASE_MAX_GHUNNAH_SEC * effective_scale
    step_sec = BASE_EXTRA_TOKEN_STEP_SEC * effective_scale

    if max_ghunnah_frames_override is not None:
        max_frames = int(max_ghunnah_frames_override)
        max_sec = max_frames * frame_duration_sec
    else:
        max_frames = max(10, int(round(max_sec / frame_duration_sec)))

    if frames_per_extra_token_override is not None:
        step_frames = max(1, int(frames_per_extra_token_override))
    else:
        step_frames = max(4, int(round(step_sec / frame_duration_sec)))

    return AdaptiveGhunnahThresholds(
        recitation_speed=speed_key,
        style_scale=style_scale,
        observed_scale=observed_scale,
        anchor_count=anchor_count,
        effective_scale=effective_scale,
        frame_duration_sec=frame_duration_sec,
        max_ghunnah_frames=max_frames,
        frames_per_extra_token=step_frames,
        max_ghunnah_sec=max_sec,
    )


def _find_bridged_release_index(
    spans: list[tuple[int, int, int]],
    chars: list[str],
    probs_list: list[float],
    group_start: int,
    group_len: int,
    j: int,
    ghunnah_char: str,
    max_ghunnah_frames: int,
    max_intruders: int = 3,
) -> tuple[int, list[int]] | None:
    """Find a release ghunnah token across hallucinated mid-hold vowel/madd tokens.

    During an over-extended ghunnah (3–6+ harakat), Wav2Vec2-BERT often emits
    the 3 onset spikes (`ن__ن__ن`), then hallucinates 1–2 short-vowel or madd
    tokens (`َ`, `ۦۦ`, etc.) followed by a wide blank plateau before the
    release `ن`/`م`:
        `ء_ِ___نن__ن__ن____ۦۦۦ__ۦۦ___________________...___________________ننََا__اا`

    Real words like `إِنَّنَا` (`ءِننننَنَاا`) already have 4 `ن`s before `َ`
    and no wide blank plateau separating `َ` from the next `ن`, so they are not
    bridged.
    """
    n = len(spans)
    if group_len < 2 or group_len > 3:
        return None

    intruders: list[int] = []
    for offset in range(1, max_intruders + 2):
        idx = j + offset
        if idx >= n:
            return None

        if chars[idx] == ghunnah_char:
            if not intruders:
                return None

            # Measure blanks around the hallucinated intruder sequence.
            gap_before_first = spans[intruders[0]][1] - spans[j][2] - 1
            gap_before_release = spans[idx][1] - spans[intruders[-1]][2] - 1
            total_span_frames = spans[idx][2] - spans[group_start][1] + 1

            # Require a genuine prolonged hold (wide blank gap before release,
            # or an isolated vowel floating inside a blank plateau).
            has_long_hold_gap = gap_before_release >= 6
            is_isolated_low_conf = (
                len(intruders) == 1
                and probs_list[intruders[0]] < 0.75
                and gap_before_first >= 3
                and gap_before_release >= 5
            )
            if (has_long_hold_gap and (gap_before_first >= 2 or total_span_frames > max_ghunnah_frames)) or is_isolated_low_conf:
                return idx, intruders
            return None

        # Only bridge across non-consonant vowel/madd hallucinations (or low-confidence blips).
        intruder_span_len = spans[idx][2] - spans[idx][1] + 1
        is_vowel_or_madd = chars[idx] in MID_HOLD_INTRUDER_CHARS and intruder_span_len <= 6
        is_low_conf_blip = probs_list[idx] < 0.75 and intruder_span_len <= 2
        if is_vowel_or_madd or is_low_conf_blip:
            intruders.append(idx)
            if len(intruders) > max_intruders:
                return None
        else:
            return None

    return None


def expand_overlong_ghunnah(
    raw_seq: torch.LongTensor,
    ids: torch.LongTensor,
    probs: torch.FloatTensor,
    phonemes_level_vocab: dict[int, str],
    blank_id: int = PAD_TOKEN_IDX,
    ghunnah_chars: tuple[str, ...] = GHUNNAH_CHARS,
    recitation_speed: str | None = "murattal",
    wave: Sequence[float] | np.ndarray | torch.Tensor | None = None,
    sampling_rate: int | None = None,
    max_ghunnah_frames: int | None = None,
    frames_per_extra_token: int | None = None,
    max_extra_tokens: int = MAX_EXTRA_TOKENS,
) -> tuple[torch.LongTensor, torch.FloatTensor, list[GhunnahDurationInfo]]:
    """Detect over-extended ``ن``/``م`` ghunnah spans using adaptive reader thresholds.

    Returns:
        ``(new_ids, new_probs, ghunnah_durations)``
    """
    spans = extract_token_spans(raw_seq, blank_id=blank_id)
    if len(spans) != len(ids):
        return ids, probs, []

    num_frames = int(raw_seq.shape[0])
    frame_duration_sec = infer_frame_duration_sec(
        num_frames=num_frames,
        wave=wave,
        sampling_rate=sampling_rate,
    )
    thresholds = compute_adaptive_ghunnah_thresholds(
        spans=spans,
        phonemes_level_vocab=phonemes_level_vocab,
        recitation_speed=recitation_speed,
        frame_duration_sec=frame_duration_sec,
        ghunnah_chars=ghunnah_chars,
        max_ghunnah_frames_override=max_ghunnah_frames,
        frames_per_extra_token_override=frames_per_extra_token,
    )
    active_voice_mask = _compute_active_voice_mask(wave=wave, num_frames=num_frames)

    ids_list = ids.tolist()
    probs_list = probs.tolist()
    chars = [phonemes_level_vocab.get(int(tok_id), "") for tok_id in ids_list]

    new_ids: list[int] = []
    new_probs: list[float] = []
    durations: list[GhunnahDurationInfo] = []

    i = 0
    n = len(spans)
    while i < n:
        token_id = ids_list[i]
        char = chars[i]

        if char in ghunnah_chars:
            j = i
            bridged_indices: set[int] = set()
            while True:
                while j + 1 < n and chars[j + 1] == char:
                    j += 1
                ghunnah_count = (j - i + 1) - len(bridged_indices)
                bridged = _find_bridged_release_index(
                    spans=spans,
                    chars=chars,
                    probs_list=probs_list,
                    group_start=i,
                    group_len=ghunnah_count,
                    j=j,
                    ghunnah_char=char,
                    max_ghunnah_frames=thresholds.max_ghunnah_frames,
                )
                if bridged is not None:
                    release_idx, intruder_idxs = bridged
                    bridged_indices.update(intruder_idxs)
                    j = release_idx
                else:
                    break

            group_len = (j - i + 1) - len(bridged_indices)

            if group_len >= 2:
                start_frame = spans[i][1]
                end_frame = spans[j][2]
                # Fallback if model omitted the release token after a long voiced hold.
                if (
                    group_len <= 3
                    and j + 1 < n
                    and (spans[j + 1][1] - spans[j][2] - 1)
                    >= max(8, thresholds.max_ghunnah_frames // 2)
                ):
                    end_frame = spans[j + 1][1] - 1
                raw_frames = end_frame - start_frame + 1

                if active_voice_mask is not None:
                    # Count voiced frames inside the span; always keep emitted token frames.
                    seg_mask = active_voice_mask[start_frame : end_frame + 1].copy()
                    for k in range(i, j + 1):
                        if k in bridged_indices:
                            continue
                        t0 = max(start_frame, spans[k][1]) - start_frame
                        t1 = min(end_frame, spans[k][2]) - start_frame
                        seg_mask[t0 : t1 + 1] = True
                    active_frames = int(seg_mask.sum())
                else:
                    active_frames = raw_frames

                is_exceeded = active_frames > thresholds.max_ghunnah_frames
                extra_count = 0
                if is_exceeded:
                    excess_frames = active_frames - thresholds.max_ghunnah_frames
                    raw_extra = (
                        excess_frames + thresholds.frames_per_extra_token - 1
                    ) // thresholds.frames_per_extra_token
                    extra_count = min(max_extra_tokens, max(1, raw_extra))

                for k in range(i, j + 1):
                    # Drop isolated spurious mid-hold token when the ghunnah is overlong.
                    if k in bridged_indices and is_exceeded:
                        continue
                    new_ids.append(ids_list[k])
                    new_probs.append(probs_list[k])

                for _ in range(extra_count):
                    new_ids.append(ids_list[j])
                    new_probs.append(probs_list[j])

                durations.append(
                    GhunnahDurationInfo(
                        phoneme=char,
                        start_frame=start_frame,
                        end_frame=end_frame,
                        raw_frames=raw_frames,
                        active_frames=active_frames,
                        max_allowed_frames=thresholds.max_ghunnah_frames,
                        duration_sec=round(active_frames * frame_duration_sec, 3),
                        max_allowed_sec=round(thresholds.max_ghunnah_sec, 3),
                        recitation_speed=thresholds.recitation_speed,
                        tempo_scale=round(thresholds.effective_scale, 3),
                        is_exceeded=is_exceeded,
                        added_tokens=extra_count,
                    )
                )
            else:
                for k in range(i, j + 1):
                    new_ids.append(ids_list[k])
                    new_probs.append(probs_list[k])

            i = j + 1
        else:
            new_ids.append(token_id)
            new_probs.append(probs_list[i])
            i += 1

    logger.debug(
        "Ghunnah duration normalization: speed=%s style_scale=%.2f observed_scale=%s "
        "anchors=%d effective_scale=%.2f max_frames=%d step=%d",
        thresholds.recitation_speed,
        thresholds.style_scale,
        f"{thresholds.observed_scale:.2f}" if thresholds.observed_scale is not None else "None",
        thresholds.anchor_count,
        thresholds.effective_scale,
        thresholds.max_ghunnah_frames,
        thresholds.frames_per_extra_token,
    )

    return (
        torch.LongTensor(new_ids),
        torch.FloatTensor(new_probs),
        durations,
    )
