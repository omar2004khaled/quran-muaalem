"""GPU-accelerated CTC forced alignment using Quran Muaalem (obadx/muaalem-model-v3_2).

Aligns each character in the space-free phonetic script to frame-level timestamps
so every ghunnah occurrence and every individual ghunnah symbol (e.g. each ن in نننن)
receives exact millisecond boundaries and confidence scores.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import sys
from typing import Sequence

sys.modules.setdefault("torchvision", None)  # type: ignore[arg-type]

import numpy as np
import torch
import torchaudio.functional as TAF
from transformers import AutoFeatureExtractor

from ..modeling.modeling_multi_level_ctc import Wav2Vec2BertForMultilevelCTC
from ..modeling.multi_level_tokenizer import MultiLevelTokenizer

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16000


@dataclass(frozen=True)
class AlignedSymbolSpan:
    """Frame- and time-aligned span for a single CTC target symbol."""

    char: str
    token_id: int
    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float
    log_prob: float

    @property
    def prob(self) -> float:
        return float(math.exp(self.log_prob))


@dataclass(frozen=True)
class AlignmentResult:
    """Full forced-alignment output for a source audio segment."""

    phonemes_nospace: str
    num_frames: int
    duration_sec: float
    sample_rate: int
    spans: list[AlignedSymbolSpan]
    mean_log_prob: float

    def char_range_to_seconds(
        self,
        char_start: int,
        char_end: int,
        max_outer_pad_sec: float = 0.040,
    ) -> tuple[float, float]:
        """Compute acoustically clean [start_sec, end_sec] for characters [char_start, char_end).

        Because CTC emits sharp token peaks separated by blank frames, the acoustic
        span of a phoneme run extends halfway into the adjacent blank gaps (clamped
        by ``max_outer_pad_sec``).
        """
        n = len(self.spans)
        if not (0 <= char_start < char_end <= n):
            raise ValueError(f"Invalid char range [{char_start}, {char_end}) for len={n}")

        first = self.spans[char_start]
        last = self.spans[char_end - 1]

        if char_start > 0:
            prev_end = self.spans[char_start - 1].end_sec
            mid_left = 0.5 * (prev_end + first.start_sec)
            start_sec = max(mid_left, first.start_sec - max_outer_pad_sec)
            start_sec = min(start_sec, first.start_sec)
        else:
            start_sec = max(0.0, first.start_sec - max_outer_pad_sec)

        if char_end < n:
            next_start = self.spans[char_end].start_sec
            mid_right = 0.5 * (last.end_sec + next_start)
            end_sec = min(mid_right, last.end_sec + max_outer_pad_sec)
            end_sec = max(end_sec, last.end_sec)
        else:
            end_sec = min(self.duration_sec, last.end_sec + max_outer_pad_sec)

        return float(max(0.0, start_sec)), float(min(self.duration_sec, end_sec))

    def ghunnah_symbol_boundaries_sec(
        self,
        char_start: int,
        char_end: int,
        max_outer_pad_sec: float = 0.035,
    ) -> list[float]:
        """Return ``N + 1`` monotonic boundary timestamps (sec) for an N-symbol ghunnah run.

        Index ``0`` is ``ghunnah_start_sec``, index ``N`` is ``ghunnah_end_sec``, and
        interior index ``k`` (``1 <= k < N``) is the acoustic midpoint between symbol
        ``k - 1`` and symbol ``k``.
        """
        g_start, g_end = self.char_range_to_seconds(
            char_start, char_end, max_outer_pad_sec=max_outer_pad_sec
        )
        run_spans = self.spans[char_start:char_end]
        boundaries = [g_start]
        for k in range(len(run_spans) - 1):
            mid = 0.5 * (run_spans[k].end_sec + run_spans[k + 1].start_sec)
            # Enforce strict monotonicity inside [g_start, g_end]
            mid = max(boundaries[-1], min(g_end, mid))
            boundaries.append(float(mid))
        boundaries.append(g_end)
        return boundaries

    def ghunnah_mean_prob(self, char_start: int, char_end: int) -> float:
        run_spans = self.spans[char_start:char_end]
        if not run_spans:
            return 0.0
        return float(np.mean([s.prob for s in run_spans]))


class CTCForcedAligner:
    """Runs Wav2Vec2BertForMultilevelCTC emissions + torchaudio CTC forced alignment."""

    def __init__(
        self,
        model_name_or_path: str = "obadx/muaalem-model-v3_2",
        device: str | None = None,
        dtype: torch.dtype | None = None,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if dtype is None:
            dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

        self.device = device
        self.dtype = dtype
        self.model_name_or_path = model_name_or_path

        logger.info("Loading CTC aligner model %s on %s (%s)", model_name_or_path, device, dtype)
        self.model = Wav2Vec2BertForMultilevelCTC.from_pretrained(model_name_or_path)
        self.model.to(device=device, dtype=dtype)
        self.model.eval()

        self.multi_level_tokenizer = MultiLevelTokenizer(model_name_or_path)
        self.phoneme_tokenizer = self.multi_level_tokenizer.level_to_tokenizer["phonemes"]
        self.processor = AutoFeatureExtractor.from_pretrained(model_name_or_path)
        self.phoneme_vocab: dict[str, int] = dict(self.phoneme_tokenizer.vocab["phonemes"])
        self.blank_id: int = int(self.model.config.pad_token_id)

    def encode_phonemes(self, phonemes_nospace: str) -> list[int] | None:
        """Encode every character in ``phonemes_nospace`` to its CTC token ID."""
        ids: list[int] = []
        for ch in phonemes_nospace:
            tid = self.phoneme_vocab.get(ch)
            if tid is None or tid == self.blank_id:
                return None
            ids.append(int(tid))
        return ids

    @staticmethod
    def _min_ctc_frames(target_ids: Sequence[int]) -> int:
        if not target_ids:
            return 0
        repeats = sum(
            1 for i in range(1, len(target_ids)) if target_ids[i] == target_ids[i - 1]
        )
        return len(target_ids) + repeats

    @torch.inference_mode()
    def align(
        self,
        waveform: np.ndarray,
        phonemes_nospace: str,
        sample_rate: int = TARGET_SAMPLE_RATE,
    ) -> AlignmentResult | None:
        """Align a single 16 kHz mono waveform to ``phonemes_nospace``.

        Returns ``None`` if encoding fails or the audio is too short for valid CTC alignment.
        """
        results = self.align_batch([waveform], [phonemes_nospace], sample_rate=sample_rate)
        return results[0]

    @torch.inference_mode()
    def align_batch(
        self,
        waveforms: Sequence[np.ndarray],
        phonemes_list: Sequence[str],
        sample_rate: int = TARGET_SAMPLE_RATE,
    ) -> list[AlignmentResult | None]:
        """Run batched GPU forward pass + CTC forced alignment for a batch of clips."""
        if sample_rate != TARGET_SAMPLE_RATE:
            raise ValueError(f"Expected sample_rate={TARGET_SAMPLE_RATE}, got {sample_rate}")
        if not waveforms:
            return []

        encoded_targets = [self.encode_phonemes(ph) for ph in phonemes_list]
        valid_indices = [i for i, tids in enumerate(encoded_targets) if tids]
        outputs: list[AlignmentResult | None] = [None] * len(waveforms)
        if not valid_indices:
            return outputs

        batch_waves = [np.asarray(waveforms[i], dtype=np.float32) for i in valid_indices]
        wave_lengths = [len(w) for w in batch_waves]

        features = self.processor(
            batch_waves,
            sampling_rate=sample_rate,
            padding=True,
            return_tensors="pt",
        )
        input_features = features["input_features"].to(device=self.device, dtype=self.dtype)
        attention_mask = features["attention_mask"].to(device=self.device, dtype=torch.long)

        model_out = self.model(
            input_features=input_features,
            attention_mask=attention_mask,
            return_dict=True,
        )
        logits = model_out.logits["phonemes"]  # (B, T_max, V)
        log_probs_batch = torch.log_softmax(logits.float(), dim=-1).cpu()

        # Compute exact valid output frame count per batch element
        input_feat_lens = attention_mask.sum(dim=-1).cpu()
        output_frame_lens = self.model._get_feat_extract_output_lengths(input_feat_lens).tolist()

        for b_idx, orig_idx in enumerate(valid_indices):
            tids = encoded_targets[orig_idx]
            assert tids is not None
            ph_str = phonemes_list[orig_idx]
            num_frames = int(min(output_frame_lens[b_idx], log_probs_batch.shape[1]))
            if num_frames < self._min_ctc_frames(tids):
                continue

            emission = log_probs_batch[b_idx, :num_frames, :].unsqueeze(0).contiguous()
            targets_t = torch.tensor([tids], dtype=torch.int32)

            try:
                aligned_tokens, scores = TAF.forced_align(
                    emission,
                    targets_t,
                    blank=self.blank_id,
                )
                merged = TAF.merge_tokens(
                    aligned_tokens[0],
                    scores[0],
                    blank=self.blank_id,
                )
            except Exception as exc:
                logger.warning("Forced alignment failed for sample %d: %s", orig_idx, exc)
                continue

            if len(merged) != len(tids):
                logger.warning(
                    "Merged span count mismatch (%d != %d) for sample %d",
                    len(merged),
                    len(tids),
                    orig_idx,
                )
                continue

            duration_sec = wave_lengths[b_idx] / float(sample_rate)
            frame_dur = duration_sec / float(num_frames)
            spans: list[AlignedSymbolSpan] = []
            for ch, expected_tid, tok_span in zip(ph_str, tids, merged):
                spans.append(
                    AlignedSymbolSpan(
                        char=ch,
                        token_id=int(expected_tid),
                        start_frame=int(tok_span.start),
                        end_frame=int(tok_span.end),
                        start_sec=float(tok_span.start * frame_dur),
                        end_sec=float(tok_span.end * frame_dur),
                        log_prob=float(tok_span.score),
                    )
                )

            mean_lp = float(np.mean([s.log_prob for s in spans])) if spans else -99.0
            outputs[orig_idx] = AlignmentResult(
                phonemes_nospace=ph_str,
                num_frames=num_frames,
                duration_sec=duration_sec,
                sample_rate=sample_rate,
                spans=spans,
                mean_log_prob=mean_lp,
            )

        return outputs
