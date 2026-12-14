"""Joint Ghunnah (-2..+10) + Madd (-4..+10) multi-length + smooth time-stretch dataset.

Combines:
  - Madd base clips across all 12 Tajweed Madd types (ا, ۥ, ۦ, Leen ي/و)
  - Ghunnah base clips across all 10 Tajweed Ghunnah types (ن, م, ں, ۾, Idgham ي/و)
with strictly aligned leak-free reciter splits (Train: 0,3,6,11,25,28 | Val: 30 | Test: 29).

Anti-shortcut & real-mic generalization:
  - Delta 0: 70% artifact-balanced cross-clip donor swap + 30% clean original anchor
  - Delta < 0 (-4..-1 for Madd, -2..-1 for Ghunnah): symmetric interior core trim
  - Delta > 0 (+1..+10): 60% RMS-matched donor chaining + 40% seamless phase-vocoder
    time-stretch of the host's own steady interior vowel/nasal core (teaches raw CTC
    to count continuously even on flat, zero-seam real human microphone holds!)
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset

from ..ghunnah_dataset.splicer import (
    SpliceResult,
    _join_two_segments,
    splice_multi_length_waveform,
    splice_three_segments,
)
from ..ghunnah_lora.augment import (
    apply_mic_room_augmentation,
    apply_speed_perturbation,
    rewrite_target_phonemes,
)
from ..ghunnah_lora.multilen_dataset import (
    ReciterDonorBank,
    TARGET_SAMPLE_RATE,
    build_base_normal_records,
    _sample_training_delta as _sample_ghunnah_delta,
)

MADD_EVAL_DELTAS: tuple[int, ...] = (-4, -2, 0, 2, 4, 6, 8, 10)
GHUNNAH_EVAL_DELTAS: tuple[int, ...] = (-2, 0, 2, 4, 6, 8, 10)


def build_base_madd_records(
    df: pd.DataFrame,
    dataset_dir: Path,
    max_duration_sec: float = 24.0,
) -> list[dict[str, Any]]:
    """Build normalized Madd base records from ``outputs/madd_duration_dataset/metadata.csv``."""
    records: list[dict[str, Any]] = []
    for rec in df.to_dict(orient="records"):
        dur = float(rec.get("clip_duration_sec") or 0.0)
        if dur <= 0.05 or dur > max_duration_sec:
            continue
        wav_path = Path(dataset_dir) / str(rec["audio_path"])
        if not wav_path.exists():
            continue
        ph_s = int(rec["madd_ph_start"])
        ph_e = int(rec["madd_ph_end"])
        target_ph = str(rec["target_phonemes"])
        sym = str(rec["madd_symbol"])
        if not (0 <= ph_s < ph_e <= len(target_ph)):
            continue
        if target_ph[ph_s:ph_e] != sym * (ph_e - ph_s):
            continue

        item = dict(rec)
        item["task_type"] = "madd"
        item["_wav_path"] = str(wav_path)
        item["_ph_span"] = (ph_s, ph_e)
        item["target_symbol"] = sym
        item["target_start_sec"] = float(rec["madd_start_sec"])
        item["target_end_sec"] = float(rec["madd_end_sec"])
        records.append(item)
    return records


class MaddDonorBank:
    """Strictly split-local pool of 1-symbol and 2-symbol vowel cores grouped by (reciter_id, symbol)."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        sample_rate: int = TARGET_SAMPLE_RATE,
        max_donors_per_key: int = 80,
        seed: int = 42,
    ) -> None:
        self.sample_rate = sample_rate
        self.bank: dict[tuple[int, str], list[tuple[str, np.ndarray, np.ndarray]]] = {}

        rng = np.random.default_rng(seed)
        grouped: dict[tuple[int, str], list[dict[str, Any]]] = {}
        for r in records:
            key = (int(r["reciter_id"]), str(r["madd_symbol"]))
            grouped.setdefault(key, []).append(r)

        for key, items in grouped.items():
            seen_src: set[str] = set()
            unique_items: list[dict[str, Any]] = []
            for oi in rng.permutation(len(items)):
                it = items[int(oi)]
                sid = str(it["source_id"])
                if sid in seen_src:
                    continue
                seen_src.add(sid)
                unique_items.append(it)
                if len(unique_items) >= max_donors_per_key:
                    break

            entries: list[tuple[str, np.ndarray, np.ndarray]] = []
            for it in unique_items:
                try:
                    wav, sr = sf.read(it["_wav_path"], dtype="float32", always_2d=False)
                    if wav.ndim == 2:
                        wav = wav.mean(axis=1)
                    if sr != sample_rate:
                        continue
                    m_s = max(0, int(round(float(it["madd_start_sec"]) * sample_rate)))
                    m_e = min(len(wav), int(round(float(it["madd_end_sec"]) * sample_rate)))
                    orig_n = max(1, int(it["original_symbol_count"]))
                    m_len = m_e - m_s
                    if m_len < 64:
                        continue
                    core_s = m_s + int(round(0.15 * m_len))
                    core_e = m_e - int(round(0.15 * m_len))
                    core = wav[core_s:core_e]
                    if len(core) < 48:
                        core = wav[m_s:m_e]

                    sym_samples = max(24, int(round(m_len / float(orig_n))))
                    len_2 = min(len(core), max(32, 2 * sym_samples))
                    len_1 = min(len(core), max(24, sym_samples))
                    mid = len(core) // 2
                    c2_s = max(0, mid - len_2 // 2)
                    c1_s = max(0, mid - len_1 // 2)
                    chunk_2 = np.asarray(core[c2_s : c2_s + len_2], dtype=np.float32).copy()
                    chunk_1 = np.asarray(core[c1_s : c1_s + len_1], dtype=np.float32).copy()
                    if len(chunk_2) >= 24 and len(chunk_1) >= 16:
                        entries.append((str(it["source_id"]), chunk_1, chunk_2))
                except Exception:
                    continue
            if entries:
                self.bank[key] = entries

    def sample_chunks_for_delta(
        self,
        reciter_id: int,
        madd_symbol: str,
        host_source_id: str,
        delta: int,
        rng: np.random.Generator,
    ) -> list[np.ndarray]:
        entries = self.bank.get((int(reciter_id), str(madd_symbol)), [])
        if not entries:
            return []
        other = [e for e in entries if e[0] != host_source_id]
        pool = other if other else entries

        if delta == 0:
            pick = pool[int(rng.integers(0, len(pool)))]
            return [pick[2]]
        if delta <= 0:
            return []

        use_smooth_single = bool(rng.random() < 0.55)
        fixed_pick = pool[int(rng.integers(0, len(pool)))] if use_smooth_single else None

        chunks: list[np.ndarray] = []
        rem = int(delta)
        while rem >= 2:
            pick = fixed_pick if fixed_pick is not None else pool[int(rng.integers(0, len(pool)))]
            chunks.append(pick[2])
            rem -= 2
        if rem == 1:
            pick = fixed_pick if fixed_pick is not None else pool[int(rng.integers(0, len(pool)))]
            chunks.append(pick[1])
        return chunks


def smooth_stretch_span_waveform(
    audio: np.ndarray,
    span_start_sec: float,
    span_end_sec: float,
    original_symbol_count: int,
    delta_symbols: int,
    sample_rate: int = TARGET_SAMPLE_RATE,
    crossfade_ms: float = 10.0,
) -> SpliceResult | None:
    """Seamlessly stretch ONLY the steady interior vowel/nasal core via phase vocoder.

    Produces a completely smooth, pitch-preserved, zero-seam sustain matching real
    human long Madd / Ghunnah microphone holds (fixes CTC blank collapse on flat drones!).
    """
    if delta_symbols <= 0:
        return None
    wav = np.asarray(audio, dtype=np.float32)
    n_samples = len(wav)
    orig_n = max(1, int(original_symbol_count))
    target_n = orig_n + int(delta_symbols)

    s_idx = max(0, min(n_samples - 1, int(round(span_start_sec * sample_rate))))
    e_idx = max(s_idx + 64, min(n_samples, int(round(span_end_sec * sample_rate))))
    span = wav[s_idx:e_idx]
    span_len = len(span)
    if span_len < 320:  # < 20 ms too short for phase vocoder
        return None

    # Keep natural onset (20%) & release (20%) untouched; stretch only middle 60%
    left_len = max(32, int(round(0.20 * span_len)))
    right_len = max(32, int(round(0.20 * span_len)))
    mid_core = span[left_len : max(left_len + 128, span_len - right_len)]
    if len(mid_core) < 160:
        return None

    # Desired total span length = span_len * (target_n / orig_n)
    desired_total = int(round(span_len * (target_n / float(orig_n))))
    desired_mid = max(len(mid_core) + 64, desired_total - left_len - right_len)
    # librosa.effects.time_stretch: rate < 1.0 slows down (stretches longer)
    rate = float(np.clip(len(mid_core) / float(desired_mid), 0.14, 0.92))
    try:
        n_fft = 256 if len(mid_core) < 512 else 512
        stretched_mid = librosa.effects.time_stretch(
            mid_core, rate=rate, n_fft=n_fft
        ).astype(np.float32)
    except Exception:
        return None

    if len(stretched_mid) <= len(mid_core) or not np.all(np.isfinite(stretched_mid)):
        return None

    prefix = np.concatenate([wav[:s_idx], span[:left_len]]).astype(np.float32, copy=False)
    suffix = np.concatenate([span[span_len - right_len :], wav[e_idx:]]).astype(
        np.float32, copy=False
    )
    out_wav, j1, j2 = splice_three_segments(
        prefix, stretched_mid, suffix, sample_rate=sample_rate, crossfade_ms=crossfade_ms
    )
    suffix_tail = len(wav) - e_idx
    new_end = max(s_idx + 32, len(out_wav) - suffix_tail)
    return SpliceResult(
        audio=out_wav,
        ghunnah_start_sec=s_idx / float(sample_rate),
        ghunnah_end_sec=new_end / float(sample_rate),
        splice_timestamp_sec=j1 / float(sample_rate),
        splice_end_timestamp_sec=j2 / float(sample_rate),
        duration_sec=len(out_wav) / float(sample_rate),
        splice_mode_used="smooth_time_stretch",
    )


def _sample_madd_delta(orig_n: int, rng: np.random.Generator) -> int:
    """Balanced delta sampling for Madd (-4..-1 short, 0 normal, +1..+10 extended)."""
    # Ensure target_n = orig_n + delta >= 1
    min_delta = max(-4, 1 - orig_n)
    bucket = float(rng.random())

    # Shortened Madd (only possible when orig_n >= 2)
    if min_delta < 0 and bucket < 0.22:
        if orig_n >= 6:
            # Lazim (6): test cutting to 2 (-4), 3 (-3), 4 (-2), 5 (-1)
            choices = [-4, -3, -2, -1]
        elif orig_n >= 4:
            # Muttasil / Munfasil / Aared (4/5): cut to 1 (-3), 2 (-2), 3 (-1)
            choices = [d for d in (-3, -2, -1) if orig_n + d >= 1]
        else:
            # Tabii / Badal / Iwad / Silah Sughra (2) or Leen (2/3): cut by -1 (or -2)
            choices = [d for d in (-2, -1) if orig_n + d >= 1]
        return int(choices[int(rng.integers(0, len(choices)))])

    if bucket < 0.44:
        return 0  # Normal Madd (well-weighted so subtle errors stay razor-sharp!)

    if bucket < 0.68:
        # Subtle / mild extension (+1, +2, +3) — highest weight for crisp boundary detection
        return int(rng.integers(1, 4))

    if bucket < 0.86:
        # Medium extension (+4, +5, +6)
        return int(rng.integers(4, 7))

    # Long extension (+7, +8, +9, +10), capped so total target_n <= 16
    max_d = max(4, min(10, 16 - orig_n))
    lo = min(7, max_d)
    return int(rng.integers(lo, max_d + 1))


def _classify_delta(delta: int) -> str:
    if delta < 0:
        return "short"
    if delta == 0:
        return "normal"
    return "extended"


class JointGhunnahMaddTrainDataset(Dataset):
    """Unified on-the-fly multi-length dataset mixing Ghunnah (-2..+10) & Madd (-4..+10)."""

    def __init__(
        self,
        ghunnah_records: list[dict[str, Any]],
        ghunnah_donor_bank: ReciterDonorBank,
        madd_records: list[dict[str, Any]],
        madd_donor_bank: MaddDonorBank,
        phoneme_vocab: dict[str, int],
        *,
        madd_ratio: float = 0.55,
        anchor_clean_prob: float = 0.20,
        smooth_stretch_prob: float = 0.40,
        speed_aug_prob: float = 0.55,
        mic_aug_prob: float = 0.65,
        speed_range: tuple[float, float] = (0.90, 1.12),
        snr_db_range: tuple[float, float] = (12.0, 30.0),
        max_duration_sec: float = 28.0,
        seed: int = 42,
    ) -> None:
        self.ghunnah_records = list(ghunnah_records)
        self.ghunnah_donor_bank = ghunnah_donor_bank
        self.madd_records = list(madd_records)
        self.madd_donor_bank = madd_donor_bank
        self.phoneme_vocab = phoneme_vocab

        self.anchor_clean_prob = anchor_clean_prob
        self.smooth_stretch_prob = smooth_stretch_prob
        self.speed_aug_prob = speed_aug_prob
        self.mic_aug_prob = mic_aug_prob
        self.speed_range = speed_range
        self.snr_db_range = snr_db_range
        self.max_duration_sec = max_duration_sec
        self.seed = seed
        self._epoch = 0

        # Unified list: [all ghunnah_records] + [all madd_records]
        self.records: list[dict[str, Any]] = []
        for r in self.ghunnah_records:
            it = dict(r)
            it["task_type"] = "ghunnah"
            self.records.append(it)
        for r in self.madd_records:
            it = dict(r)
            it["task_type"] = "madd"
            self.records.append(it)

        # Compute balanced per-sample weights:
        #   - Total mass: madd_ratio on Madd, (1 - madd_ratio) on Ghunnah
        #   - Inside Madd: inverse-sqrt balancing across all 12 Madd types so rare types
        #     (lazim_kalimi, lazim_harfi, leen, silah_kubra, muttasil_waqf) get rich signal
        #   - Inside Ghunnah: balanced across context_level & consonant
        n_g = max(1, len(self.ghunnah_records))
        n_m = max(1, len(self.madd_records))
        g_ctx_cnt = Counter((str(r["context_level"]), str(r["ghunnah_consonant"])) for r in self.ghunnah_records)
        m_type_cnt = Counter(str(r["madd_type"]) for r in self.madd_records)

        raw_g_w = [
            1.0 / (g_ctx_cnt[(str(r["context_level"]), str(r["ghunnah_consonant"]))] ** 0.5)
            for r in self.ghunnah_records
        ]
        raw_m_w = [
            1.0 / (m_type_cnt[str(r["madd_type"])] ** 0.65)
            for r in self.madd_records
        ]
        sum_g = sum(raw_g_w) or 1.0
        sum_m = sum(raw_m_w) or 1.0

        self.sample_weights: list[float] = (
            [(1.0 - madd_ratio) * (w / sum_g) for w in raw_g_w]
            + [madd_ratio * (w / sum_m) for w in raw_m_w]
        )

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        worker_info = torch.utils.data.get_worker_info()
        w_id = worker_info.id if worker_info is not None else 0
        rng = np.random.default_rng(
            (self.seed * 100003) + (self._epoch * 10007) + idx * 31 + w_id
        )

        wav, _ = sf.read(rec["_wav_path"], dtype="float32", always_2d=False)
        if wav.ndim == 2:
            wav = wav.mean(axis=1)

        task = str(rec["task_type"])
        orig_n = int(rec["original_symbol_count"])
        ctx = str(rec["context_level"])

        if task == "madd":
            sym = str(rec["madd_symbol"])
            t_start = float(rec["madd_start_sec"])
            t_end = float(rec["madd_end_sec"])
        else:
            sym = str(rec["ghunnah_symbol"])
            t_start = float(rec["ghunnah_start_sec"])
            t_end = float(rec["ghunnah_end_sec"])

        is_clean_anchor = (
            ctx in ("full_ayah", "multi_ayah_original")
            and rng.random() < self.anchor_clean_prob
        )

        spliced: SpliceResult | None = None
        if is_clean_anchor:
            delta = 0
            donors: list[np.ndarray] = []
        else:
            delta = (
                _sample_madd_delta(orig_n, rng)
                if task == "madd"
                else _sample_ghunnah_delta(orig_n, rng)
            )
            # 40% smooth phase-vocoder stretch for extended (+2..+10) so raw CTC learns
            # to count continuously on smooth, zero-seam real human holds!
            if delta >= 2 and rng.random() < self.smooth_stretch_prob:
                spliced = smooth_stretch_span_waveform(
                    audio=wav,
                    span_start_sec=t_start,
                    span_end_sec=t_end,
                    original_symbol_count=orig_n,
                    delta_symbols=delta,
                    sample_rate=TARGET_SAMPLE_RATE,
                )

            if spliced is None:
                if delta == 0:
                    if rng.random() < 0.70:
                        donors = (
                            self.madd_donor_bank.sample_chunks_for_delta(
                                int(rec["reciter_id"]), sym, str(rec["source_id"]), 0, rng
                            )
                            if task == "madd"
                            else self.ghunnah_donor_bank.sample_chunks_for_delta(
                                int(rec["reciter_id"]), sym, str(rec["source_id"]), 0, rng
                            )
                        )
                    else:
                        donors = []
                elif delta > 0:
                    donors = (
                        self.madd_donor_bank.sample_chunks_for_delta(
                            int(rec["reciter_id"]), sym, str(rec["source_id"]), delta, rng
                        )
                        if task == "madd"
                        else self.ghunnah_donor_bank.sample_chunks_for_delta(
                            int(rec["reciter_id"]), sym, str(rec["source_id"]), delta, rng
                        )
                    )
                else:
                    donors = []

        if spliced is None:
            spliced = splice_multi_length_waveform(
                audio=wav,
                ghunnah_start_sec=t_start,
                ghunnah_end_sec=t_end,
                original_symbol_count=orig_n,
                delta_symbols=delta,
                donor_chunks=donors,
                sample_rate=TARGET_SAMPLE_RATE,
            )

        out_wav = spliced.audio
        span_start = spliced.ghunnah_start_sec
        span_end = spliced.ghunnah_end_sec

        # Tighter global speaking-rate perturbation (0.90x–1.12x) preserves ±2 sharpness
        if not is_clean_anchor and rng.random() < self.speed_aug_prob:
            out_wav, speed = apply_speed_perturbation(
                out_wav, rng, speed_range=self.speed_range
            )
            span_start /= speed
            span_end /= speed

        # Real-world mic/room augmentation (noise, EQ, reverb, gain jitter)
        if not is_clean_anchor and rng.random() < self.mic_aug_prob:
            out_wav = apply_mic_room_augmentation(
                out_wav, rng, sample_rate=TARGET_SAMPLE_RATE, snr_db_range=self.snr_db_range
            )

        max_samples = int(self.max_duration_sec * TARGET_SAMPLE_RATE)
        if len(out_wav) > max_samples:
            out_wav = out_wav[:max_samples]

        target_n = max(1, orig_n + delta)
        target_ph = rewrite_target_phonemes(
            str(rec["target_phonemes"]), rec["_ph_span"], sym, target_n
        )
        target_ids = [int(self.phoneme_vocab[ch]) for ch in target_ph if ch in self.phoneme_vocab]

        meta = {
            "task_type": task,
            "clip_id": f"{rec['clip_id']}_d{delta:+d}",
            "pair_id": rec.get("pair_id", rec["clip_id"]),
            "context_level": ctx,
            "madd_type": rec.get("madd_type", ""),
            "target_symbol": sym,
            "original_symbol_count": orig_n,
            "target_symbol_count": target_n,
            "delta_symbols": delta,
            "duration_class": _classify_delta(delta),
            "span_start_sec": span_start,
            "span_end_sec": span_end,
            "target_phonemes": target_ph,
        }
        return {
            "waveform": np.asarray(out_wav, dtype=np.float32),
            "target_ids": target_ids,
            "meta": meta,
        }


class MaddMultiLengthEvalDataset(Dataset):
    """Deterministic multi-length Madd benchmark across ``deltas=(-4, -2, 0, +2, +4, +6, +8, +10)``."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        donor_bank: MaddDonorBank,
        phoneme_vocab: dict[str, int],
        *,
        eval_deltas: Sequence[int] = MADD_EVAL_DELTAS,
        noisy: bool = False,
        noisy_snr_db: tuple[float, float] = (13.0, 22.0),
        max_clips_per_type: int | None = None,
        seed: int = 2026,
    ) -> None:
        self.donor_bank = donor_bank
        self.phoneme_vocab = phoneme_vocab
        self.noisy = noisy
        self.noisy_snr_db = noisy_snr_db
        self.seed = seed

        rng = np.random.default_rng(seed)
        selected: list[dict[str, Any]] = []
        if max_clips_per_type is not None:
            by_type: dict[str, list[dict[str, Any]]] = {}
            for r in records:
                by_type.setdefault(str(r["madd_type"]), []).append(r)
            for mt in sorted(by_type.keys()):
                items = by_type[mt]
                if len(items) > max_clips_per_type:
                    idxs = sorted(
                        rng.choice(len(items), size=max_clips_per_type, replace=False).tolist()
                    )
                    selected.extend([items[i] for i in idxs])
                else:
                    selected.extend(items)
        else:
            selected = list(records)

        self.items: list[tuple[dict[str, Any], int, int]] = []
        for idx, r in enumerate(selected):
            orig_n = int(r["original_symbol_count"])
            for d in eval_deltas:
                # For orig_n == 2, allow -1 as the short probe instead of skipping short entirely
                eff_d = -1 if (d == -2 and orig_n == 2) else int(d)
                if orig_n + eff_d < 1 or orig_n + eff_d > 16:
                    continue
                # Avoid duplicate deltas on same base clip
                if any(it[2] == idx and it[1] == eff_d for it in self.items):
                    continue
                self.items.append((r, eff_d, idx))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, item_idx: int) -> dict[str, Any]:
        rec, delta, base_idx = self.items[item_idx]
        rng = np.random.default_rng(
            self.seed + base_idx * 997 + (delta + 20) * 31 + (7 if self.noisy else 0)
        )

        wav, _ = sf.read(rec["_wav_path"], dtype="float32", always_2d=False)
        if wav.ndim == 2:
            wav = wav.mean(axis=1)

        orig_n = int(rec["original_symbol_count"])
        sym = str(rec["madd_symbol"])
        m_start = float(rec["madd_start_sec"])
        m_end = float(rec["madd_end_sec"])

        # Mix 50% smooth time-stretch and 50% donor chaining on extended eval items
        # so evaluation honestly tests BOTH smooth human-like holds and spliced holds!
        spliced: SpliceResult | None = None
        if delta >= 2 and (base_idx % 2 == 1):
            spliced = smooth_stretch_span_waveform(
                audio=wav,
                span_start_sec=m_start,
                span_end_sec=m_end,
                original_symbol_count=orig_n,
                delta_symbols=delta,
                sample_rate=TARGET_SAMPLE_RATE,
            )

        if spliced is None:
            if delta == 0:
                donors = (
                    self.donor_bank.sample_chunks_for_delta(
                        int(rec["reciter_id"]), sym, str(rec["source_id"]), 0, rng
                    )
                    if (base_idx % 2 == 0)
                    else []
                )
            elif delta > 0:
                donors = self.donor_bank.sample_chunks_for_delta(
                    int(rec["reciter_id"]), sym, str(rec["source_id"]), delta, rng
                )
            else:
                donors = []

            spliced = splice_multi_length_waveform(
                audio=wav,
                ghunnah_start_sec=m_start,
                ghunnah_end_sec=m_end,
                original_symbol_count=orig_n,
                delta_symbols=delta,
                donor_chunks=donors,
                sample_rate=TARGET_SAMPLE_RATE,
            )

        out_wav = spliced.audio
        if self.noisy:
            out_wav = apply_mic_room_augmentation(
                out_wav,
                rng,
                sample_rate=TARGET_SAMPLE_RATE,
                snr_db_range=self.noisy_snr_db,
                force_all=True,
            )

        target_n = max(1, orig_n + delta)
        target_ph = rewrite_target_phonemes(
            str(rec["target_phonemes"]), rec["_ph_span"], sym, target_n
        )
        target_ids = [int(self.phoneme_vocab[ch]) for ch in target_ph if ch in self.phoneme_vocab]

        meta = dict(rec)
        meta["task_type"] = "madd"
        meta["clip_id"] = f"{rec['clip_id']}_d{delta:+d}_{'noisy' if self.noisy else 'clean'}"
        meta["target_phonemes"] = target_ph
        meta["target_symbol_count"] = target_n
        meta["delta_symbols"] = delta
        meta["duration_class"] = _classify_delta(delta)
        meta["ghunnah_symbol"] = sym  # compatible with shared eval helpers
        meta["ghunnah_consonant"] = str(rec["madd_family"])
        meta["ghunnah_start_sec"] = spliced.ghunnah_start_sec
        meta["ghunnah_end_sec"] = spliced.ghunnah_end_sec
        meta["clip_duration_sec"] = len(out_wav) / float(TARGET_SAMPLE_RATE)
        meta["is_noisy"] = self.noisy

        return {
            "waveform": np.asarray(out_wav, dtype=np.float32),
            "target_ids": target_ids,
            "meta": meta,
        }


class JointWeightedLengthBatchSampler(torch.utils.data.BatchSampler):
    """Weighted sampling balancing Ghunnah & all 12 Madd types, length-grouped to minimize padding."""

    def __init__(
        self,
        dataset: JointGhunnahMaddTrainDataset,
        batch_size: int,
        samples_per_epoch: int,
        seed: int = 42,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.samples_per_epoch = int(samples_per_epoch)
        self.seed = int(seed)
        self._epoch = 0

        self.durations = np.array(
            [float(r.get("clip_duration_sec") or 2.0) for r in dataset.records],
            dtype=np.float64,
        )
        w = np.asarray(dataset.sample_weights, dtype=np.float64)
        self.probs = w / np.sum(w)

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return self.samples_per_epoch // self.batch_size

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self._epoch * 7919)
        drawn = rng.choice(
            len(self.dataset), size=self.samples_per_epoch, replace=True, p=self.probs
        )
        # Sort within mega-batches of 64 to keep padding minimal
        batches: list[list[int]] = []
        mega = max(self.batch_size * 12, 48)
        for i in range(0, len(drawn), mega):
            chunk = drawn[i : i + mega]
            order = np.argsort(self.durations[chunk])
            sorted_chunk = chunk[order]
            for j in range(0, len(sorted_chunk), self.batch_size):
                b = sorted_chunk[j : j + self.batch_size].tolist()
                if len(b) == self.batch_size:
                    batches.append(b)
        rng.shuffle(batches)
        for b in batches:
            yield b
