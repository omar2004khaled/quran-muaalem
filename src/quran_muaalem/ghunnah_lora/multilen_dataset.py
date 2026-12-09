"""Continuous multi-length (-2..+10) + mic/noise-augmented dataset for 24-layer LoRA CTC training."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import BatchSampler, Dataset, WeightedRandomSampler

from ..ghunnah_dataset.splicer import splice_multi_length_waveform
from .augment import (
    apply_mic_room_augmentation,
    apply_speed_perturbation,
    locate_target_ghunnah_span,
    rewrite_target_phonemes,
)

TARGET_SAMPLE_RATE = 16000
TRAIN_DELTAS = (-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
EVAL_DELTAS = (-2, 0, 2, 4, 6, 8, 10)


def build_base_normal_records(
    df: pd.DataFrame,
    dataset_dir: Path,
    max_duration_sec: float = 24.0,
) -> list[dict[str, Any]]:
    """Collapse ``(normal_spliced, extended_plus2)`` pairs into base normal records with exact phoneme spans."""
    ext_map: dict[str, str] = {}
    for rec in df[df["duration_class"] == "extended_plus2"].to_dict(orient="records"):
        ext_map[str(rec["pair_id"])] = str(rec["target_phonemes"])

    records: list[dict[str, Any]] = []
    for rec in df[df["duration_class"] == "normal_spliced"].to_dict(orient="records"):
        dur = float(rec.get("clip_duration_sec") or 0.0)
        if dur <= 0.05 or dur > max_duration_sec:
            continue
        wav_path = Path(dataset_dir) / str(rec["audio_path"])
        if not wav_path.exists():
            continue
        pid = str(rec["pair_id"])
        norm_ph = str(rec["target_phonemes"])
        ext_ph = ext_map.get(pid, "")
        sym = str(rec["ghunnah_symbol"])
        orig_n = int(rec["original_symbol_count"])
        try:
            ph_span = locate_target_ghunnah_span(norm_ph, ext_ph, sym, orig_n)
        except ValueError:
            continue

        item = dict(rec)
        item["_wav_path"] = str(wav_path)
        item["_ph_span"] = ph_span
        records.append(item)
    return records


class ReciterDonorBank:
    """Strictly split-local pool of 1-symbol and 2-symbol nasal cores grouped by (reciter_id, symbol)."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        sample_rate: int = TARGET_SAMPLE_RATE,
        max_donors_per_key: int = 80,
        seed: int = 42,
    ) -> None:
        self.sample_rate = sample_rate
        # key = (reciter_id, ghunnah_symbol) -> list of (source_id, chunk_1sym, chunk_2sym)
        self.bank: dict[tuple[int, str], list[tuple[str, np.ndarray, np.ndarray]]] = {}

        rng = np.random.default_rng(seed)
        grouped: dict[tuple[int, str], list[dict[str, Any]]] = {}
        # Prefer full_ayah / window_2_words / isolated clips with clean ghunnah spans
        for r in records:
            key = (int(r["reciter_id"]), str(r["ghunnah_symbol"]))
            grouped.setdefault(key, []).append(r)

        for key, items in grouped.items():
            # Deduplicate by source_id so we get diverse donor utterances
            seen_src: set[str] = set()
            unique_items: list[dict[str, Any]] = []
            order = rng.permutation(len(items))
            for oi in order:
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
                    g_s = max(0, int(round(float(it["ghunnah_start_sec"]) * sample_rate)))
                    g_e = min(len(wav), int(round(float(it["ghunnah_end_sec"]) * sample_rate)))
                    orig_n = max(3, int(it["original_symbol_count"]))
                    g_len = g_e - g_s
                    if g_len < 64:
                        continue
                    # Extract steady interior nasal core (avoid onset/release transitions)
                    core_s = g_s + int(round(0.15 * g_len))
                    core_e = g_e - int(round(0.15 * g_len))
                    core = wav[core_s:core_e]
                    if len(core) < 48:
                        core = wav[g_s:g_e]

                    sym_samples = max(24, int(round(g_len / float(orig_n))))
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
        ghunnah_symbol: str,
        host_source_id: str,
        delta: int,
        rng: np.random.Generator,
    ) -> list[np.ndarray]:
        """Sample donor chunks matching ``delta`` symbols (strictly from the same reciter & split)."""
        entries = self.bank.get((int(reciter_id), str(ghunnah_symbol)), [])
        if not entries:
            return []

        other = [e for e in entries if e[0] != host_source_id]
        pool = other if other else entries

        if delta == 0:
            pick = pool[int(rng.integers(0, len(pool)))]
            return [pick[2]]  # 2-symbol chunk for balanced normal swap

        if delta <= 0:
            return []

        # 50% smooth single-donor continuous sustain (matches real steady human holds like Recording (7).mp3)
        # 50% multi-donor chaining (adds spectral/pitch diversity and prevents single-loop shortcuts)
        use_smooth_single = bool(rng.random() < 0.50)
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


def _sample_training_delta(orig_n: int, rng: np.random.Generator) -> int:
    """Balanced sampling across short (-2..-1), normal (0), mild (+1..+3), mid (+4..+6), long (+7..+10)."""
    # Ensure target_n = orig_n + delta >= 2 (so 2 to 14 nasal tokens for orig_n=4, 2 to 13 for orig_n=3)
    min_delta = max(-2, 2 - orig_n)
    bucket = float(rng.random())
    if bucket < 0.14:
        choices = [d for d in (-2, -1) if d >= min_delta]
        return int(choices[int(rng.integers(0, len(choices)))]) if choices else 0
    if bucket < 0.36:
        return 0
    if bucket < 0.58:
        return int(rng.choice([1, 2, 3]))
    if bucket < 0.79:
        return int(rng.choice([4, 5, 6]))
    return int(rng.choice([7, 8, 9, 10]))


def _classify_delta(delta: int) -> str:
    if delta < 0:
        return "short"
    if delta == 0:
        return "normal"
    return "extended"


class MultiLengthGhunnahTrainDataset(Dataset):
    """On-the-fly continuous multi-length (-2..+10) + speed + mic/room augmented training dataset."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        donor_bank: ReciterDonorBank,
        phoneme_vocab: dict[str, int],
        *,
        anchor_clean_prob: float = 0.20,
        speed_aug_prob: float = 0.70,
        mic_aug_prob: float = 0.70,
        speed_range: tuple[float, float] = (0.80, 1.25),
        snr_db_range: tuple[float, float] = (10.0, 30.0),
        max_duration_sec: float = 30.0,
        seed: int = 42,
    ) -> None:
        self.records = records
        self.donor_bank = donor_bank
        self.phoneme_vocab = phoneme_vocab
        self.anchor_clean_prob = anchor_clean_prob
        self.speed_aug_prob = speed_aug_prob
        self.mic_aug_prob = mic_aug_prob
        self.speed_range = speed_range
        self.snr_db_range = snr_db_range
        self.max_duration_sec = max_duration_sec
        self.seed = seed
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        # Deterministic per-(epoch, idx) + worker entropy RNG
        worker_info = torch.utils.data.get_worker_info()
        w_id = worker_info.id if worker_info is not None else 0
        rng = np.random.default_rng((self.seed * 100003) + (self._epoch * 10007) + idx * 31 + w_id)

        wav, sr = sf.read(rec["_wav_path"], dtype="float32", always_2d=False)
        if wav.ndim == 2:
            wav = wav.mean(axis=1)

        orig_n = int(rec["original_symbol_count"])
        sym = str(rec["ghunnah_symbol"])
        g_start = float(rec["ghunnah_start_sec"])
        g_end = float(rec["ghunnah_end_sec"])
        ctx = str(rec["context_level"])

        # Anchor replay: clean untouched full/multi-ayah clips preserve general CER & 10 Sifat heads
        is_clean_anchor = (
            ctx in ("full_ayah", "multi_ayah_original")
            and rng.random() < self.anchor_clean_prob
        )

        if is_clean_anchor:
            delta = 0
            donors: list[np.ndarray] = []
        else:
            delta = _sample_training_delta(orig_n, rng)
            if delta == 0:
                # 75% artifact-balanced swapped normal, 25% untouched clean normal
                if rng.random() < 0.75:
                    donors = self.donor_bank.sample_chunks_for_delta(
                        int(rec["reciter_id"]), sym, str(rec["source_id"]), 0, rng
                    )
                else:
                    donors = []
            elif delta > 0:
                donors = self.donor_bank.sample_chunks_for_delta(
                    int(rec["reciter_id"]), sym, str(rec["source_id"]), delta, rng
                )
            else:
                donors = []

        spliced = splice_multi_length_waveform(
            audio=wav,
            ghunnah_start_sec=g_start,
            ghunnah_end_sec=g_end,
            original_symbol_count=orig_n,
            delta_symbols=delta,
            donor_chunks=donors,
            sample_rate=TARGET_SAMPLE_RATE,
        )
        out_wav = spliced.audio
        out_g_start = spliced.ghunnah_start_sec
        out_g_end = spliced.ghunnah_end_sec

        # Generalization augmentations (skipped on clean anchor clips)
        if not is_clean_anchor:
            if rng.random() < self.speed_aug_prob:
                out_wav, speed = apply_speed_perturbation(out_wav, rng, speed_range=self.speed_range)
                out_g_start = out_g_start / speed
                out_g_end = out_g_end / speed
            if rng.random() < self.mic_aug_prob:
                out_wav = apply_mic_room_augmentation(
                    out_wav,
                    rng,
                    sample_rate=TARGET_SAMPLE_RATE,
                    snr_db_range=self.snr_db_range,
                )

        # Safety cap on extreme duration after slow speed warp
        max_samples = int(self.max_duration_sec * TARGET_SAMPLE_RATE)
        if len(out_wav) > max_samples:
            out_wav = out_wav[:max_samples]

        target_n = max(1, orig_n + delta)
        target_ph = rewrite_target_phonemes(
            str(rec["target_phonemes"]), rec["_ph_span"], sym, target_n
        )
        target_ids = [int(self.phoneme_vocab[ch]) for ch in target_ph if ch in self.phoneme_vocab]

        meta = dict(rec)
        meta["target_phonemes"] = target_ph
        meta["target_symbol_count"] = target_n
        meta["delta_symbols"] = delta
        meta["duration_class"] = _classify_delta(delta)
        meta["ghunnah_start_sec"] = out_g_start
        meta["ghunnah_end_sec"] = out_g_end
        meta["clip_duration_sec"] = len(out_wav) / float(TARGET_SAMPLE_RATE)
        meta["is_clean_anchor"] = is_clean_anchor

        return {
            "waveform": np.asarray(out_wav, dtype=np.float32),
            "target_ids": target_ids,
            "meta": meta,
        }


class MultiLengthGhunnahEvalDataset(Dataset):
    """Deterministic multi-length evaluation benchmark across ``deltas=(-2, 0, +2, +4, +6, +8, +10)``."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        donor_bank: ReciterDonorBank,
        phoneme_vocab: dict[str, int],
        *,
        eval_deltas: Sequence[int] = EVAL_DELTAS,
        noisy: bool = False,
        noisy_snr_db: tuple[float, float] = (13.0, 22.0),
        max_clips_per_context: int | None = None,
        seed: int = 1234,
    ) -> None:
        self.donor_bank = donor_bank
        self.phoneme_vocab = phoneme_vocab
        self.noisy = noisy
        self.noisy_snr_db = noisy_snr_db
        self.seed = seed

        # Optionally subsample base clips evenly per context level for fast validation
        rng = np.random.default_rng(seed)
        selected: list[dict[str, Any]] = []
        if max_clips_per_context is not None:
            by_ctx: dict[str, list[dict[str, Any]]] = {}
            for r in records:
                by_ctx.setdefault(str(r["context_level"]), []).append(r)
            for ctx in sorted(by_ctx.keys()):
                items = by_ctx[ctx]
                if len(items) > max_clips_per_context:
                    idxs = sorted(rng.choice(len(items), size=max_clips_per_context, replace=False).tolist())
                    selected.extend([items[i] for i in idxs])
                else:
                    selected.extend(items)
        else:
            selected = list(records)

        # Expand each base clip across every valid delta in eval_deltas
        self.items: list[tuple[dict[str, Any], int, int]] = []
        for idx, r in enumerate(selected):
            orig_n = int(r["original_symbol_count"])
            for d in eval_deltas:
                if orig_n + int(d) < 1:
                    continue
                self.items.append((r, int(d), idx))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, item_idx: int) -> dict[str, Any]:
        rec, delta, base_idx = self.items[item_idx]
        # Deterministic seed per (base_idx, delta, noisy) so eval is 100% identical across epochs
        rng = np.random.default_rng(self.seed + base_idx * 997 + (delta + 20) * 31 + (7 if self.noisy else 0))

        wav, _ = sf.read(rec["_wav_path"], dtype="float32", always_2d=False)
        if wav.ndim == 2:
            wav = wav.mean(axis=1)

        orig_n = int(rec["original_symbol_count"])
        sym = str(rec["ghunnah_symbol"])
        g_start = float(rec["ghunnah_start_sec"])
        g_end = float(rec["ghunnah_end_sec"])

        if delta == 0:
            # 50% artifact-balanced swapped normal, 50% untouched clean original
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
            ghunnah_start_sec=g_start,
            ghunnah_end_sec=g_end,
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
        meta["clip_id"] = f"{rec['pair_id']}_d{delta:+d}_{'noisy' if self.noisy else 'clean'}"
        meta["target_phonemes"] = target_ph
        meta["target_symbol_count"] = target_n
        meta["delta_symbols"] = delta
        meta["duration_class"] = _classify_delta(delta)
        meta["ghunnah_start_sec"] = spliced.ghunnah_start_sec
        meta["ghunnah_end_sec"] = spliced.ghunnah_end_sec
        meta["clip_duration_sec"] = len(out_wav) / float(TARGET_SAMPLE_RATE)
        meta["is_noisy"] = self.noisy

        return {
            "waveform": np.asarray(out_wav, dtype=np.float32),
            "target_ids": target_ids,
            "meta": meta,
        }


class ContextBalancedLengthBatchSampler(BatchSampler):
    """Balance sampling across context_level & consonant, grouped by duration to minimize padding."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        batch_size: int,
        samples_per_epoch: int,
        seed: int = 42,
    ) -> None:
        self.records = records
        self.batch_size = batch_size
        self.samples_per_epoch = samples_per_epoch
        self.seed = seed

    def __iter__(self):
        ctx_counts = Counter(r["context_level"] for r in self.records)
        full_counts = Counter((r["context_level"], r["ghunnah_consonant"]) for r in self.records)
        weights = []
        for r in self.records:
            c = r["context_level"]
            w_ctx = 1.0 / float(ctx_counts[c])
            cons_ratio = ctx_counts[c] / float(max(1, full_counts[(c, r["ghunnah_consonant"])]))
            weights.append(w_ctx * (cons_ratio ** 0.35))

        gen = torch.Generator()
        gen.manual_seed(self.seed)
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(weights, dtype=torch.double),
            num_samples=self.samples_per_epoch,
            replacement=True,
            generator=gen,
        )
        indices = list(sampler)
        indices.sort(key=lambda idx: float(self.records[idx].get("clip_duration_sec") or 0.0))
        batches = [
            indices[i : i + self.batch_size]
            for i in range(0, len(indices), self.batch_size)
        ]
        rng = np.random.default_rng(self.seed)
        for b_i in rng.permutation(len(batches)):
            yield batches[int(b_i)]

    def __len__(self) -> int:
        return (self.samples_per_epoch + self.batch_size - 1) // self.batch_size
