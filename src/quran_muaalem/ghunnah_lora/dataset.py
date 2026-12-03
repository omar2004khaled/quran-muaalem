"""Leak-free multi-context dataset and balanced sampling for ghunnah LoRA CTC training."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import BatchSampler, Dataset, WeightedRandomSampler

TARGET_SAMPLE_RATE = 16000


def build_clean_splits(
    df: pd.DataFrame,
    val_reciters: Sequence[int] | None = None,
    test_reciters: Sequence[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build guaranteed leak-free train/val/test DataFrames grouped strictly by reciter_id.

    Defaults to selecting a reciter with substantial ``multi_ayah_original`` coverage
    for validation (reciter 30: 300 isolated, 300 window_2_words, 300 full_ayah,
    118 multi_ayah_original) and holding out reciter 29 as an untouched test set
    when those reciters are present.
    """
    df = df.copy()
    available_reciters = set(int(r) for r in df["reciter_id"].unique())

    if val_reciters is None:
        if 30 in available_reciters:
            val_set = {30}
        else:
            # Pick reciter with median multi_ayah_original count (non-zero if available)
            multi_by_rec = (
                df[df["context_level"] == "multi_ayah_original"]
                .groupby("reciter_id")
                .size()
                .sort_values()
            )
            if len(multi_by_rec) >= 2:
                val_set = {int(multi_by_rec.index[-2])}
            else:
                val_set = {sorted(available_reciters)[-1]}
    else:
        val_set = {int(r) for r in val_reciters}

    if test_reciters is None:
        if 29 in available_reciters and 29 not in val_set and len(available_reciters) >= 4:
            test_set = {29}
        else:
            test_set = set()
    else:
        test_set = {int(r) for r in test_reciters}

    train_set = available_reciters - val_set - test_set
    if not train_set or not val_set:
        raise ValueError(f"Invalid reciter split: train={train_set}, val={val_set}, test={test_set}")

    train_df = df[df["reciter_id"].isin(train_set)].reset_index(drop=True)
    val_df = df[df["reciter_id"].isin(val_set)].reset_index(drop=True)
    test_df = df[df["reciter_id"].isin(test_set)].reset_index(drop=True)

    # Strict zero-leakage assertions: reciter_id, source_id, pair_id, and donor_source_id
    for col in ("reciter_id", "source_id", "pair_id"):
        tr_vals = set(train_df[col].unique())
        va_vals = set(val_df[col].unique())
        te_vals = set(test_df[col].unique())
        assert len(tr_vals & va_vals) == 0, f"Leakage in {col} between train and val!"
        assert len(tr_vals & te_vals) == 0, f"Leakage in {col} between train and test!"
        assert len(va_vals & te_vals) == 0, f"Leakage in {col} between val and test!"

    if "donor_source_id" in df.columns:
        val_sources = set(val_df["source_id"].unique())
        train_donors = set(train_df["donor_source_id"].dropna().unique()) - {"self"}
        assert len(train_donors & val_sources) == 0, "Cross-split donor leakage detected!"

    split_summary = {
        "train_reciters": sorted(train_set),
        "val_reciters": sorted(val_set),
        "test_reciters": sorted(test_set),
        "train_clips": len(train_df),
        "val_clips": len(val_df),
        "test_clips": len(test_df),
        "train_by_context": dict(Counter(train_df["context_level"])),
        "val_by_context": dict(Counter(val_df["context_level"])),
        "val_by_consonant": dict(Counter(val_df["ghunnah_consonant"])),
        "zero_source_overlap": True,
        "zero_reciter_overlap": True,
        "zero_donor_leakage": True,
    }
    return train_df, val_df, test_df, split_summary


class GhunnahCTCDataset(Dataset):
    """PyTorch Dataset returning 16 kHz mono waveforms + CTC target token IDs."""

    def __init__(
        self,
        df: pd.DataFrame,
        dataset_dir: Path,
        phoneme_vocab: dict[str, int],
        max_duration_sec: float = 28.0,
    ):
        self.dataset_dir = Path(dataset_dir)
        self.phoneme_vocab = phoneme_vocab

        # Filter out any clip exceeding max_duration_sec or having unmapped tokens
        valid_rows: list[dict[str, Any]] = []
        for rec in df.to_dict(orient="records"):
            dur = float(rec.get("clip_duration_sec") or 0.0)
            if dur <= 0.05 or dur > max_duration_sec:
                continue
            target_ph = str(rec["target_phonemes"])
            tids = [phoneme_vocab.get(ch) for ch in target_ph]
            if not tids or any(t is None or t == 0 for t in tids):
                continue
            rec["_target_ids"] = [int(t) for t in tids]
            valid_rows.append(rec)

        self.records = valid_rows

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        wav_path = self.dataset_dir / rec["audio_path"]
        wav, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        if sr != TARGET_SAMPLE_RATE:
            raise ValueError(f"Expected {TARGET_SAMPLE_RATE} Hz WAV, got {sr} Hz for {wav_path}")
        return {
            "waveform": np.asarray(wav, dtype=np.float32),
            "target_ids": rec["_target_ids"],
            "meta": rec,
        }


def make_balanced_sampler(
    dataset: GhunnahCTCDataset,
    samples_per_epoch: int,
    seed: int = 42,
) -> WeightedRandomSampler:
    """Balance sampling equally across (context_level, duration_class) strata.

    Also gently balances ن vs م within each stratum so both consonants receive strong
    gradient signal across all 4 context levels.
    """
    strata = [
        (r["context_level"], r["duration_class"], r["ghunnah_consonant"])
        for r in dataset.records
    ]
    counts = Counter(strata)
    # Equal probability mass across each (context_level, duration_class) bucket,
    # and gently balanced consonant mix (sqrt inverse frequency inside each bucket)
    ctx_cls_counts = Counter((r["context_level"], r["duration_class"]) for r in dataset.records)
    weights = []
    for r in dataset.records:
        cc_key = (r["context_level"], r["duration_class"])
        full_key = (r["context_level"], r["duration_class"], r["ghunnah_consonant"])
        # Equal weight per (context_level, duration_class), mild consonant balancing
        w_ctx_cls = 1.0 / float(ctx_cls_counts[cc_key])
        cons_ratio = ctx_cls_counts[cc_key] / float(max(1, counts[full_key]))
        w = w_ctx_cls * (cons_ratio ** 0.35)
        weights.append(w)

    gen = torch.Generator()
    gen.manual_seed(seed)
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=samples_per_epoch,
        replacement=True,
        generator=gen,
    )


class LengthBucketedBalancedBatchSampler(BatchSampler):
    """Balanced (context_level, duration_class) sampling grouped by audio length to minimize padding."""

    def __init__(
        self,
        dataset: GhunnahCTCDataset,
        batch_size: int,
        samples_per_epoch: int,
        seed: int = 42,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.samples_per_epoch = samples_per_epoch
        self.seed = seed

    def __iter__(self):
        base_sampler = make_balanced_sampler(
            self.dataset, samples_per_epoch=self.samples_per_epoch, seed=self.seed
        )
        indices = list(base_sampler)
        # Sort by clip duration so paired micro-batch elements have nearly identical lengths
        indices.sort(key=lambda idx: float(self.dataset.records[idx].get("clip_duration_sec") or 0.0))
        batches = [
            indices[i : i + self.batch_size]
            for i in range(0, len(indices), self.batch_size)
        ]
        rng = np.random.default_rng(self.seed)
        order = rng.permutation(len(batches))
        for b_i in order:
            yield batches[int(b_i)]

    def __len__(self) -> int:
        return (self.samples_per_epoch + self.batch_size - 1) // self.batch_size


class CTCBatchCollator:
    """Collate variable-length waveforms via Wav2Vec2Bert feature extractor + padded CTC labels."""

    def __init__(self, feature_extractor, label_pad_id: int = -100):
        self.feature_extractor = feature_extractor
        self.label_pad_id = label_pad_id

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        waves = [b["waveform"] for b in batch]
        feats = self.feature_extractor(
            waves,
            sampling_rate=TARGET_SAMPLE_RATE,
            padding=True,
            return_tensors="pt",
        )
        max_t = max(len(b["target_ids"]) for b in batch)
        labels = torch.full((len(batch), max_t), self.label_pad_id, dtype=torch.long)
        target_lengths = torch.zeros(len(batch), dtype=torch.long)
        for i, b in enumerate(batch):
            tids = b["target_ids"]
            labels[i, : len(tids)] = torch.tensor(tids, dtype=torch.long)
            target_lengths[i] = len(tids)

        return {
            "input_features": feats["input_features"],
            "attention_mask": feats["attention_mask"],
            "labels": labels,
            "target_lengths": target_lengths,
            "wave_lengths": [len(w) for w in waves],
            "metas": [b["meta"] for b in batch],
        }
