"""Multi-length (-2..+10) + noise-augmented 24-layer LoRA CTC trainer & honest raw-CTC evaluator."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Sequence

sys.modules.setdefault("torchvision", None)  # type: ignore[arg-type]

import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoFeatureExtractor

from ..modeling.modeling_multi_level_ctc import Wav2Vec2BertForMultilevelCTC
from ..modeling.multi_level_tokenizer import MultiLevelTokenizer
from .dataset import CTCBatchCollator, TARGET_SAMPLE_RATE, build_clean_splits
from .eval_metrics import (
    compute_cer,
    decode_phonemes_with_spans,
    extract_target_ghunnah_count,
    levenshtein_distance,
)
from .lora_model import build_ghunnah_lora_model, load_ghunnah_lora_model
from .multilen_dataset import (
    ContextBalancedLengthBatchSampler,
    EVAL_DELTAS,
    MultiLengthGhunnahEvalDataset,
    MultiLengthGhunnahTrainDataset,
    ReciterDonorBank,
    build_base_normal_records,
)

logger = logging.getLogger(__name__)


@dataclass
class MultiLenTrainConfig:
    """Configuration for continuous multi-length (-2..+10) + noise-augmented 24-layer LoRA."""

    dataset_dir: Path
    output_dir: Path
    base_model: str = "obadx/muaalem-model-v3_2"
    seed: int = 42

    # LoRA settings (strictly all 24 encoder layers + existing CTC phoneme head)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    include_ffn: bool = True

    # Training hyperparameters
    epochs: int = 6
    samples_per_epoch: int = 3200
    batch_size: int = 8
    eval_batch_size: int = 8
    grad_accum_steps: int = 2
    num_workers: int = 4
    lr: float = 2e-4
    head_lr: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.08
    max_grad_norm: float = 1.0
    gradient_checkpointing: bool = True
    max_duration_sec: float = 30.0

    # Augmentation & anchor replay
    anchor_clean_prob: float = 0.20
    speed_aug_prob: float = 0.70
    mic_aug_prob: float = 0.70
    max_eval_clips_per_context: int = 40  # 40 * 4 contexts * 7 deltas = 1120 clips per clean/noisy eval
    max_cer_degradation: float = 0.025

    # Optional real unseen mic probe (evaluated purely on raw CTC output!)
    probe_audio: Path | None = None
    probe_sura: int = 114
    probe_aya: int = 1
    resume_from: Path | None = None


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_amp_dtype(device: str) -> torch.dtype:
    if device.startswith("cuda"):
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def _get_feat_output_lengths(model: torch.nn.Module, input_lengths: torch.Tensor) -> torch.Tensor:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base._get_feat_extract_output_lengths(input_lengths).to(torch.long)


def _build_cosine_lr_lambda(warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.05):
    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return _lr_lambda


def summarize_multilen_predictions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute honest raw-CTC metrics across deltas (-2, 0, +2, +4, +6, +8, +10)."""
    if not rows:
        return {"count": 0}

    targets = np.array([r["target_symbol_count"] for r in rows], dtype=np.float64)
    preds = np.array([r["pred_symbol_count"] for r in rows], dtype=np.float64)
    abs_err = np.abs(preds - targets)

    three_way_acc = float(np.mean([r["class_3way_correct"] for r in rows]))
    binary_ext_acc = float(np.mean([r["binary_ext_correct"] for r in rows]))
    exact_acc = float(np.mean([r["exact_count_correct"] for r in rows]))
    within1_acc = float(np.mean(abs_err <= 1.0))
    within2_acc = float(np.mean(abs_err <= 2.0))
    mae = float(np.mean(abs_err))

    # Pearson correlation between target count and predicted count
    corr = 0.0
    if np.std(targets) > 1e-8 and np.std(preds) > 1e-8:
        corr = float(np.corrcoef(targets, preds)[0, 1])

    total_edits = sum(int(r["edit_distance"]) for r in rows)
    total_ref = sum(int(r["ref_char_len"]) for r in rows)
    cer = total_edits / float(max(1, total_ref))

    # Clean normal full+multi CER (catastrophic forgetting guard)
    fm_norm = [
        r
        for r in rows
        if r["context_level"] in ("full_ayah", "multi_ayah_original")
        and int(r["delta_symbols"]) == 0
    ]
    fm_all = [r for r in rows if r["context_level"] in ("full_ayah", "multi_ayah_original")]
    fm_norm_cer = (
        sum(int(r["edit_distance"]) for r in fm_norm)
        / float(max(1, sum(int(r["ref_char_len"]) for r in fm_norm)))
        if fm_norm
        else cer
    )
    fm_all_cer = (
        sum(int(r["edit_distance"]) for r in fm_all)
        / float(max(1, sum(int(r["ref_char_len"]) for r in fm_all)))
        if fm_all
        else cer
    )

    by_delta: dict[str, dict[str, Any]] = {}
    for d in sorted({int(r["delta_symbols"]) for r in rows}):
        sub = [r for r in rows if int(r["delta_symbols"]) == d]
        st = np.array([r["target_symbol_count"] for r in sub], dtype=np.float64)
        sp = np.array([r["pred_symbol_count"] for r in sub], dtype=np.float64)
        se = np.abs(sp - st)
        by_delta[f"{d:+d}"] = {
            "count": len(sub),
            "target_mean": round(float(np.mean(st)), 3),
            "pred_mean": round(float(np.mean(sp)), 3),
            "mae": round(float(np.mean(se)), 3),
            "class_3way_acc": round(float(np.mean([r["class_3way_correct"] for r in sub])), 4),
            "binary_ext_acc": round(float(np.mean([r["binary_ext_correct"] for r in sub])), 4),
            "exact_acc": round(float(np.mean([r["exact_count_correct"] for r in sub])), 4),
            "within1_acc": round(float(np.mean(se <= 1.0)), 4),
        }

    return {
        "count": len(rows),
        "class_3way_acc": round(three_way_acc, 4),
        "binary_ext_acc": round(binary_ext_acc, 4),
        "exact_acc": round(exact_acc, 4),
        "within1_acc": round(within1_acc, 4),
        "within2_acc": round(within2_acc, 4),
        "mae": round(mae, 3),
        "pearson_r": round(corr, 4),
        "cer": round(cer, 4),
        "full_multi_normal_cer": round(fm_norm_cer, 4),
        "full_multi_all_cer": round(fm_all_cer, 4),
        "by_delta": by_delta,
    }


@torch.inference_mode()
def evaluate_multilen_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    id_to_token: dict[int, str],
    device: str,
    amp_dtype: torch.dtype,
    desc: str = "Eval",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run PURE raw CTC greedy decoding (NO acoustic estimator!) over a multi-length eval loader."""
    was_training = model.training
    model.eval()
    rows: list[dict[str, Any]] = []

    for batch in tqdm(loader, desc=desc, unit="batch"):
        input_features = batch["input_features"].to(device=device, dtype=amp_dtype)
        attention_mask = batch["attention_mask"].to(device=device, dtype=torch.long)

        with torch.amp.autocast(
            device_type="cuda" if device.startswith("cuda") else "cpu",
            dtype=amp_dtype,
            enabled=device.startswith("cuda"),
        ):
            out = model(
                input_features=input_features,
                attention_mask=attention_mask,
                return_dict=True,
            )
            logits = out.logits["phonemes"]

        pred_ids_batch = torch.argmax(logits, dim=-1).cpu().numpy()
        in_lens = attention_mask.sum(dim=-1).cpu()
        out_lens = _get_feat_output_lengths(model, in_lens).tolist()

        for b_idx, meta in enumerate(batch["metas"]):
            t_len = int(min(out_lens[b_idx], pred_ids_batch.shape[1]))
            dur_sec = batch["wave_lengths"][b_idx] / float(TARGET_SAMPLE_RATE)
            pred_text, emitted = decode_phonemes_with_spans(
                pred_ids_batch[b_idx, :t_len],
                id_to_token=id_to_token,
                duration_sec=dur_sec,
                blank_id=0,
            )

            target_ph = str(meta["target_phonemes"])
            orig_n = int(meta["original_symbol_count"])
            target_n = int(meta["target_symbol_count"])
            delta = int(meta["delta_symbols"])
            g_sym = str(meta["ghunnah_symbol"])
            g_start = float(meta["ghunnah_start_sec"])
            g_end = float(meta["ghunnah_end_sec"])
            ctx_level = str(meta["context_level"])

            pred_count = extract_target_ghunnah_count(
                emitted_tokens=emitted,
                ghunnah_symbol=g_sym,
                ghunnah_start_sec=g_start,
                ghunnah_end_sec=g_end,
                context_level=ctx_level,
            )

            true_cls = "short" if delta < 0 else ("normal" if delta == 0 else "extended")
            pred_cls = "short" if pred_count < orig_n else ("normal" if pred_count == orig_n else "extended")
            true_ext = delta > 0
            pred_ext = pred_count >= (orig_n + 1)

            edit_dist = levenshtein_distance(target_ph, pred_text)
            rows.append(
                {
                    "clip_id": meta["clip_id"],
                    "pair_id": meta["pair_id"],
                    "context_level": ctx_level,
                    "ghunnah_consonant": str(meta["ghunnah_consonant"]),
                    "ghunnah_symbol": g_sym,
                    "delta_symbols": delta,
                    "original_symbol_count": orig_n,
                    "target_symbol_count": target_n,
                    "pred_symbol_count": int(pred_count),
                    "true_class": true_cls,
                    "pred_class": pred_cls,
                    "class_3way_correct": int(pred_cls == true_cls),
                    "binary_ext_correct": int(pred_ext == true_ext),
                    "exact_count_correct": int(pred_count == target_n),
                    "edit_distance": int(edit_dist),
                    "ref_char_len": int(len(target_ph)),
                    "target_phonemes": target_ph,
                    "pred_phonemes": pred_text,
                }
            )

    if was_training:
        model.train()
    return rows, summarize_multilen_predictions(rows)


@torch.inference_mode()
def evaluate_real_probe_raw_ctc(
    model: torch.nn.Module,
    feature_extractor,
    id_to_token: dict[int, str],
    probe_audio: Path,
    device: str,
    amp_dtype: torch.dtype,
    probe_sura: int = 114,
    probe_aya: int = 1,
) -> dict[str, Any]:
    """Run PURE raw CTC decoding (NO acoustic estimator!) on a real unseen user recording."""
    wav, _ = librosa.load(str(probe_audio), sr=TARGET_SAMPLE_RATE, mono=True)
    dur_sec = len(wav) / float(TARGET_SAMPLE_RATE)
    feats = feature_extractor(wav, sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt")
    input_features = feats["input_features"].to(device=device, dtype=amp_dtype)
    attention_mask = feats["attention_mask"].to(device=device, dtype=torch.long)

    model.eval()
    with torch.amp.autocast(
        device_type="cuda" if device.startswith("cuda") else "cpu",
        dtype=amp_dtype,
        enabled=device.startswith("cuda"),
    ):
        logits = model(
            input_features=input_features,
            attention_mask=attention_mask,
            return_dict=True,
        ).logits["phonemes"]

    pred_ids = torch.argmax(logits, dim=-1)[0].cpu().numpy()
    pred_text, emitted = decode_phonemes_with_spans(
        pred_ids, id_to_token=id_to_token, duration_sec=dur_sec, blank_id=0
    )

    # Extract contiguous runs of ghunnah symbols emitted purely by CTC
    runs: list[dict[str, Any]] = []
    i = 0
    while i < len(emitted):
        ch = emitted[i].char
        j = i + 1
        while j < len(emitted) and emitted[j].char == ch:
            j += 1
        if ch in {"ن", "م", "ں", "۾"} and (j - i) >= 2:
            runs.append(
                {
                    "symbol": ch,
                    "raw_ctc_count": j - i,
                    "start_sec": round(emitted[i].start_sec, 3),
                    "end_sec": round(emitted[j - 1].end_sec, 3),
                }
            )
        i = j

    return {
        "audio": str(probe_audio),
        "duration_sec": round(dur_sec, 3),
        "raw_ctc_phonemes": pred_text,
        "raw_ctc_noon_count": pred_text.count("ن"),
        "ghunnah_runs": runs,
    }


def format_multilen_report(
    base_clean: dict[str, Any],
    base_noisy: dict[str, Any],
    lora_clean: dict[str, Any],
    lora_noisy: dict[str, Any],
    test_clean: dict[str, Any] | None = None,
    test_noisy: dict[str, Any] | None = None,
    probe_base: dict[str, Any] | None = None,
    probe_lora: dict[str, Any] | None = None,
) -> str:
    """Format a comprehensive, honest raw-CTC evaluation report."""
    lines = [
        "=" * 100,
        "MULTI-LENGTH (-2..+10) + NOISE-AUGMENTED 24-LAYER LoRA — HONEST RAW-CTC REPORT (NO ESTIMATOR)",
        "=" * 100,
        "",
        "1) Overall Validation Summary (Unseen Reciter 30, Pure Raw CTC)",
        f"  {'Metric':34s} | {'Base Clean':>10s} | {'LoRA Clean':>10s} | {'Base Noisy':>10s} | {'LoRA Noisy':>10s}",
        "  " + "-" * 86,
        f"  {'3-Way Acc (Short/Norm/Ext)':34s} | {100*base_clean['class_3way_acc']:9.2f}% | {100*lora_clean['class_3way_acc']:9.2f}% | {100*base_noisy['class_3way_acc']:9.2f}% | {100*lora_noisy['class_3way_acc']:9.2f}%",
        f"  {'Binary Extended Acc':34s} | {100*base_clean['binary_ext_acc']:9.2f}% | {100*lora_clean['binary_ext_acc']:9.2f}% | {100*base_noisy['binary_ext_acc']:9.2f}% | {100*lora_noisy['binary_ext_acc']:9.2f}%",
        f"  {'Exact Count Acc (pred==target)':34s} | {100*base_clean['exact_acc']:9.2f}% | {100*lora_clean['exact_acc']:9.2f}% | {100*base_noisy['exact_acc']:9.2f}% | {100*lora_noisy['exact_acc']:9.2f}%",
        f"  {'Within +-1 Symbol Acc':34s} | {100*base_clean['within1_acc']:9.2f}% | {100*lora_clean['within1_acc']:9.2f}% | {100*base_noisy['within1_acc']:9.2f}% | {100*lora_noisy['within1_acc']:9.2f}%",
        f"  {'Within +-2 Symbol Acc':34s} | {100*base_clean['within2_acc']:9.2f}% | {100*lora_clean['within2_acc']:9.2f}% | {100*base_noisy['within2_acc']:9.2f}% | {100*lora_noisy['within2_acc']:9.2f}%",
        f"  {'Count MAE (symbols)':34s} | {base_clean['mae']:10.3f} | {lora_clean['mae']:10.3f} | {base_noisy['mae']:10.3f} | {lora_noisy['mae']:10.3f}",
        f"  {'Target-Pred Pearson r':34s} | {base_clean['pearson_r']:10.4f} | {lora_clean['pearson_r']:10.4f} | {base_noisy['pearson_r']:10.4f} | {lora_noisy['pearson_r']:10.4f}",
        f"  {'Full+Multi Normal CER (Guard)':34s} | {100*base_clean['full_multi_normal_cer']:9.2f}% | {100*lora_clean['full_multi_normal_cer']:9.2f}% | {100*base_noisy['full_multi_normal_cer']:9.2f}% | {100*lora_noisy['full_multi_normal_cer']:9.2f}%",
        "",
        "2) Per-Delta Breakdown — LoRA Clean vs. LoRA Noisy (Validation Reciter 30)",
        f"  {'Delta':>6s} | {'Target':>6s} | {'Clean Pred':>10s} | {'Clean MAE':>9s} | {'Clean +-1%':>10s} | {'Noisy Pred':>10s} | {'Noisy MAE':>9s} | {'Noisy +-1%':>10s}",
        "  " + "-" * 90,
    ]
    for d_key in sorted(lora_clean["by_delta"].keys(), key=lambda s: int(s)):
        lc = lora_clean["by_delta"][d_key]
        ln = lora_noisy["by_delta"][d_key]
        lines.append(
            f"  {d_key:>6s} | {lc['target_mean']:6.2f} | {lc['pred_mean']:10.2f} | {lc['mae']:9.3f} | "
            f"{100*lc['within1_acc']:9.2f}% | {ln['pred_mean']:10.2f} | {ln['mae']:9.3f} | {100*ln['within1_acc']:9.2f}%"
        )

    if test_clean and test_noisy:
        lines.extend(
            [
                "",
                "3) Held-Out Test Reciter 29 — LoRA Clean vs. LoRA Noisy (Pure Raw CTC)",
                f"  Clean: 3-Way={100*test_clean['class_3way_acc']:.2f}% | BinExt={100*test_clean['binary_ext_acc']:.2f}% | Exact={100*test_clean['exact_acc']:.2f}% | +-1={100*test_clean['within1_acc']:.2f}% | MAE={test_clean['mae']:.3f} | r={test_clean['pearson_r']:.4f} | NormalCER={100*test_clean['full_multi_normal_cer']:.2f}%",
                f"  Noisy: 3-Way={100*test_noisy['class_3way_acc']:.2f}% | BinExt={100*test_noisy['binary_ext_acc']:.2f}% | Exact={100*test_noisy['exact_acc']:.2f}% | +-1={100*test_noisy['within1_acc']:.2f}% | MAE={test_noisy['mae']:.3f} | r={test_noisy['pearson_r']:.4f} | NormalCER={100*test_noisy['full_multi_normal_cer']:.2f}%",
                f"  {'Delta':>6s} | {'Target':>6s} | {'Clean Pred':>10s} | {'Clean MAE':>9s} | {'Clean +-1%':>10s} | {'Noisy Pred':>10s} | {'Noisy MAE':>9s} | {'Noisy +-1%':>10s}",
                "  " + "-" * 90,
            ]
        )
        for d_key in sorted(test_clean["by_delta"].keys(), key=lambda s: int(s)):
            tc = test_clean["by_delta"][d_key]
            tn = test_noisy["by_delta"][d_key]
            lines.append(
                f"  {d_key:>6s} | {tc['target_mean']:6.2f} | {tc['pred_mean']:10.2f} | {tc['mae']:9.3f} | "
                f"{100*tc['within1_acc']:9.2f}% | {tn['pred_mean']:10.2f} | {tn['mae']:9.3f} | {100*tn['within1_acc']:9.2f}%"
            )

    if probe_base and probe_lora:
        lines.extend(
            [
                "",
                "4) Real Unseen Mic Probe (Recording (7).mp3 — PURE RAW CTC, Estimator OFF)",
                f"  Base Model raw CTC : {probe_base['raw_ctc_phonemes']}  (ن count={probe_base['raw_ctc_noon_count']}, runs={probe_base['ghunnah_runs']})",
                f"  LoRA Model raw CTC : {probe_lora['raw_ctc_phonemes']}  (ن count={probe_lora['raw_ctc_noon_count']}, runs={probe_lora['ghunnah_runs']})",
            ]
        )

    lines.append("=" * 100)
    return "\n".join(lines)


def train_and_evaluate_multilen(cfg: MultiLenTrainConfig) -> dict[str, Any]:
    """Full end-to-end multi-length (-2..+10) + noise-augmented 24-layer LoRA training run."""
    _seed_everything(cfg.seed)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_dir = out_dir / "best_checkpoint"
    latest_ckpt_dir = out_dir / "latest_checkpoint"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = _get_amp_dtype(device)
    use_scaler = device.startswith("cuda") and amp_dtype == torch.float16
    logger.info("Multi-length training on device=%s, amp_dtype=%s", device, amp_dtype)

    # 1. Strictly leak-free reciter-grouped splits
    df = pd.read_csv(Path(cfg.dataset_dir) / "metadata.csv")
    train_df, val_df, test_df, split_summary = build_clean_splits(df)
    (out_dir / "split_summary.json").write_text(
        json.dumps(split_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    train_records = build_base_normal_records(train_df, cfg.dataset_dir, max_duration_sec=22.0)
    val_records = build_base_normal_records(val_df, cfg.dataset_dir, max_duration_sec=22.0)
    test_records = build_base_normal_records(test_df, cfg.dataset_dir, max_duration_sec=22.0)
    logger.info(
        "Base normal records: train=%d, val=%d, test=%d",
        len(train_records),
        len(val_records),
        len(test_records),
    )

    # Strictly split-local donor banks (ZERO cross-split donor leakage!)
    train_donors = ReciterDonorBank(train_records, seed=cfg.seed)
    val_donors = ReciterDonorBank(val_records, seed=cfg.seed + 100)
    test_donors = ReciterDonorBank(test_records, seed=cfg.seed + 200)

    # 2. Tokenizer & feature extractor
    tokenizer = MultiLevelTokenizer(cfg.base_model)
    phoneme_vocab: dict[str, int] = dict(tokenizer.level_to_tokenizer["phonemes"].vocab["phonemes"])
    id_to_token: dict[int, str] = {v: k for k, v in phoneme_vocab.items()}
    feature_extractor = AutoFeatureExtractor.from_pretrained(cfg.base_model)
    collator = CTCBatchCollator(feature_extractor=feature_extractor)

    train_ds = MultiLengthGhunnahTrainDataset(
        train_records,
        train_donors,
        phoneme_vocab,
        anchor_clean_prob=cfg.anchor_clean_prob,
        speed_aug_prob=cfg.speed_aug_prob,
        mic_aug_prob=cfg.mic_aug_prob,
        max_duration_sec=cfg.max_duration_sec,
        seed=cfg.seed,
    )
    val_clean_ds = MultiLengthGhunnahEvalDataset(
        val_records,
        val_donors,
        phoneme_vocab,
        eval_deltas=EVAL_DELTAS,
        noisy=False,
        max_clips_per_context=cfg.max_eval_clips_per_context,
        seed=cfg.seed + 1000,
    )
    val_noisy_ds = MultiLengthGhunnahEvalDataset(
        val_records,
        val_donors,
        phoneme_vocab,
        eval_deltas=EVAL_DELTAS,
        noisy=True,
        max_clips_per_context=cfg.max_eval_clips_per_context,
        seed=cfg.seed + 2000,
    )

    val_clean_loader = DataLoader(
        val_clean_ds,
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collator,
    )
    val_noisy_loader = DataLoader(
        val_noisy_ds,
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collator,
    )

    # 3. Baseline evaluation of untouched base model (Clean + Noisy + Real Probe)
    logger.info(
        "Evaluating untouched BASE model on val clean (%d) and noisy (%d)...",
        len(val_clean_ds),
        len(val_noisy_ds),
    )
    base_model = Wav2Vec2BertForMultilevelCTC.from_pretrained(cfg.base_model, dtype=amp_dtype).to(device)
    _, base_clean_m = evaluate_multilen_loader(
        base_model, val_clean_loader, id_to_token, device, amp_dtype, desc="Base Val Clean"
    )
    _, base_noisy_m = evaluate_multilen_loader(
        base_model, val_noisy_loader, id_to_token, device, amp_dtype, desc="Base Val Noisy"
    )
    probe_base = None
    if cfg.probe_audio and Path(cfg.probe_audio).exists():
        probe_base = evaluate_real_probe_raw_ctc(
            base_model, feature_extractor, id_to_token, Path(cfg.probe_audio), device, amp_dtype,
            probe_sura=cfg.probe_sura, probe_aya=cfg.probe_aya,
        )
        logger.info("BASE PROBE RAW CTC: %s", json.dumps(probe_base, ensure_ascii=False))

    base_fm_norm_cer = float(base_clean_m["full_multi_normal_cer"])
    logger.info(
        "BASE VAL | clean 3way=%.2f%% +-1=%.2f%% MAE=%.3f | noisy 3way=%.2f%% +-1=%.2f%% MAE=%.3f | normCER=%.2f%%",
        100 * base_clean_m["class_3way_acc"],
        100 * base_clean_m["within1_acc"],
        base_clean_m["mae"],
        100 * base_noisy_m["class_3way_acc"],
        100 * base_noisy_m["within1_acc"],
        base_noisy_m["mae"],
        100 * base_fm_norm_cer,
    )
    del base_model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    # 4. Build 24-layer LoRA model + trainable CTC phoneme head (optionally warm-starting from checkpoint)
    peft_model, lora_info = build_ghunnah_lora_model(
        base_model_name_or_path=cfg.base_model,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        include_ffn=cfg.include_ffn,
        gradient_checkpointing=cfg.gradient_checkpointing,
        base_dtype=amp_dtype,
    )
    if cfg.resume_from and (Path(cfg.resume_from) / "adapter_model.safetensors").exists():
        from safetensors.torch import load_file as _st_load
        from peft import set_peft_model_state_dict

        logger.info("Warm-starting 24-layer LoRA weights from %s", cfg.resume_from)
        ckpt_sd = _st_load(str(Path(cfg.resume_from) / "adapter_model.safetensors"))
        set_peft_model_state_dict(peft_model, ckpt_sd)
        # Keep trainable parameters in fp32 for stable AdamW updates
        for p in peft_model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    peft_model.to(device)
    (out_dir / "lora_config_summary.json").write_text(
        json.dumps(lora_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lora_params = [p for n, p in peft_model.named_parameters() if p.requires_grad and "level_to_lm_head.phonemes" not in n]
    head_params = [p for n, p in peft_model.named_parameters() if p.requires_grad and "level_to_lm_head.phonemes" in n]
    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay},
            {"params": head_params, "lr": cfg.head_lr, "weight_decay": 0.0},
        ]
    )

    micro_per_ep = math.ceil(cfg.samples_per_epoch / float(cfg.batch_size))
    opt_per_ep = math.ceil(micro_per_ep / float(cfg.grad_accum_steps))
    total_opt_steps = opt_per_ep * cfg.epochs
    warmup_steps = max(1, int(round(total_opt_steps * cfg.warmup_ratio)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _build_cosine_lr_lambda(warmup_steps, total_opt_steps)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    # 5. Training loop
    history_path = out_dir / "training_history.jsonl"
    if history_path.exists():
        history_path.unlink()
    history: list[dict[str, Any]] = []
    best_score = -1.0
    best_epoch = -1
    global_step = 0
    peak_vram_gb = 0.0

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        train_ds.set_epoch(epoch)
        batch_sampler = ContextBalancedLengthBatchSampler(
            train_records,
            batch_size=cfg.batch_size,
            samples_per_epoch=cfg.samples_per_epoch,
            seed=cfg.seed + epoch,
        )
        train_loader = DataLoader(
            train_ds,
            batch_sampler=batch_sampler,
            num_workers=cfg.num_workers,
            collate_fn=collator,
        )

        peft_model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        valid_micro = 0
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.epochs}", unit="step")
        for step_idx, batch in enumerate(pbar, start=1):
            input_features = batch["input_features"].to(device=device, dtype=amp_dtype)
            attention_mask = batch["attention_mask"].to(device=device, dtype=torch.long)
            labels = batch["labels"].to(device=device)
            target_lengths = batch["target_lengths"].to(device=device)

            with torch.amp.autocast(
                device_type="cuda" if device.startswith("cuda") else "cpu",
                dtype=amp_dtype,
                enabled=device.startswith("cuda"),
            ):
                logits = peft_model(
                    input_features=input_features,
                    attention_mask=attention_mask,
                    return_dict=True,
                ).logits["phonemes"]

            log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
            in_lens = _get_feat_output_lengths(peft_model, attention_mask.sum(dim=-1))
            in_lens = torch.clamp(in_lens, max=logits.shape[1])
            flat_targets = labels.masked_select(labels >= 0)

            with torch.backends.cudnn.flags(enabled=False):
                loss = F.ctc_loss(
                    log_probs,
                    flat_targets,
                    in_lens,
                    target_lengths,
                    blank=0,
                    reduction="mean",
                    zero_infinity=True,
                )

            if not torch.isfinite(loss):
                continue

            scaled = loss / float(cfg.grad_accum_steps)
            if use_scaler:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()

            running_loss += float(loss.item())
            valid_micro += 1

            if (step_idx % cfg.grad_accum_steps == 0) or (step_idx == len(train_loader)):
                if use_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(lora_params + head_params, cfg.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(lora_params + head_params, cfg.max_grad_norm)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                pbar.set_postfix(loss=f"{running_loss / max(1, valid_micro):.4f}", step=global_step)

        ep_vram = (
            torch.cuda.max_memory_allocated() / (1024.0 ** 3)
            if device.startswith("cuda")
            else 0.0
        )
        peak_vram_gb = max(peak_vram_gb, ep_vram)
        avg_loss = running_loss / float(max(1, valid_micro))

        # Evaluate raw CTC on Clean + Noisy Val
        _, val_clean_m = evaluate_multilen_loader(
            peft_model, val_clean_loader, id_to_token, device, amp_dtype, desc=f"Ep{epoch} Val Clean"
        )
        _, val_noisy_m = evaluate_multilen_loader(
            peft_model, val_noisy_loader, id_to_token, device, amp_dtype, desc=f"Ep{epoch} Val Noisy"
        )
        ep_probe = None
        if cfg.probe_audio and Path(cfg.probe_audio).exists():
            ep_probe = evaluate_real_probe_raw_ctc(
                peft_model, feature_extractor, id_to_token, Path(cfg.probe_audio), device, amp_dtype,
                probe_sura=cfg.probe_sura, probe_aya=cfg.probe_aya,
            )

        sel_score = (
            0.35 * val_clean_m["class_3way_acc"]
            + 0.25 * val_noisy_m["class_3way_acc"]
            + 0.25 * val_clean_m["within1_acc"]
            + 0.15 * val_clean_m["exact_acc"]
        )
        cer_guard_ok = val_clean_m["full_multi_normal_cer"] <= (base_fm_norm_cer + cfg.max_cer_degradation)
        is_best = bool(cer_guard_ok and sel_score > best_score)

        peft_model.save_pretrained(str(latest_ckpt_dir))
        if is_best:
            best_score = sel_score
            best_epoch = epoch
            peft_model.save_pretrained(str(best_ckpt_dir))

        rec = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": round(avg_loss, 5),
            "epoch_sec": round(time.time() - t0, 1),
            "peak_vram_gb": round(ep_vram, 2),
            "val_selection_score": round(sel_score, 4),
            "val_clean_3way": val_clean_m["class_3way_acc"],
            "val_clean_exact": val_clean_m["exact_acc"],
            "val_clean_within1": val_clean_m["within1_acc"],
            "val_clean_mae": val_clean_m["mae"],
            "val_noisy_3way": val_noisy_m["class_3way_acc"],
            "val_noisy_within1": val_noisy_m["within1_acc"],
            "val_noisy_mae": val_noisy_m["mae"],
            "val_full_multi_cer": val_clean_m["full_multi_normal_cer"],
            "cer_guard_passed": cer_guard_ok,
            "probe_raw_noon_count": ep_probe["raw_ctc_noon_count"] if ep_probe else None,
            "is_best": is_best,
        }
        history.append(rec)
        with history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        logger.info(
            "EPOCH %d | loss=%.4f | sel=%.2f%% | clean(3way=%.2f%% +-1=%.2f%% MAE=%.3f) | "
            "noisy(3way=%.2f%% +-1=%.2f%% MAE=%.3f) | normCER=%.2f%% (guard=%s) | probe_n=%s | %s",
            epoch,
            avg_loss,
            100 * sel_score,
            100 * val_clean_m["class_3way_acc"],
            100 * val_clean_m["within1_acc"],
            val_clean_m["mae"],
            100 * val_noisy_m["class_3way_acc"],
            100 * val_noisy_m["within1_acc"],
            val_noisy_m["mae"],
            100 * val_clean_m["full_multi_normal_cer"],
            cer_guard_ok,
            rec["probe_raw_noon_count"],
            "*** NEW BEST ***" if is_best else "",
        )

    # 6. Reload best checkpoint for final verified evaluation on Val + Held-Out Test + Real Probe
    if not best_ckpt_dir.exists():
        peft_model.save_pretrained(str(best_ckpt_dir))
        best_epoch = cfg.epochs

    del peft_model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    best_model = load_ghunnah_lora_model(
        best_ckpt_dir, base_model_name_or_path=cfg.base_model, dtype=amp_dtype
    ).to(device)
    best_model.eval()

    _, final_val_clean = evaluate_multilen_loader(
        best_model, val_clean_loader, id_to_token, device, amp_dtype, desc="Best Val Clean"
    )
    _, final_val_noisy = evaluate_multilen_loader(
        best_model, val_noisy_loader, id_to_token, device, amp_dtype, desc="Best Val Noisy"
    )

    test_clean_m, test_noisy_m = None, None
    if test_records:
        test_clean_ds = MultiLengthGhunnahEvalDataset(
            test_records,
            test_donors,
            phoneme_vocab,
            eval_deltas=EVAL_DELTAS,
            noisy=False,
            max_clips_per_context=cfg.max_eval_clips_per_context,
            seed=cfg.seed + 3000,
        )
        test_noisy_ds = MultiLengthGhunnahEvalDataset(
            test_records,
            test_donors,
            phoneme_vocab,
            eval_deltas=EVAL_DELTAS,
            noisy=True,
            max_clips_per_context=cfg.max_eval_clips_per_context,
            seed=cfg.seed + 4000,
        )
        test_clean_loader = DataLoader(
            test_clean_ds, batch_size=cfg.eval_batch_size, shuffle=False, num_workers=cfg.num_workers, collate_fn=collator
        )
        test_noisy_loader = DataLoader(
            test_noisy_ds, batch_size=cfg.eval_batch_size, shuffle=False, num_workers=cfg.num_workers, collate_fn=collator
        )
        _, test_clean_m = evaluate_multilen_loader(
            best_model, test_clean_loader, id_to_token, device, amp_dtype, desc="Best Test Clean"
        )
        _, test_noisy_m = evaluate_multilen_loader(
            best_model, test_noisy_loader, id_to_token, device, amp_dtype, desc="Best Test Noisy"
        )

    probe_lora = None
    if cfg.probe_audio and Path(cfg.probe_audio).exists():
        probe_lora = evaluate_real_probe_raw_ctc(
            best_model, feature_extractor, id_to_token, Path(cfg.probe_audio), device, amp_dtype,
            probe_sura=cfg.probe_sura, probe_aya=cfg.probe_aya,
        )
        logger.info("BEST LORA PROBE RAW CTC: %s", json.dumps(probe_lora, ensure_ascii=False))

    report = format_multilen_report(
        base_clean=base_clean_m,
        base_noisy=base_noisy_m,
        lora_clean=final_val_clean,
        lora_noisy=final_val_noisy,
        test_clean=test_clean_m,
        test_noisy=test_noisy_m,
        probe_base=probe_base,
        probe_lora=probe_lora,
    )
    (out_dir / "comparison_report.txt").write_text(report, encoding="utf-8")
    print("\n" + report, flush=True)

    payload = {
        "best_epoch": best_epoch,
        "best_checkpoint_dir": str(best_ckpt_dir),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "lora_info": lora_info,
        "split_summary": split_summary,
        "base_val_clean": base_clean_m,
        "base_val_noisy": base_noisy_m,
        "lora_val_clean": final_val_clean,
        "lora_val_noisy": final_val_noisy,
        "lora_test_clean": test_clean_m,
        "lora_test_noisy": test_noisy_m,
        "probe_base": probe_base,
        "probe_lora": probe_lora,
        "history": history,
    }
    (out_dir / "comparison_metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return payload
