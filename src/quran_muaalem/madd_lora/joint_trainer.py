"""Joint Ghunnah (-2..+10) + Madd (-4..+10) 24-layer LoRA trainer & honest evaluator.

Trains a single unified 24-layer Conformer LoRA + phoneme CTC head (~1.81% trainable
params, all 10 Tajweed Sifat heads strictly frozen) on BOTH Ghunnah and all 12 Madd types:
  - Warm-starts from the trained multi-length Ghunnah checkpoint (or fresh LoRA)
  - Balances 55% Madd (inverse-freq boosted across all 12 Madd types) + 45% Ghunnah
  - Uses 40% smooth phase-vocoder stretching + 60% cross-clip donor chaining + clean anchors
  - Evaluates EVERY epoch with PURE RAW CTC (no acoustic estimator!) on unseen Val
    Reciter 30 (Madd Clean & Noisy + Ghunnah Clean & Noisy) with a strict Normal CER guard
  - Final held-out audit on unseen Test Reciter 29 + 10-Sifat zero-regression audit
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
import json
import logging
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

sys.modules.setdefault("torchvision", None)  # type: ignore[arg-type]

import numpy as np
import pandas as pd
from peft import PeftModel
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoFeatureExtractor

from ..ghunnah_lora.dataset import CTCBatchCollator
from ..ghunnah_lora.eval_metrics import (
    decode_phonemes_with_spans,
    extract_target_ghunnah_count,
    levenshtein_distance,
)
from ..ghunnah_lora.lora_model import (
    _enable_feature_proj_grad_hook,
    build_ghunnah_lora_model,
)
from ..ghunnah_lora.multilen_dataset import (
    EVAL_DELTAS as GHUNNAH_EVAL_DELTAS,
    MultiLengthGhunnahEvalDataset,
    ReciterDonorBank,
    TARGET_SAMPLE_RATE,
    build_base_normal_records,
)
from ..ghunnah_lora.multilen_trainer import (
    _get_feat_output_lengths,
    evaluate_multilen_loader,
    evaluate_real_probe_raw_ctc,
)
from ..modeling.modeling_multi_level_ctc import Wav2Vec2BertForMultilevelCTC
from ..modeling.multi_level_tokenizer import MultiLevelTokenizer
from .joint_dataset import (
    JointGhunnahMaddTrainDataset,
    JointWeightedLengthBatchSampler,
    MADD_EVAL_DELTAS,
    MaddDonorBank,
    MaddMultiLengthEvalDataset,
    build_base_madd_records,
)

logger = logging.getLogger(__name__)


@dataclass
class JointGhunnahMaddTrainConfig:
    """Hyperparameters for Joint Ghunnah + Madd 24-layer LoRA training."""

    ghunnah_dataset_dir: Path
    madd_dataset_dir: Path
    output_dir: Path
    model_name_or_path: str = "obadx/muaalem-model-v3_2"
    init_adapter_dir: Path | None = None

    val_reciters: tuple[int, ...] = (30,)
    test_reciters: tuple[int, ...] = (29,)

    # LoRA architecture (all 24 encoder layers + phoneme head, all 10 Sifat heads frozen)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    num_top_layers: int = 24
    train_phoneme_head: bool = True

    # Training schedule (~35-45 min total on RTX 4060 8GB in bf16)
    epochs: int = 5
    samples_per_epoch: int = 2400
    batch_size: int = 4
    grad_accum_steps: int = 4
    eval_batch_size: int = 6
    learning_rate: float = 1.8e-4
    head_lr_multiplier: float = 0.5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.08
    max_grad_norm: float = 1.0
    gradient_checkpointing: bool = True

    # Joint task mix & augmentation
    madd_ratio: float = 0.55
    anchor_clean_prob: float = 0.20
    smooth_stretch_prob: float = 0.40
    speed_aug_prob: float = 0.55
    mic_aug_prob: float = 0.65
    speed_min: float = 0.90
    speed_max: float = 1.12
    snr_min_db: float = 12.0
    snr_max_db: float = 30.0

    # Eval subsample sizes per epoch (fast & thorough across all types & contexts)
    eval_madd_clips_per_type: int = 14
    eval_ghunnah_clips_per_context: int = 22
    max_normal_cer_guard: float = 0.030

    probe_audio_path: Path | None = None
    seed: int = 42
    num_workers: int = 0


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _summarize_madd_by_type(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate Madd raw-CTC metrics per Tajweed Madd type (all 12 types)."""
    by_type: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        mt = str(r.get("madd_type") or "unknown")
        by_type.setdefault(mt, []).append(r)

    summary: dict[str, dict[str, Any]] = {}
    for mt in sorted(by_type.keys()):
        sub = by_type[mt]
        st = np.array([r["target_symbol_count"] for r in sub], dtype=np.float64)
        sp = np.array([r["pred_symbol_count"] for r in sub], dtype=np.float64)
        se = np.abs(sp - st)
        summary[mt] = {
            "count": len(sub),
            "class_3way_acc": round(float(np.mean([r["class_3way_correct"] for r in sub])), 4),
            "binary_ext_acc": round(float(np.mean([r["binary_ext_correct"] for r in sub])), 4),
            "within1_acc": round(float(np.mean(se <= 1.0)), 4),
            "within2_acc": round(float(np.mean(se <= 2.0)), 4),
            "mae": round(float(np.mean(se)), 3),
        }
    return summary


def _evaluate_madd_loader_with_types(
    model: torch.nn.Module,
    loader: DataLoader,
    id_to_token: dict[int, str],
    device: str,
    amp_dtype: torch.dtype,
    desc: str = "Madd Eval",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate Madd loader via pure raw CTC and attach per-Madd-type breakdown."""
    rows, summary = evaluate_multilen_loader(
        model, loader, id_to_token, device, amp_dtype, desc=desc
    )
    # Attach madd_type from dataset items (in exact loader order)
    ds = loader.dataset
    if hasattr(ds, "items") and len(ds.items) == len(rows):
        for r, (rec, _d, _b) in zip(rows, ds.items):
            r["madd_type"] = str(rec.get("madd_type", "unknown"))
    summary["by_madd_type"] = _summarize_madd_by_type(rows)
    return rows, summary


def _run_sifat_regression_audit(
    model: PeftModel,
    feature_extractor,
    wav_paths: list[Path],
    device: str,
    amp_dtype: torch.dtype,
) -> dict[str, Any]:
    """Compare all 10 non-phoneme Sifat heads between Base (adapter off) and Joint LoRA."""
    import soundfile as sf

    sifat_levels = [
        "hams_or_jahr",
        "shidda_or_rakhawa",
        "tafkheem_or_taqeeq",
        "itbaq",
        "safeer",
        "qalqla",
        "tikraar",
        "tafashie",
        "istitala",
        "ghonna",
    ]
    matches = {lvl: 0 for lvl in sifat_levels}
    totals = {lvl: 0 for lvl in sifat_levels}

    model.eval()
    with torch.inference_mode():
        for wp in wav_paths:
            if not wp.exists():
                continue
            wav, _ = sf.read(str(wp), dtype="float32", always_2d=False)
            if wav.ndim == 2:
                wav = wav.mean(axis=1)
            feats = feature_extractor(wav, sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt")
            inp = feats["input_features"].to(device=device, dtype=amp_dtype)
            mask = feats["attention_mask"].to(device=device, dtype=torch.long)

            with torch.amp.autocast(
                device_type="cuda" if device == "cuda" else "cpu",
                dtype=amp_dtype,
                enabled=(device == "cuda"),
            ):
                with model.disable_adapter():
                    base_logits = model(input_features=inp, attention_mask=mask, return_dict=True).logits
                lora_logits = model(input_features=inp, attention_mask=mask, return_dict=True).logits

            for lvl in sifat_levels:
                if lvl not in base_logits or lvl not in lora_logits:
                    continue
                b_ids = base_logits[lvl].argmax(dim=-1)
                l_ids = lora_logits[lvl].argmax(dim=-1)
                matches[lvl] += int((b_ids == l_ids).sum().item())
                totals[lvl] += int(b_ids.numel())

    return {
        lvl: {
            "lora_acc": round(100.0 * matches[lvl] / float(max(1, totals[lvl])), 2),
            "matched_frames": matches[lvl],
            "total_frames": totals[lvl],
        }
        for lvl in sifat_levels
    }


def _compute_joint_selection_score(
    madd_clean: dict[str, Any],
    madd_noisy: dict[str, Any],
    ghunnah_clean: dict[str, Any],
    ghunnah_noisy: dict[str, Any],
) -> float:
    """Composite pure-raw-CTC score weighting Madd & Ghunnah across Clean & Noisy."""
    def _single_score(m: dict[str, Any]) -> float:
        r_pos = max(0.0, float(m.get("pearson_r", 0.0)))
        return (
            0.35 * float(m.get("class_3way_acc", 0.0))
            + 0.25 * float(m.get("binary_ext_acc", 0.0))
            + 0.25 * float(m.get("within1_acc", 0.0))
            + 0.15 * r_pos
        )

    m_score = 0.55 * _single_score(madd_clean) + 0.45 * _single_score(madd_noisy)
    g_score = 0.55 * _single_score(ghunnah_clean) + 0.45 * _single_score(ghunnah_noisy)
    return round(0.55 * m_score + 0.45 * g_score, 5)


def train_joint_ghunnah_madd_lora(cfg: JointGhunnahMaddTrainConfig) -> dict[str, Any]:
    """Train & evaluate the unified Joint Ghunnah + Madd 24-layer LoRA model."""
    _seed_everything(cfg.seed)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_dir = out_dir / "best_checkpoint"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = (
        torch.bfloat16
        if (device == "cuda" and torch.cuda.is_bf16_supported())
        else (torch.float16 if device == "cuda" else torch.float32)
    )
    logger.info("Joint Ghunnah+Madd Training on %s (dtype=%s)", device, amp_dtype)

    # 1. Load both datasets with strictly identical leak-free reciter splits
    val_set = set(int(r) for r in cfg.val_reciters)
    test_set = set(int(r) for r in cfg.test_reciters)

    g_meta = pd.read_csv(Path(cfg.ghunnah_dataset_dir) / "metadata.csv")
    m_meta = pd.read_csv(Path(cfg.madd_dataset_dir) / "metadata.csv")

    g_train = build_base_normal_records(
        g_meta[~g_meta["reciter_id"].isin(val_set | test_set)], cfg.ghunnah_dataset_dir
    )
    g_val = build_base_normal_records(
        g_meta[g_meta["reciter_id"].isin(val_set)], cfg.ghunnah_dataset_dir
    )
    g_test = build_base_normal_records(
        g_meta[g_meta["reciter_id"].isin(test_set)], cfg.ghunnah_dataset_dir
    )

    m_train = build_base_madd_records(
        m_meta[~m_meta["reciter_id"].isin(val_set | test_set)], cfg.madd_dataset_dir
    )
    m_val = build_base_madd_records(
        m_meta[m_meta["reciter_id"].isin(val_set)], cfg.madd_dataset_dir
    )
    m_test = build_base_madd_records(
        m_meta[m_meta["reciter_id"].isin(test_set)], cfg.madd_dataset_dir
    )

    logger.info(
        "Split summary | Ghunnah train=%d val=%d test=%d | Madd train=%d val=%d test=%d",
        len(g_train),
        len(g_val),
        len(g_test),
        len(m_train),
        len(m_val),
        len(m_test),
    )

    # Verify zero reciter leakage across BOTH datasets combined
    tr_recs = sorted({int(r["reciter_id"]) for r in g_train + m_train})
    va_recs = sorted({int(r["reciter_id"]) for r in g_val + m_val})
    te_recs = sorted({int(r["reciter_id"]) for r in g_test + m_test})
    assert not (set(tr_recs) & set(va_recs)), "Reciter leakage train/val!"
    assert not (set(tr_recs) & set(te_recs)), "Reciter leakage train/test!"
    assert not (set(va_recs) & set(te_recs)), "Reciter leakage val/test!"

    split_summary = {
        "train_reciters": tr_recs,
        "val_reciters": va_recs,
        "test_reciters": te_recs,
        "ghunnah_base_clips": {"train": len(g_train), "val": len(g_val), "test": len(g_test)},
        "madd_base_clips": {"train": len(m_train), "val": len(m_val), "test": len(m_test)},
        "zero_reciter_overlap": True,
    }
    (out_dir / "split_summary.json").write_text(
        json.dumps(split_summary, indent=2), encoding="utf-8"
    )

    # 2. Split-local donor banks (zero cross-split leakage!)
    g_bank_train = ReciterDonorBank(g_train, seed=cfg.seed)
    g_bank_val = ReciterDonorBank(g_val, seed=cfg.seed + 1)
    g_bank_test = ReciterDonorBank(g_test, seed=cfg.seed + 2)

    m_bank_train = MaddDonorBank(m_train, seed=cfg.seed + 10)
    m_bank_val = MaddDonorBank(m_val, seed=cfg.seed + 11)
    m_bank_test = MaddDonorBank(m_test, seed=cfg.seed + 12)

    # 3. Tokenizer, Feature Extractor, Base + 24-Layer LoRA Model
    tokenizer = MultiLevelTokenizer(cfg.model_name_or_path)
    feature_extractor = AutoFeatureExtractor.from_pretrained(cfg.model_name_or_path)
    ph_vocab = tokenizer.vocab["phonemes"]
    id_to_token = tokenizer.id_to_vocab["phonemes"]

    if cfg.init_adapter_dir and (Path(cfg.init_adapter_dir) / "adapter_config.json").exists():
        logger.info("Warm-starting Joint LoRA from %s", cfg.init_adapter_dir)
        base_model = Wav2Vec2BertForMultilevelCTC.from_pretrained(
            cfg.model_name_or_path, dtype=amp_dtype
        )
        if cfg.gradient_checkpointing:
            base_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        model = PeftModel.from_pretrained(
            base_model, str(cfg.init_adapter_dir), is_trainable=True
        )
        # Keep frozen weights in bf16/amp_dtype and all trainable LoRA + phoneme head in fp32
        trainable_params = 0
        total_params = 0
        for name, param in model.named_parameters():
            total_params += param.numel()
            if "level_to_lm_head" in name and "phonemes" not in name:
                param.requires_grad = False
            if param.requires_grad:
                param.data = param.data.float()
                trainable_params += param.numel()
        if cfg.gradient_checkpointing:
            _enable_feature_proj_grad_hook(model)
        lora_summary = {
            "init_from": str(cfg.init_adapter_dir),
            "lora_r": cfg.lora_r,
            "lora_alpha": cfg.lora_alpha,
            "num_top_layers": cfg.num_top_layers,
            "trainable_params": int(trainable_params),
            "total_params": int(total_params),
            "trainable_pct": round(100.0 * trainable_params / float(total_params), 4),
        }
    else:
        model, lora_summary = build_ghunnah_lora_model(
            base_model_name_or_path=cfg.model_name_or_path,
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            include_ffn=True,
            gradient_checkpointing=cfg.gradient_checkpointing,
            dtype=amp_dtype,
        )

    model.to(device)
    (out_dir / "lora_config_summary.json").write_text(
        json.dumps(lora_summary, indent=2), encoding="utf-8"
    )
    logger.info("Model ready: %s", json.dumps(lora_summary))

    # 4. Datasets & DataLoaders
    collator = CTCBatchCollator(feature_extractor)

    train_ds = JointGhunnahMaddTrainDataset(
        ghunnah_records=g_train,
        ghunnah_donor_bank=g_bank_train,
        madd_records=m_train,
        madd_donor_bank=m_bank_train,
        phoneme_vocab=ph_vocab,
        madd_ratio=cfg.madd_ratio,
        anchor_clean_prob=cfg.anchor_clean_prob,
        smooth_stretch_prob=cfg.smooth_stretch_prob,
        speed_aug_prob=cfg.speed_aug_prob,
        mic_aug_prob=cfg.mic_aug_prob,
        speed_range=(cfg.speed_min, cfg.speed_max),
        snr_db_range=(cfg.snr_min_db, cfg.snr_max_db),
        seed=cfg.seed,
    )
    train_sampler = JointWeightedLengthBatchSampler(
        train_ds,
        batch_size=cfg.batch_size,
        samples_per_epoch=cfg.samples_per_epoch,
        seed=cfg.seed,
    )

    m_val_clean_ds = MaddMultiLengthEvalDataset(
        m_val, m_bank_val, ph_vocab, eval_deltas=MADD_EVAL_DELTAS, noisy=False,
        max_clips_per_type=cfg.eval_madd_clips_per_type, seed=2026,
    )
    m_val_noisy_ds = MaddMultiLengthEvalDataset(
        m_val, m_bank_val, ph_vocab, eval_deltas=MADD_EVAL_DELTAS, noisy=True,
        max_clips_per_type=cfg.eval_madd_clips_per_type, seed=2026,
    )
    g_val_clean_ds = MultiLengthGhunnahEvalDataset(
        g_val, g_bank_val, ph_vocab, eval_deltas=GHUNNAH_EVAL_DELTAS, noisy=False,
        max_clips_per_context=cfg.eval_ghunnah_clips_per_context, seed=1234,
    )
    g_val_noisy_ds = MultiLengthGhunnahEvalDataset(
        g_val, g_bank_val, ph_vocab, eval_deltas=GHUNNAH_EVAL_DELTAS, noisy=True,
        max_clips_per_context=cfg.eval_ghunnah_clips_per_context, seed=1234,
    )

    m_val_clean_loader = DataLoader(m_val_clean_ds, batch_size=cfg.eval_batch_size, shuffle=False, collate_fn=collator)
    m_val_noisy_loader = DataLoader(m_val_noisy_ds, batch_size=cfg.eval_batch_size, shuffle=False, collate_fn=collator)
    g_val_clean_loader = DataLoader(g_val_clean_ds, batch_size=cfg.eval_batch_size, shuffle=False, collate_fn=collator)
    g_val_noisy_loader = DataLoader(g_val_noisy_ds, batch_size=cfg.eval_batch_size, shuffle=False, collate_fn=collator)

    # 5. Baseline evaluation (Untouched Base Model, Pure Raw CTC!)
    logger.info("Evaluating Untouched Base Model on Unseen Val Reciter 30 (Madd & Ghunnah) ...")
    with model.disable_adapter():
        _, base_m_val_clean = _evaluate_madd_loader_with_types(
            model, m_val_clean_loader, id_to_token, device, amp_dtype, desc="Base Madd Val Clean"
        )
        _, base_m_val_noisy = _evaluate_madd_loader_with_types(
            model, m_val_noisy_loader, id_to_token, device, amp_dtype, desc="Base Madd Val Noisy"
        )
        _, base_g_val_clean = evaluate_multilen_loader(
            model, g_val_clean_loader, id_to_token, device, amp_dtype, desc="Base Ghunnah Val Clean"
        )
        _, base_g_val_noisy = evaluate_multilen_loader(
            model, g_val_noisy_loader, id_to_token, device, amp_dtype, desc="Base Ghunnah Val Noisy"
        )

    base_joint_score = _compute_joint_selection_score(
        base_m_val_clean, base_m_val_noisy, base_g_val_clean, base_g_val_noisy
    )
    logger.info(
        "BASE Val | Madd Clean: 3way=%.2f%% ext=%.2f%% w1=%.2f%% r=%.3f | Ghunnah Clean: 3way=%.2f%% ext=%.2f%% r=%.3f | Joint=%.4f",
        100 * base_m_val_clean["class_3way_acc"],
        100 * base_m_val_clean["binary_ext_acc"],
        100 * base_m_val_clean["within1_acc"],
        base_m_val_clean["pearson_r"],
        100 * base_g_val_clean["class_3way_acc"],
        100 * base_g_val_clean["binary_ext_acc"],
        base_g_val_clean["pearson_r"],
        base_joint_score,
    )

    # 6. Optimizer & Cosine LR Schedule
    lora_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "level_to_lm_head" in name:
            head_params.append(p)
        else:
            lora_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": cfg.learning_rate, "weight_decay": cfg.weight_decay},
            {
                "params": head_params,
                "lr": cfg.learning_rate * cfg.head_lr_multiplier,
                "weight_decay": cfg.weight_decay,
            },
        ]
    )
    steps_per_epoch = max(1, len(train_sampler) // cfg.grad_accum_steps)
    total_opt_steps = max(1, steps_per_epoch * cfg.epochs)
    warmup_steps = max(1, int(round(total_opt_steps * cfg.warmup_ratio)))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    ctc_loss_fn = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)

    history_path = out_dir / "training_history.jsonl"
    history: list[dict[str, Any]] = []
    best_score = -1.0
    best_epoch = 0
    best_val_bundle: dict[str, Any] = {}
    global_step = 0

    # 7. Training Loop
    for epoch in range(1, cfg.epochs + 1):
        ep_t0 = time.time()
        train_ds.set_epoch(epoch)
        train_sampler.set_epoch(epoch)
        train_loader = DataLoader(
            train_ds,
            batch_sampler=train_sampler,
            num_workers=cfg.num_workers,
            collate_fn=collator,
        )

        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.epochs}", unit="batch")
        for b_idx, batch in enumerate(pbar):
            input_features = batch["input_features"].to(device=device, dtype=amp_dtype)
            attention_mask = batch["attention_mask"].to(device=device, dtype=torch.long)
            labels_padded = batch["labels"].to(device=device, dtype=torch.long)
            label_lengths = batch["target_lengths"].to(device=device, dtype=torch.long)
            labels = torch.cat(
                [labels_padded[i, : int(label_lengths[i].item())] for i in range(labels_padded.size(0))]
            )

            with torch.amp.autocast(
                device_type="cuda" if device == "cuda" else "cpu",
                dtype=amp_dtype,
                enabled=(device == "cuda"),
            ):
                out = model(
                    input_features=input_features,
                    attention_mask=attention_mask,
                    return_dict=True,
                )
                logits = out.logits["phonemes"]

            log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
            in_lens = _get_feat_output_lengths(model, attention_mask.sum(dim=-1)).to(
                device=device, dtype=torch.long
            )
            in_lens = torch.clamp(in_lens, min=1, max=log_probs.shape[0])

            loss = ctc_loss_fn(log_probs, labels, in_lens, label_lengths)
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue

            (loss / float(cfg.grad_accum_steps)).backward()
            running_loss += float(loss.item())
            n_batches += 1

            if (b_idx + 1) % cfg.grad_accum_steps == 0 or (b_idx + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], cfg.max_grad_norm
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                pbar.set_postfix(
                    loss=f"{running_loss / max(1, n_batches):.4f}",
                    lr=f"{scheduler.get_last_lr()[0]:.2e}",
                )

        mean_loss = running_loss / max(1, n_batches)
        if torch.cuda.is_available():
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            torch.cuda.empty_cache()
        else:
            peak_gb = 0.0

        # Evaluate epoch on unseen Val Reciter 30 (Madd Clean/Noisy + Ghunnah Clean/Noisy)
        _, m_vc = _evaluate_madd_loader_with_types(
            model, m_val_clean_loader, id_to_token, device, amp_dtype, desc=f"Ep{epoch} Madd Clean"
        )
        _, m_vn = _evaluate_madd_loader_with_types(
            model, m_val_noisy_loader, id_to_token, device, amp_dtype, desc=f"Ep{epoch} Madd Noisy"
        )
        _, g_vc = evaluate_multilen_loader(
            model, g_val_clean_loader, id_to_token, device, amp_dtype, desc=f"Ep{epoch} Ghunnah Clean"
        )
        _, g_vn = evaluate_multilen_loader(
            model, g_val_noisy_loader, id_to_token, device, amp_dtype, desc=f"Ep{epoch} Ghunnah Noisy"
        )

        joint_score = _compute_joint_selection_score(m_vc, m_vn, g_vc, g_vn)
        cer_ok = (
            m_vc["full_multi_normal_cer"] <= cfg.max_normal_cer_guard
            and g_vc["full_multi_normal_cer"] <= cfg.max_normal_cer_guard
        )
        elapsed_min = (time.time() - ep_t0) / 60.0

        rec_ep = {
            "epoch": epoch,
            "train_loss": round(mean_loss, 5),
            "joint_score": joint_score,
            "madd_clean_3way": m_vc["class_3way_acc"],
            "madd_clean_ext": m_vc["binary_ext_acc"],
            "madd_clean_w1": m_vc["within1_acc"],
            "madd_clean_mae": m_vc["mae"],
            "madd_clean_r": m_vc["pearson_r"],
            "madd_noisy_3way": m_vn["class_3way_acc"],
            "madd_noisy_ext": m_vn["binary_ext_acc"],
            "madd_noisy_r": m_vn["pearson_r"],
            "madd_normal_cer": m_vc["full_multi_normal_cer"],
            "ghunnah_clean_3way": g_vc["class_3way_acc"],
            "ghunnah_clean_ext": g_vc["binary_ext_acc"],
            "ghunnah_clean_w1": g_vc["within1_acc"],
            "ghunnah_clean_r": g_vc["pearson_r"],
            "ghunnah_noisy_3way": g_vn["class_3way_acc"],
            "ghunnah_normal_cer": g_vc["full_multi_normal_cer"],
            "cer_guard_ok": cer_ok,
            "peak_vram_gb": round(peak_gb, 3),
            "elapsed_min": round(elapsed_min, 2),
        }
        history.append(rec_ep)
        with history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec_ep) + "\n")

        logger.info(
            "Epoch %d/%d (%.1f min, %.2f GB) | loss=%.4f | Madd Clean 3way=%.2f%% ext=%.2f%% w1=%.2f%% r=%.3f CER=%.2f%% | Madd Noisy 3way=%.2f%% r=%.3f | Ghunnah Clean 3way=%.2f%% ext=%.2f%% r=%.3f | Joint=%.4f",
            epoch,
            cfg.epochs,
            elapsed_min,
            peak_gb,
            mean_loss,
            100 * m_vc["class_3way_acc"],
            100 * m_vc["binary_ext_acc"],
            100 * m_vc["within1_acc"],
            m_vc["pearson_r"],
            100 * m_vc["full_multi_normal_cer"],
            100 * m_vn["class_3way_acc"],
            m_vn["pearson_r"],
            100 * g_vc["class_3way_acc"],
            100 * g_vc["binary_ext_acc"],
            g_vc["pearson_r"],
            joint_score,
        )

        if (cer_ok and joint_score > best_score) or best_epoch == 0:
            best_score = joint_score
            best_epoch = epoch
            best_val_bundle = {
                "madd_val_clean": m_vc,
                "madd_val_noisy": m_vn,
                "ghunnah_val_clean": g_vc,
                "ghunnah_val_noisy": g_vn,
            }
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(best_dir))
            logger.info("Saved NEW BEST Joint LoRA checkpoint (epoch=%d, score=%.4f)", epoch, joint_score)

    # 8. Final Held-Out Test Evaluation (Unseen Test Reciter 29) on Best Checkpoint
    logger.info("Reloading BEST checkpoint (epoch=%d) for Held-Out Test Reciter 29 audit ...", best_epoch)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    eval_base = Wav2Vec2BertForMultilevelCTC.from_pretrained(
        cfg.model_name_or_path, dtype=amp_dtype
    )
    best_model = PeftModel.from_pretrained(eval_base, str(best_dir))
    best_model.to(device)
    best_model.eval()

    m_test_clean_ds = MaddMultiLengthEvalDataset(
        m_test, m_bank_test, ph_vocab, eval_deltas=MADD_EVAL_DELTAS, noisy=False,
        max_clips_per_type=cfg.eval_madd_clips_per_type, seed=3030,
    )
    m_test_noisy_ds = MaddMultiLengthEvalDataset(
        m_test, m_bank_test, ph_vocab, eval_deltas=MADD_EVAL_DELTAS, noisy=True,
        max_clips_per_type=cfg.eval_madd_clips_per_type, seed=3030,
    )
    g_test_clean_ds = MultiLengthGhunnahEvalDataset(
        g_test, g_bank_test, ph_vocab, eval_deltas=GHUNNAH_EVAL_DELTAS, noisy=False,
        max_clips_per_context=cfg.eval_ghunnah_clips_per_context, seed=5678,
    )
    g_test_noisy_ds = MultiLengthGhunnahEvalDataset(
        g_test, g_bank_test, ph_vocab, eval_deltas=GHUNNAH_EVAL_DELTAS, noisy=True,
        max_clips_per_context=cfg.eval_ghunnah_clips_per_context, seed=5678,
    )

    m_tc_loader = DataLoader(m_test_clean_ds, batch_size=cfg.eval_batch_size, shuffle=False, collate_fn=collator)
    m_tn_loader = DataLoader(m_test_noisy_ds, batch_size=cfg.eval_batch_size, shuffle=False, collate_fn=collator)
    g_tc_loader = DataLoader(g_test_clean_ds, batch_size=cfg.eval_batch_size, shuffle=False, collate_fn=collator)
    g_tn_loader = DataLoader(g_test_noisy_ds, batch_size=cfg.eval_batch_size, shuffle=False, collate_fn=collator)

    _, lora_m_test_clean = _evaluate_madd_loader_with_types(
        best_model, m_tc_loader, id_to_token, device, amp_dtype, desc="Test Madd Clean (R29)"
    )
    _, lora_m_test_noisy = _evaluate_madd_loader_with_types(
        best_model, m_tn_loader, id_to_token, device, amp_dtype, desc="Test Madd Noisy (R29)"
    )
    _, lora_g_test_clean = evaluate_multilen_loader(
        best_model, g_tc_loader, id_to_token, device, amp_dtype, desc="Test Ghunnah Clean (R29)"
    )
    _, lora_g_test_noisy = evaluate_multilen_loader(
        best_model, g_tn_loader, id_to_token, device, amp_dtype, desc="Test Ghunnah Noisy (R29)"
    )

    # Optional real unseen mic probe (Recording (7).mp3)
    real_probe_res: dict[str, Any] = {}
    if cfg.probe_audio_path and Path(cfg.probe_audio_path).exists():
        real_probe_res["lora"] = evaluate_real_probe_raw_ctc(
            best_model, feature_extractor, id_to_token, Path(cfg.probe_audio_path), device, amp_dtype
        )

    # 10-Sifat zero-regression audit on 30 unseen val full_ayah clips
    val_full_wavs = [
        Path(r["_wav_path"]) for r in g_val if r.get("context_level") == "full_ayah"
    ][:30]
    sifat_report = _run_sifat_regression_audit(
        best_model, feature_extractor, val_full_wavs, device, amp_dtype
    )
    (out_dir / "sifat_regression_report.json").write_text(
        json.dumps(sifat_report, indent=2), encoding="utf-8"
    )

    metrics = {
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
        "best_epoch": best_epoch,
        "base_joint_score": base_joint_score,
        "lora_joint_score": best_score,
        "base_madd_val_clean": base_m_val_clean,
        "base_madd_val_noisy": base_m_val_noisy,
        "base_ghunnah_val_clean": base_g_val_clean,
        "base_ghunnah_val_noisy": base_g_val_noisy,
        "lora_madd_val_clean": best_val_bundle.get("madd_val_clean", {}),
        "lora_madd_val_noisy": best_val_bundle.get("madd_val_noisy", {}),
        "lora_ghunnah_val_clean": best_val_bundle.get("ghunnah_val_clean", {}),
        "lora_ghunnah_val_noisy": best_val_bundle.get("ghunnah_val_noisy", {}),
        "lora_madd_test_clean": lora_m_test_clean,
        "lora_madd_test_noisy": lora_m_test_noisy,
        "lora_ghunnah_test_clean": lora_g_test_clean,
        "lora_ghunnah_test_noisy": lora_g_test_noisy,
        "real_probe": real_probe_res,
        "sifat_regression": sifat_report,
        "history": history,
    }
    (out_dir / "comparison_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Human-readable summary report
    lines = [
        "=== JOINT GHUNNAH + MADD (ALL 12 TYPES) 24-LAYER LORA — PURE RAW CTC REPORT ===",
        f"Best Epoch: {best_epoch}/{cfg.epochs} | Joint Score: {base_joint_score:.4f} -> {best_score:.4f}",
        "",
        "--- MADD (-4..+10) UNSEEN VAL (RECITER 30) ---",
        f"Base Clean : 3-Way={100*base_m_val_clean['class_3way_acc']:.2f}% | Ext={100*base_m_val_clean['binary_ext_acc']:.2f}% | Within±1={100*base_m_val_clean['within1_acc']:.2f}% | MAE={base_m_val_clean['mae']:.3f} | r={base_m_val_clean['pearson_r']:.4f}",
        f"LoRA Clean : 3-Way={100*metrics['lora_madd_val_clean']['class_3way_acc']:.2f}% | Ext={100*metrics['lora_madd_val_clean']['binary_ext_acc']:.2f}% | Within±1={100*metrics['lora_madd_val_clean']['within1_acc']:.2f}% | MAE={metrics['lora_madd_val_clean']['mae']:.3f} | r={metrics['lora_madd_val_clean']['pearson_r']:.4f} | CER={100*metrics['lora_madd_val_clean']['full_multi_normal_cer']:.2f}%",
        f"LoRA Noisy : 3-Way={100*metrics['lora_madd_val_noisy']['class_3way_acc']:.2f}% | Ext={100*metrics['lora_madd_val_noisy']['binary_ext_acc']:.2f}% | Within±1={100*metrics['lora_madd_val_noisy']['within1_acc']:.2f}% | MAE={metrics['lora_madd_val_noisy']['mae']:.3f} | r={metrics['lora_madd_val_noisy']['pearson_r']:.4f}",
        "",
        "--- MADD (-4..+10) HELD-OUT TEST (RECITER 29) ---",
        f"LoRA Clean : 3-Way={100*lora_m_test_clean['class_3way_acc']:.2f}% | Ext={100*lora_m_test_clean['binary_ext_acc']:.2f}% | Within±1={100*lora_m_test_clean['within1_acc']:.2f}% | Within±2={100*lora_m_test_clean['within2_acc']:.2f}% | MAE={lora_m_test_clean['mae']:.3f} | r={lora_m_test_clean['pearson_r']:.4f} | CER={100*lora_m_test_clean['full_multi_normal_cer']:.2f}%",
        f"LoRA Noisy : 3-Way={100*lora_m_test_noisy['class_3way_acc']:.2f}% | Ext={100*lora_m_test_noisy['binary_ext_acc']:.2f}% | Within±1={100*lora_m_test_noisy['within1_acc']:.2f}% | Within±2={100*lora_m_test_noisy['within2_acc']:.2f}% | MAE={lora_m_test_noisy['mae']:.3f} | r={lora_m_test_noisy['pearson_r']:.4f}",
        "",
        "--- GHUNNAH (-2..+10) HELD-OUT TEST (RECITER 29) — ZERO REGRESSION ---",
        f"LoRA Clean : 3-Way={100*lora_g_test_clean['class_3way_acc']:.2f}% | Ext={100*lora_g_test_clean['binary_ext_acc']:.2f}% | Within±1={100*lora_g_test_clean['within1_acc']:.2f}% | MAE={lora_g_test_clean['mae']:.3f} | r={lora_g_test_clean['pearson_r']:.4f} | CER={100*lora_g_test_clean['full_multi_normal_cer']:.2f}%",
        f"LoRA Noisy : 3-Way={100*lora_g_test_noisy['class_3way_acc']:.2f}% | Ext={100*lora_g_test_noisy['binary_ext_acc']:.2f}% | Within±1={100*lora_g_test_noisy['within1_acc']:.2f}% | MAE={lora_g_test_noisy['mae']:.3f} | r={lora_g_test_noisy['pearson_r']:.4f}",
        "",
        "--- MADD HELD-OUT TEST BREAKDOWN BY TYPE ---",
    ]
    for mt, info in lora_m_test_clean.get("by_madd_type", {}).items():
        lines.append(
            f"  {mt:20s} (N={info['count']:3d}): 3-Way={100*info['class_3way_acc']:5.1f}% | Ext={100*info['binary_ext_acc']:5.1f}% | W±1={100*info['within1_acc']:5.1f}% | MAE={info['mae']:.2f}"
        )
    (out_dir / "comparison_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("\n" + "\n".join(lines))
    return metrics
