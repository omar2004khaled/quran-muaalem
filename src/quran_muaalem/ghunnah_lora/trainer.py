"""6 GB-GPU-safe trainer, checkpoint selector, and Base-vs-LoRA evaluator."""

from __future__ import annotations

from dataclasses import dataclass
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
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoFeatureExtractor

from ..modeling.modeling_multi_level_ctc import Wav2Vec2BertForMultilevelCTC
from ..modeling.multi_level_tokenizer import MultiLevelTokenizer
from .dataset import (
    CTCBatchCollator,
    GhunnahCTCDataset,
    LengthBucketedBalancedBatchSampler,
    TARGET_SAMPLE_RATE,
    build_clean_splits,
)
from .eval_metrics import (
    compute_cer,
    decode_phonemes_with_spans,
    evaluate_predictions,
    extract_target_ghunnah_count,
    format_comparison_report,
    levenshtein_distance,
)
from .lora_model import build_ghunnah_lora_model, load_ghunnah_lora_model

logger = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    """Configuration for 24-layer LoRA CTC fine-tuning on the ghunnah dataset."""

    dataset_dir: Path
    output_dir: Path
    base_model: str = "obadx/muaalem-model-v3_2"
    seed: int = 42

    # LoRA settings (strictly all 24 encoder layers + existing CTC phoneme head)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    include_ffn: bool = True

    # 6 GB GPU-safe optimization hyperparameters
    epochs: int = 5
    samples_per_epoch: int = 2400
    batch_size: int = 1
    eval_batch_size: int = 4
    grad_accum_steps: int = 16
    lr: float = 2e-4
    head_lr: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.10
    max_grad_norm: float = 1.0
    gradient_checkpointing: bool = True
    max_duration_sec: float = 28.0

    # Split overrides (default: clean reciter-grouped split with rich multi_ayah in val)
    val_reciters: list[int] | None = None
    test_reciters: list[int] | None = None

    # Checkpoint selection guard (prevent catastrophic forgetting on full/multi-ayah CER)
    max_cer_degradation: float = 0.025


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


@torch.inference_mode()
def run_validation(
    model: torch.nn.Module,
    val_loader: DataLoader,
    id_to_token: dict[int, str],
    device: str,
    amp_dtype: torch.dtype,
    desc: str = "Evaluating",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run greedy CTC decoding over validation set and extract targeted ghunnah counts + CER."""
    was_training = model.training
    model.eval()
    rows: list[dict[str, Any]] = []

    for batch in tqdm(val_loader, desc=desc, unit="batch"):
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

            true_is_ext = meta["duration_class"] == "extended_plus2"
            # Natural midpoint between N (normal) and N+2 (extended) is N+1
            pred_is_ext = pred_count >= (orig_n + 1)
            bin_correct = int(pred_is_ext == true_is_ext)
            exact_correct = int(pred_count == target_n)

            edit_dist = levenshtein_distance(target_ph, pred_text)
            cer = edit_dist / float(max(1, len(target_ph)))

            rows.append(
                {
                    "clip_id": meta["clip_id"],
                    "pair_id": meta["pair_id"],
                    "source_id": meta["source_id"],
                    "reciter_id": int(meta["reciter_id"]),
                    "moshaf_id": str(meta["moshaf_id"]),
                    "context_level": ctx_level,
                    "ghunnah_consonant": str(meta["ghunnah_consonant"]),
                    "ghunnah_type": str(meta["ghunnah_type"]),
                    "ghunnah_symbol": g_sym,
                    "duration_class": str(meta["duration_class"]),
                    "original_symbol_count": orig_n,
                    "target_symbol_count": target_n,
                    "pred_symbol_count": int(pred_count),
                    "pred_is_extended": bool(pred_is_ext),
                    "true_is_extended": bool(true_is_ext),
                    "binary_correct": bin_correct,
                    "exact_count_correct": exact_correct,
                    "edit_distance": int(edit_dist),
                    "ref_char_len": int(len(target_ph)),
                    "cer": round(cer, 5),
                    "target_phonemes": target_ph,
                    "pred_phonemes": pred_text,
                }
            )

    if was_training:
        model.train()

    metrics = evaluate_predictions(rows)
    return rows, metrics


def _build_cosine_lr_lambda(warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.05):
    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return _lr_lambda


def train_and_evaluate(cfg: TrainConfig) -> dict[str, Any]:
    """Run baseline eval, 24-layer LoRA CTC training, checkpoint selection, and final comparison."""
    _seed_everything(cfg.seed)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_dir = out_dir / "best_checkpoint"
    latest_ckpt_dir = out_dir / "latest_checkpoint"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = _get_amp_dtype(device)
    use_scaler = device.startswith("cuda") and amp_dtype == torch.float16
    logger.info("Training device=%s, amp_dtype=%s", device, amp_dtype)

    # 1. Load dataset & build strictly leak-free reciter-grouped splits
    manifest_csv = Path(cfg.dataset_dir) / "metadata.csv"
    df = pd.read_csv(manifest_csv)
    train_df, val_df, test_df, split_summary = build_clean_splits(
        df,
        val_reciters=cfg.val_reciters,
        test_reciters=cfg.test_reciters,
    )
    logger.info("Split summary: %s", json.dumps(split_summary, ensure_ascii=False))
    (out_dir / "split_summary.json").write_text(
        json.dumps(split_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 2. Load tokenizer & feature extractor
    tokenizer = MultiLevelTokenizer(cfg.base_model)
    phoneme_vocab: dict[str, int] = dict(tokenizer.level_to_tokenizer["phonemes"].vocab["phonemes"])
    id_to_token: dict[int, str] = {v: k for k, v in phoneme_vocab.items()}
    feature_extractor = AutoFeatureExtractor.from_pretrained(cfg.base_model)
    collator = CTCBatchCollator(feature_extractor=feature_extractor)

    train_ds = GhunnahCTCDataset(
        train_df, cfg.dataset_dir, phoneme_vocab, max_duration_sec=cfg.max_duration_sec
    )
    val_ds = GhunnahCTCDataset(
        val_df, cfg.dataset_dir, phoneme_vocab, max_duration_sec=cfg.max_duration_sec
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collator,
    )

    # 3. Evaluate untouched BASE model on validation set first
    logger.info("Evaluating untouched BASE model (%s) on validation set (%d clips)...", cfg.base_model, len(val_ds))
    base_model = Wav2Vec2BertForMultilevelCTC.from_pretrained(cfg.base_model, dtype=amp_dtype)
    base_model.to(device)
    base_val_rows, base_metrics = run_validation(
        base_model, val_loader, id_to_token, device=device, amp_dtype=amp_dtype, desc="Eval Base Model"
    )
    pd.DataFrame(base_val_rows).to_csv(
        out_dir / "val_predictions_base.csv", index=False, encoding="utf-8-sig"
    )
    (out_dir / "base_val_metrics.json").write_text(
        json.dumps(base_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    base_fm_cer = float(base_metrics["full_and_multi_ayah"]["cer"])
    logger.info(
        "BASE VAL | sel_score=%.2f%% | bin_acc=%.2f%% | exact_acc=%.2f%% | pred_gap=%+.3f | full+multi CER=%.2f%%",
        100 * base_metrics["selection_score"],
        100 * base_metrics["overall"]["binary_acc"],
        100 * base_metrics["overall"]["exact_count_acc"],
        base_metrics["overall"]["mean_pred_gap"],
        100 * base_fm_cer,
    )

    # Free base model before constructing PEFT model to minimize VRAM footprint
    del base_model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    # 4. Build 24-layer LoRA model + trainable existing CTC phoneme head
    peft_model, lora_info = build_ghunnah_lora_model(
        base_model_name_or_path=cfg.base_model,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        include_ffn=cfg.include_ffn,
        gradient_checkpointing=cfg.gradient_checkpointing,
        base_dtype=amp_dtype,
    )
    peft_model.to(device)
    (out_dir / "lora_config_summary.json").write_text(
        json.dumps(lora_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Separate parameter groups for 24-layer LoRA adapters vs existing CTC phoneme head
    lora_params = []
    head_params = []
    for name, param in peft_model.named_parameters():
        if not param.requires_grad:
            continue
        if "level_to_lm_head.phonemes" in name:
            head_params.append(param)
        else:
            lora_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay},
            {"params": head_params, "lr": cfg.head_lr, "weight_decay": 0.0},
        ]
    )

    micro_batches_per_epoch = math.ceil(cfg.samples_per_epoch / float(cfg.batch_size))
    opt_steps_per_epoch = math.ceil(micro_batches_per_epoch / float(cfg.grad_accum_steps))
    total_opt_steps = opt_steps_per_epoch * cfg.epochs
    warmup_steps = max(1, int(round(total_opt_steps * cfg.warmup_ratio)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _build_cosine_lr_lambda(warmup_steps, total_opt_steps)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    # 5. Training loop with balanced context+class sampling & targeted checkpoint selection
    history_path = out_dir / "training_history.jsonl"
    if history_path.exists():
        history_path.unlink()
    history: list[dict[str, Any]] = []
    best_score = -1.0
    best_epoch = -1
    peak_vram_gb = 0.0
    global_step = 0

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        batch_sampler = LengthBucketedBalancedBatchSampler(
            train_ds,
            batch_size=cfg.batch_size,
            samples_per_epoch=cfg.samples_per_epoch,
            seed=cfg.seed + epoch,
        )
        train_loader = DataLoader(
            train_ds,
            batch_sampler=batch_sampler,
            num_workers=0,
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
                out = peft_model(
                    input_features=input_features,
                    attention_mask=attention_mask,
                    return_dict=True,
                )
                logits = out.logits["phonemes"]

            # Compute CTC loss in float32 for numerical stability
            log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
            in_lens = _get_feat_output_lengths(peft_model, attention_mask.sum(dim=-1))
            in_lens = torch.clamp(in_lens, max=logits.shape[1])

            labels_mask = labels >= 0
            flat_targets = labels.masked_select(labels_mask)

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
                logger.warning("Non-finite CTC loss at epoch %d step %d; skipping.", epoch, step_idx)
                continue

            scaled_loss = loss / float(cfg.grad_accum_steps)
            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            running_loss += float(loss.item())
            valid_micro += 1

            is_update_step = (step_idx % cfg.grad_accum_steps == 0) or (
                step_idx == len(train_loader)
            )
            if is_update_step:
                if use_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    lora_params + head_params, cfg.max_grad_norm
                )
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

                if global_step % 20 == 0:
                    pbar.set_postfix(
                        loss=f"{running_loss / max(1, valid_micro):.4f}",
                        lr=f"{scheduler.get_last_lr()[0]:.2e}",
                    )

        epoch_sec = time.time() - t0
        if device.startswith("cuda"):
            ep_vram = torch.cuda.max_memory_allocated() / float(1024**3)
            peak_vram_gb = max(peak_vram_gb, ep_vram)
        else:
            ep_vram = 0.0

        # Evaluate epoch on validation set
        val_rows, val_metrics = run_validation(
            peft_model,
            val_loader,
            id_to_token,
            device=device,
            amp_dtype=amp_dtype,
            desc=f"Val Epoch {epoch}/{cfg.epochs}",
        )
        val_fm_cer = float(val_metrics["full_and_multi_ayah"]["cer"])
        cer_ok = val_fm_cer <= (base_fm_cer + cfg.max_cer_degradation)
        sel_score = float(val_metrics["selection_score"])

        # Always save latest checkpoint
        peft_model.save_pretrained(str(latest_ckpt_dir))

        is_best = False
        if cer_ok and sel_score > best_score:
            best_score = sel_score
            best_epoch = epoch
            is_best = True
            peft_model.save_pretrained(str(best_ckpt_dir))
            pd.DataFrame(val_rows).to_csv(
                out_dir / "val_predictions_lora_best.csv", index=False, encoding="utf-8-sig"
            )
            (out_dir / "best_val_metrics.json").write_text(
                json.dumps(val_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        rec = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": round(running_loss / max(1, valid_micro), 5),
            "epoch_sec": round(epoch_sec, 1),
            "peak_vram_gb": round(ep_vram, 2),
            "val_selection_score": sel_score,
            "val_macro_binary_acc": val_metrics["macro_binary_acc"],
            "val_macro_exact_acc": val_metrics["macro_exact_acc"],
            "val_overall_binary_acc": val_metrics["overall"]["binary_acc"],
            "val_overall_exact_acc": val_metrics["overall"]["exact_count_acc"],
            "val_pred_gap": val_metrics["overall"]["mean_pred_gap"],
            "val_full_multi_cer": val_fm_cer,
            "cer_guard_passed": cer_ok,
            "is_best": is_best,
        }
        history.append(rec)
        with open(out_dir / "training_history.jsonl", "a", encoding="utf-8") as hf:
            hf.write(json.dumps(rec, ensure_ascii=False) + "\n")

        logger.info(
            "EPOCH %d | loss=%.4f | sel=%.2f%% | bin=%.2f%% | exact=%.2f%% | gap=%+.3f | "
            "full+multi CER=%.2f%% (guard=%s) | VRAM=%.2fGB | %s",
            epoch,
            rec["train_loss"],
            100 * sel_score,
            100 * val_metrics["overall"]["binary_acc"],
            100 * val_metrics["overall"]["exact_count_acc"],
            val_metrics["overall"]["mean_pred_gap"],
            100 * val_fm_cer,
            cer_ok,
            ep_vram,
            "*** NEW BEST ***" if is_best else "",
        )

    # Fallback if no epoch passed strict CER guard (pick best overall score)
    if best_epoch == -1:
        logger.warning("No epoch passed strict CER guard; falling back to latest checkpoint.")
        peft_model.save_pretrained(str(best_ckpt_dir))
        best_epoch = cfg.epochs

    # 6. Clean reload of best_checkpoint for final verified Base vs. LoRA comparison
    del peft_model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    logger.info("Reloading best checkpoint (epoch %d) from %s for final verified comparison...", best_epoch, best_ckpt_dir)
    best_model = load_ghunnah_lora_model(
        best_ckpt_dir, base_model_name_or_path=cfg.base_model, dtype=amp_dtype
    )
    best_model.to(device)
    lora_val_rows, lora_metrics = run_validation(
        best_model,
        val_loader,
        id_to_token,
        device=device,
        amp_dtype=amp_dtype,
        desc="Final Eval Best LoRA",
    )

    # Save individual and side-by-side per-clip validation CSVs for manual inspection
    lora_df = pd.DataFrame(lora_val_rows)
    base_df = pd.DataFrame(base_val_rows)
    lora_df.to_csv(out_dir / "val_predictions_lora.csv", index=False, encoding="utf-8-sig")

    merged = base_df[
        [
            "clip_id",
            "pair_id",
            "source_id",
            "reciter_id",
            "context_level",
            "ghunnah_consonant",
            "ghunnah_type",
            "ghunnah_symbol",
            "duration_class",
            "original_symbol_count",
            "target_symbol_count",
            "target_phonemes",
            "pred_symbol_count",
            "pred_is_extended",
            "binary_correct",
            "exact_count_correct",
            "cer",
            "pred_phonemes",
        ]
    ].rename(
        columns={
            "pred_symbol_count": "base_pred_symbol_count",
            "pred_is_extended": "base_pred_is_extended",
            "binary_correct": "base_binary_correct",
            "exact_count_correct": "base_exact_count_correct",
            "cer": "base_cer",
            "pred_phonemes": "base_pred_phonemes",
        }
    )
    lora_cols = lora_df[
        [
            "clip_id",
            "pred_symbol_count",
            "pred_is_extended",
            "binary_correct",
            "exact_count_correct",
            "cer",
            "pred_phonemes",
        ]
    ].rename(
        columns={
            "pred_symbol_count": "lora_pred_symbol_count",
            "pred_is_extended": "lora_pred_is_extended",
            "binary_correct": "lora_binary_correct",
            "exact_count_correct": "lora_exact_count_correct",
            "cer": "lora_cer",
            "pred_phonemes": "lora_pred_phonemes",
        }
    )
    side_by_side = merged.merge(lora_cols, on="clip_id", how="inner")
    side_by_side_path = out_dir / "val_predictions_base_vs_lora.csv"
    side_by_side.to_csv(side_by_side_path, index=False, encoding="utf-8-sig")

    comparison_txt = format_comparison_report(base_metrics, lora_metrics)
    (out_dir / "comparison_report.txt").write_text(comparison_txt, encoding="utf-8")

    summary = {
        "best_epoch": best_epoch,
        "best_checkpoint_dir": str(best_ckpt_dir),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "lora_info": lora_info,
        "split_summary": split_summary,
        "base_metrics": base_metrics,
        "lora_metrics": lora_metrics,
        "history": history,
        "predictions_csv": str(side_by_side_path),
    }
    (out_dir / "comparison_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n" + comparison_txt)
    return summary
