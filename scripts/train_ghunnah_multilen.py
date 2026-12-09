"""CLI runner for continuous multi-length (-2..+10) + noise-augmented 24-layer LoRA training."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import sys

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
sys.modules.setdefault("torchvision", None)  # type: ignore[arg-type]

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quran_muaalem.ghunnah_lora.multilen_trainer import (
    MultiLenTrainConfig,
    train_and_evaluate_multilen,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train continuous multi-length (-2..+10) + noise-augmented 24-layer LoRA."
    )
    p.add_argument("--dataset-dir", type=Path, default=REPO_ROOT / "outputs" / "ghunnah_duration_dataset")
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "ghunnah_ctc_lora_24layers_multilen")
    p.add_argument("--base-model", type=str, default="obadx/muaalem-model-v3_2")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--samples-per-epoch", type=int, default=3200)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=8)
    p.add_argument("--grad-accum-steps", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--head-lr", type=float, default=1e-4)
    p.add_argument("--max-eval-clips-per-context", type=int, default=40)
    p.add_argument("--max-cer-degradation", type=float, default=0.025)
    p.add_argument("--probe-audio", type=Path, default=None)
    p.add_argument("--probe-sura", type=int, default=114)
    p.add_argument("--probe-aya", type=int, default=1)
    p.add_argument("--resume-from", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(args.output_dir / "train.log", mode="w", encoding="utf-8"),
        ],
    )
    cfg = MultiLenTrainConfig(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        base_model=args.base_model,
        seed=args.seed,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        epochs=args.epochs,
        samples_per_epoch=args.samples_per_epoch,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        num_workers=args.num_workers,
        lr=args.lr,
        head_lr=args.head_lr,
        max_eval_clips_per_context=args.max_eval_clips_per_context,
        max_cer_degradation=args.max_cer_degradation,
        probe_audio=args.probe_audio,
        probe_sura=args.probe_sura,
        probe_aya=args.probe_aya,
        resume_from=args.resume_from,
    )
    train_and_evaluate_multilen(cfg)


if __name__ == "__main__":
    main()
