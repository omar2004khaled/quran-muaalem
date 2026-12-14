"""CLI to train & evaluate the Joint Ghunnah (-2..+10) + Madd (-4..+10) 24-layer LoRA."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

sys.modules.setdefault("torchvision", None)  # type: ignore[arg-type]
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from quran_muaalem.data_paths import get_default_generated_dataset_dir, get_default_model_path
from quran_muaalem.madd_lora.joint_trainer import (
    JointGhunnahMaddTrainConfig,
    train_joint_ghunnah_madd_lora,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train unified Joint Ghunnah + Madd (all 12 types) 24-layer LoRA."
    )
    parser.add_argument(
        "--ghunnah-dataset-dir",
        type=Path,
        default=get_default_generated_dataset_dir(
            "ghunnah_duration_dataset", REPO_ROOT / "outputs" / "ghunnah_duration_dataset"
        ),
    )
    parser.add_argument(
        "--madd-dataset-dir",
        type=Path,
        default=get_default_generated_dataset_dir(
            "madd_duration_dataset", REPO_ROOT / "outputs" / "madd_duration_dataset"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "joint_ghunnah_madd_lora_24layers",
    )
    parser.add_argument(
        "--init-adapter-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "ghunnah_ctc_lora_24layers_multilen" / "best_checkpoint",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--samples-per-epoch", type=int, default=2400)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.8e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--probe-audio",
        type=Path,
        default=Path(r"C:\Users\khale\Downloads\Recording (7).mp3"),
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    cfg = JointGhunnahMaddTrainConfig(
        ghunnah_dataset_dir=args.ghunnah_dataset_dir,
        madd_dataset_dir=args.madd_dataset_dir,
        output_dir=args.output_dir,
        model_name_or_path=get_default_model_path(),
        init_adapter_dir=args.init_adapter_dir if args.init_adapter_dir.exists() else None,
        epochs=args.epochs,
        samples_per_epoch=args.samples_per_epoch,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        learning_rate=args.lr,
        probe_audio_path=args.probe_audio if args.probe_audio.exists() else None,
        seed=args.seed,
    )
    train_joint_ghunnah_madd_lora(cfg)


if __name__ == "__main__":
    main()
