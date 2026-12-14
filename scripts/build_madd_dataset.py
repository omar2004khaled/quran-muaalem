"""CLI to build the verified 12-type Madd (المد) duration base dataset on GPU."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

sys.modules.setdefault("torchvision", None)  # type: ignore[arg-type]
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from quran_muaalem.data_paths import get_default_generated_dataset_dir, get_default_model_path
from quran_muaalem.madd_dataset.pipeline import MaddPipelineConfig, run_madd_dataset_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 12-type Madd duration dataset from cached shards.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=get_default_generated_dataset_dir(
            "madd_duration_dataset", REPO_ROOT / "outputs" / "madd_duration_dataset"
        ),
    )
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--max-common", type=int, default=160)
    parser.add_argument("--max-rare", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    cfg = MaddPipelineConfig(
        output_dir=args.output_dir,
        model_name_or_path=get_default_model_path(),
        batch_size=args.batch_size,
        max_rows_per_reciter_common=args.max_common,
        max_rows_per_reciter_rare=args.max_rare,
        seed=args.seed,
    )
    report = run_madd_dataset_pipeline(cfg)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
