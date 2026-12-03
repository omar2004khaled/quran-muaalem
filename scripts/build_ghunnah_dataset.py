"""CLI runner for generating and verifying the Quranic ghunnah duration dataset.

Example usage:
    python scripts/build_ghunnah_dataset.py ^
        --output-dir outputs/ghunnah_duration_dataset ^
        --shards moshaf_25.0/train-00004-of-00005.parquet moshaf_0.0/train-00006-of-00007.parquet ^
        --max-pairs-per-context 250 ^
        --splice-mode cross_clip
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import sys

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
# Avoid loading broken torchvision wheels (unrelated to audio/Wav2Vec2-BERT)
sys.modules.setdefault("torchvision", None)  # type: ignore[arg-type]

# Ensure src/ is importable when invoked directly as a script
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quran_muaalem.ghunnah_dataset.pipeline import PipelineConfig, run_pipeline
from quran_muaalem.ghunnah_dataset.verify import format_verification_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and verify the Quranic ghunnah duration dataset (no model training)."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "ghunnah_duration_dataset",
        help="Output directory for audio WAVs, metadata.csv, metadata.jsonl, and samples.",
    )
    parser.add_argument(
        "--dataset-repo",
        type=str,
        default="obadx/muaalem-annotated-v3",
        help="Hugging Face source dataset repo ID.",
    )
    parser.add_argument(
        "--shards",
        nargs="+",
        default=[],
        help="Parquet shard paths inside the HF dataset repo (e.g. moshaf_25.0/train-00004-of-00005.parquet).",
    )
    parser.add_argument(
        "--local-parquets",
        nargs="+",
        type=Path,
        default=[],
        help="Optional local Parquet files to process directly.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="obadx/muaalem-model-v3_2",
        help="HF model ID or local path for CTC forced alignment.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device ('cuda' or 'cpu'). Defaults to CUDA if available.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-match-ratio", type=float, default=0.98)
    parser.add_argument("--min-alignment-prob", type=float, default=0.15)
    parser.add_argument("--isolated-pad-ms", type=float, default=25.0)
    parser.add_argument("--window-outer-pad-ms", type=float, default=45.0)
    parser.add_argument("--max-occurrences-per-segment", type=int, default=3)
    parser.add_argument(
        "--max-pairs-per-context",
        type=int,
        default=None,
        help="Optional global cap on pairs per context level (omit for unlimited).",
    )
    parser.add_argument(
        "--max-pairs-per-shard-context",
        type=int,
        default=None,
        help="Optional per-shard cap on non-multi-ayah contexts so all reciters contribute evenly.",
    )
    parser.add_argument(
        "--splice-mode",
        choices=["cross_clip", "self_shifted"],
        default="cross_clip",
        help="Donor chunk policy applied identically to both normal_spliced and extended_plus2.",
    )
    parser.add_argument("--crossfade-ms", type=float, default=4.0)
    parser.add_argument(
        "--split-by",
        choices=["auto", "reciter", "source_clip"],
        default="auto",
        help="Leak-free split grouping key.",
    )
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--num-sample-pairs", type=int, default=12)
    parser.add_argument(
        "--exclude-idgham-naqis",
        action="store_true",
        help="Exclude ييي/ووو idgham naqis with ghunnah occurrences.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    cfg = PipelineConfig(
        output_dir=args.output_dir,
        dataset_repo=args.dataset_repo,
        shards=list(args.shards),
        local_parquet_paths=list(args.local_parquets),
        model_name_or_path=args.model,
        device=args.device,
        batch_size=args.batch_size,
        seed=args.seed,
        min_match_ratio=args.min_match_ratio,
        min_alignment_prob=args.min_alignment_prob,
        isolated_pad_ms=args.isolated_pad_ms,
        window_outer_pad_ms=args.window_outer_pad_ms,
        max_occurrences_per_segment=args.max_occurrences_per_segment,
        max_pairs_per_context=args.max_pairs_per_context,
        max_pairs_per_shard_context=args.max_pairs_per_shard_context,
        splice_mode=args.splice_mode,
        crossfade_ms=args.crossfade_ms,
        split_by=args.split_by,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        num_sample_pairs=args.num_sample_pairs,
        include_idgham_naqis=not args.exclude_idgham_naqis,
    )

    report = run_pipeline(cfg)
    print("\n" + format_verification_report(report))
    sample_info = report.get("listening_samples", {})
    print(
        f"\nExported {sample_info.get('num_pairs_exported', 0)} paired listening samples to: "
        f"{sample_info.get('sample_dir')}"
    )
    print(f"Samples by context: {sample_info.get('pairs_by_context')}")
    if not report["checks_passed"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
