"""Export a standalone merged HuggingFace model from the 24-layer LoRA checkpoint.

Produces a standard Wav2Vec2BertForMultilevelCTC directory (with tokenizer and
preprocessor files copied from the base model) that plugs directly into the
standard ``Muaalem`` class and normal ``gradio_app.py`` UI without touching the
production base model.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
sys.modules.setdefault("torchvision", None)  # type: ignore[arg-type]

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch
from huggingface_hub import hf_hub_download

from quran_muaalem.ghunnah_lora.lora_model import load_ghunnah_lora_model

EXTRA_HF_FILES = [
    "added_tokens.json",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "vocab.json",
]


def export_merged(
    base_model: str,
    adapter_dir: Path,
    out_dir: Path,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading base ({base_model}) + LoRA adapter ({adapter_dir})...", flush=True)
    peft_model = load_ghunnah_lora_model(
        adapter_dir, base_model_name_or_path=base_model, dtype=torch.float32
    )
    print("Merging 24-layer LoRA weights and trained CTC phoneme head...", flush=True)
    merged = peft_model.merge_and_unload()
    # Save in bfloat16 (matches obadx/muaalem-model-v3_2 inference dtype & keeps disk ~1.2 GB)
    merged = merged.to(dtype=torch.bfloat16)
    merged.save_pretrained(str(out_dir))

    for fname in EXTRA_HF_FILES:
        src = hf_hub_download(base_model, fname)
        shutil.copy2(src, out_dir / fname)

    print(f"Exported standalone merged model to: {out_dir}", flush=True)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, default="obadx/muaalem-model-v3_2")
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "ghunnah_ctc_lora_24layers" / "best_checkpoint",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "ghunnah_ctc_lora_24layers" / "merged_model",
    )
    args = parser.parse_args()
    export_merged(args.base_model, args.adapter_dir, args.out_dir)


if __name__ == "__main__":
    main()
