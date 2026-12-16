---
base_model: obadx/muaalem-model-v3_2
datasets:
- abdo666666666/quran-muaalem-ghunnah-madd-dataset
language:
- ar
library_name: peft
license: other
license_name: qml-1.0
license_link: LICENSE
pipeline_tag: automatic-speech-recognition
tags:
- base_model:adapter:obadx/muaalem-model-v3_2
- quran
- tajweed
- ghunnah
- madd
- lora
- peft
- wav2vec2-bert
- ctc
- arabic
---

# Quran Muaalem — Joint Ghunnah + Madd (All 12 Types) 24-Layer LoRA Adapter

This repository contains a **PEFT LoRA adapter** fine-tuned on top of [`obadx/muaalem-model-v3_2`](https://huggingface.co/obadx/muaalem-model-v3_2) (`Wav2Vec2BertForMultilevelCTC`) to accurately measure **both Ghunnah duration (`-2` to `+10` phonemes)** and **all 12 Madd types (`-4` to `+10` phonemes)** using **pure raw CTC decoding**, while keeping all 10 Tajweed *Sifat* heads strictly frozen (`0` regression).

- **Base Model:** [`obadx/muaalem-model-v3_2`](https://huggingface.co/obadx/muaalem-model-v3_2)
- **Training Dataset:** [`abdo666666666/quran-muaalem-ghunnah-madd-dataset`](https://huggingface.co/datasets/abdo666666666/quran-muaalem-ghunnah-madd-dataset)
- **Source Code:** [`omar2004khaled/quran-muaalem` (`ghunnah-v3` branch)](https://github.com/omar2004khaled/quran-muaalem/tree/ghunnah-v3)
- **Adapter Size:** ~44.8 MB (`11,185,195` trainable parameters = `1.813%` of `616,939,446` total parameters)

---

## How to Merge with Your Base Model (`obadx/muaalem-model-v3_2`)

Because `obadx/muaalem-model-v3_2` uses the custom `Wav2Vec2BertForMultilevelCTC` architecture from `quran-muaalem`, install `quran-muaalem` and `peft` first:

```bash
git clone -b ghunnah-v3 https://github.com/omar2004khaled/quran-muaalem.git
cd quran-muaalem
pip install -e . peft huggingface_hub
```

### Option 1: One-Command Merge into a Standalone Model (Recommended)

Use the included `scripts/merge_lora_with_base.py` script (also uploaded in this Hugging Face repo as [`merge_with_base.py`](./merge_with_base.py)). It works whether your base model is on Hugging Face Hub **or** stored locally on disk:

```bash
# If loading base model from Hugging Face Hub:
python scripts/merge_lora_with_base.py \
  --base-model obadx/muaalem-model-v3_2 \
  --adapter abdo666666666/quran-muaalem-joint-ghunnah-madd-lora \
  --output-dir ./merged_joint_ghunnah_madd_model \
  --verify

# If you already have the base model downloaded locally:
python scripts/merge_lora_with_base.py \
  --base-model /path/to/local/muaalem-model-v3_2 \
  --adapter abdo666666666/quran-muaalem-joint-ghunnah-madd-lora \
  --output-dir ./merged_joint_ghunnah_madd_model \
  --verify
```

The resulting `./merged_joint_ghunnah_madd_model` folder is a **drop-in standalone model** (~1.2 GB in `bfloat16`) with all tokenizer and feature-extractor files copied over. Load it directly with standard `Muaalem`:

```python
import torch
from quran_muaalem import Muaalem

muaalem = Muaalem(
    model_name_or_path="./merged_joint_ghunnah_madd_model",
    device="cuda",
    dtype=torch.bfloat16,
)
```

### Option 2: Merge Directly in Python

```python
import shutil
import sys
from pathlib import Path

# Guard against broken torchvision installs on some Windows environments
sys.modules.setdefault("torchvision", None)

import torch
from huggingface_hub import hf_hub_download
from peft import PeftModel
from quran_muaalem.modeling.modeling_multi_level_ctc import Wav2Vec2BertForMultilevelCTC

BASE_MODEL = "obadx/muaalem-model-v3_2"  # or your local base model folder
ADAPTER_ID = "abdo666666666/quran-muaalem-joint-ghunnah-madd-lora"
OUT_DIR = Path("./merged_joint_ghunnah_madd_model")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load base model in float32 for accurate LoRA folding (compatible with transformers 4.55+)
base_model = Wav2Vec2BertForMultilevelCTC.from_pretrained(BASE_MODEL).to(dtype=torch.float32)

# 2. Attach LoRA adapter (all 24 Conformer layers + trained level_to_lm_head.phonemes)
peft_model = PeftModel.from_pretrained(base_model, ADAPTER_ID)

# 3. Fold LoRA weights into base weights and unload PEFT wrapper
merged_model = peft_model.merge_and_unload().to(dtype=torch.bfloat16)
merged_model.save_pretrained(str(OUT_DIR))

# 4. Copy tokenizer & preprocessor config files from base model
for fname in [
    "added_tokens.json",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "vocab.json",
]:
    if Path(BASE_MODEL).is_dir():
        src = Path(BASE_MODEL) / fname
        if src.exists():
            shutil.copy2(src, OUT_DIR / fname)
    else:
        shutil.copy2(hf_hub_download(BASE_MODEL, fname), OUT_DIR / fname)
```

### Option 3: Load Dynamically Without Merging

```python
import sys
sys.modules.setdefault("torchvision", None)

import torch
from peft import PeftModel
from quran_muaalem import Muaalem

muaalem = Muaalem(
    model_name_or_path="obadx/muaalem-model-v3_2",
    device="cuda",
    dtype=torch.bfloat16,
)
muaalem.model = PeftModel.from_pretrained(
    muaalem.model,
    "abdo666666666/quran-muaalem-joint-ghunnah-madd-lora",
).to("cuda", dtype=torch.bfloat16).eval()
```

### Option 4: Combining With Another LoRA Adapter on `obadx/muaalem-model-v3_2`

If you also fine-tuned your own PEFT LoRA adapter (with matching rank `r=16`) on `obadx/muaalem-model-v3_2`, you can combine both adapters before merging:

```bash
python scripts/merge_lora_with_base.py \
  --base-model obadx/muaalem-model-v3_2 \
  --adapter abdo666666666/quran-muaalem-joint-ghunnah-madd-lora \
  --second-adapter /path/to/your-other-lora \
  --weights 1.0 1.0 \
  --combination-type ties \
  --density 0.7 \
  --output-dir ./merged_combined_model \
  --verify
```

> **Note on `modules_to_save`:** This adapter trains `level_to_lm_head.phonemes` (via `modules_to_save`) while keeping all 10 Tajweed Sifat heads frozen. `scripts/merge_lora_with_base.py` automatically preserves any adapter-specific `modules_to_save` heads and performs a normalized weighted average if both adapters modify the same head.

---

## Architecture & Training Details

| Parameter | Value |
|---|---|
| Base architecture | `Wav2Vec2BertForMultilevelCTC` (24 Conformer encoder layers) |
| PEFT method | LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `bias="none"`) |
| Target modules (all 24 layers) | `self_attn.linear_q`, `linear_k`, `linear_v`, `linear_out`, `ffn1.intermediate_dense`, `ffn1.output_dense`, `ffn2.intermediate_dense`, `ffn2.output_dense` |
| `modules_to_save` | `level_to_lm_head.phonemes` |
| Frozen heads | All 10 Tajweed *Sifat* heads (`hams_or_jahr`, `shidda_or_rakhawa`, `tafkheem_or_taqeeq`, `itbaq`, `safeer`, `qalqla`, `tikraar`, `tafashie`, `istitala`, `ghonna`) |
| Trainable / total params | `11,185,195 / 616,939,446` (`1.813%`) |
| Warm-start initialization | Multi-length Ghunnah 24-layer LoRA (`-2..+10`) |
| Data split (zero reciter overlap) | Train reciters `[0, 3, 6, 11, 25, 28]` · Val reciter `[30]` · Test reciter `[29]` |
| Task mix & schedule | 55% Madd / 45% Ghunnah, 2,000 samples/epoch, best epoch 4/4, LR `1.8e-4`, bf16 base + fp32 trainable params |

---

## Evaluation Results (Pure Raw CTC — Unseen Reciters)

All metrics below are computed with **pure raw CTC decoding** (no heuristic/acoustic post-processing) on **completely unseen reciters** (Val = Reciter 30, Held-Out Test = Reciter 29).

### Overall Summary

| Benchmark | Split | 3-Way Acc | Ext Acc | Within ±1 | MAE (phonemes) | Pearson `r` | Normal CER |
|---|---|---:|---:|---:|---:|---:|---:|
| **Base Model** — Madd (`-4..+10`) Clean | Val (Reciter 30) | 26.45% | 38.65% | 19.61% | 5.255 | 0.2219 | — |
| **Joint LoRA** — Madd (`-4..+10`) Clean | Val (Reciter 30) | **81.19%** | **88.26%** | **51.88%** | **2.158** | **0.7656** | **0.69%** |
| **Joint LoRA** — Madd (`-4..+10`) Noisy | Val (Reciter 30) | 79.25% | 87.00% | 48.69% | 2.383 | 0.7345 | — |
| **Joint LoRA** — Madd (`-4..+10`) Clean | Test (Reciter 29) | **79.16%** | **86.18%** | **47.66%** | **2.459** | **0.7054** | **0.99%** |
| **Joint LoRA** — Madd (`-4..+10`) Noisy | Test (Reciter 29) | 75.76% | 82.90% | 43.68% | 2.648 | 0.6817 | — |
| **Joint LoRA** — Ghunnah (`-2..+10`) Clean | Test (Reciter 29) | **92.37%** | **95.62%** | **72.73%** | **1.289** | **0.8482** | **0.35%** |
| **Joint LoRA** — Ghunnah (`-2..+10`) Noisy | Test (Reciter 29) | 90.26% | 93.83% | 72.56% | 1.362 | 0.8273 | — |

### Madd Held-Out Test Breakdown by Type (Reciter 29, Clean)

| Madd Type | Samples (`N`) | 3-Way Acc | Ext Acc | Within ±1 | MAE |
|---|---:|---:|---:|---:|---:|
| `madd_badal` | 98 | 89.8% | 96.9% | 56.1% | 1.76 |
| `madd_tabii` | 98 | 83.7% | 90.8% | 55.1% | 2.08 |
| `madd_iwad` | 98 | 81.6% | 83.7% | 52.0% | 2.41 |
| `madd_leen` | 84 | 81.0% | 82.1% | 32.1% | 3.69 |
| `madd_aared` | 98 | 80.6% | 90.8% | 62.2% | 1.58 |
| `madd_muttasil` | 98 | 80.6% | 85.7% | 39.8% | 2.61 |
| `madd_muttasil_waqf` | 35 | 80.0% | 82.9% | 51.4% | 2.06 |
| `madd_lazim_kalimi` | 112 | 79.5% | 87.5% | 45.5% | 2.34 |
| `madd_munfasil` | 35 | 74.3% | 85.7% | 42.9% | 2.54 |
| `madd_silah_sughra` | 98 | 58.2% | 72.5% | 36.7% | 3.50 |

### 10 Tajweed Sifat Heads — Zero-Regression Audit (11,138 frames)

All 10 Sifat heads remain frozen and retain >95.2% agreement with the base model:
`tikraar` 96.18% · `hams_or_jahr` 95.89% · `tafashie` 95.85% · `istitala` 95.80% · `itbaq` 95.56% · `tafkheem_or_taqeeq` 95.55% · `shidda_or_rakhawa` 95.47% · `safeer` 95.37% · `qalqla` 95.31% · `ghonna` 95.21%.

---

## Files in This Repository

- `adapter_model.safetensors` — 24-layer LoRA weights + trained `level_to_lm_head.phonemes` head (~44.8 MB)
- `adapter_config.json` — PEFT LoRA configuration
- `merge_with_base.py` — Standalone script to merge this adapter into `obadx/muaalem-model-v3_2` (local or HF Hub)
- `eval/` — Full evaluation reports (`comparison_report.txt`, `comparison_metrics.json`, `sifat_regression_report.json`, `split_summary.json`, `lora_config_summary.json`, `training_history.jsonl`)
- `LICENSE` & `NOTICE` — Quran Muaalem License 1.0 (Apache 2.0 + QML conditions)

## Troubleshooting

- **Windows `RuntimeError: operator torchvision::nms does not exist`**: Add `import sys; sys.modules.setdefault("torchvision", None)` before importing `peft` or `transformers` (already handled inside `merge_with_base.py`).
- **Base model class not found**: Make sure `quran-muaalem` is installed (`pip install -e .`) because `Wav2Vec2BertForMultilevelCTC` is defined in `quran_muaalem.modeling.modeling_multi_level_ctc`.

## License

Released under the **Quran Muaalem License (QML) 1.0** (Apache-2.0 base license with additional conditions; see [`LICENSE`](./LICENSE) and [`NOTICE`](./NOTICE)), matching [`obadx/muaalem-model-v3_2`](https://huggingface.co/obadx/muaalem-model-v3_2).
