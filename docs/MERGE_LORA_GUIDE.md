# Merging the Joint Ghunnah + Madd LoRA Adapter with the Base Model

The fine-tuned **Joint Ghunnah + Madd (All 12 Types) 24-Layer LoRA** adapter and its training/evaluation datasets are published on Hugging Face:

- **Fine-Tuned LoRA Adapter:** [`abdo666666666/quran-muaalem-joint-ghunnah-madd-lora`](https://huggingface.co/abdo666666666/quran-muaalem-joint-ghunnah-madd-lora)
- **Ghunnah + Madd Dataset (Parquet):** [`abdo666666666/quran-muaalem-ghunnah-madd-dataset`](https://huggingface.co/datasets/abdo666666666/quran-muaalem-ghunnah-madd-dataset)
- **Base Model:** [`obadx/muaalem-model-v3_2`](https://huggingface.co/obadx/muaalem-model-v3_2)

---

## Quick Start for Merging with `obadx/muaalem-model-v3_2`

### 1. Install dependencies

```bash
pip install -e . peft huggingface_hub
```

### 2. Merge into a standalone model directory

Using Hugging Face Hub for both the base model and the LoRA adapter:

```bash
python scripts/merge_lora_with_base.py \
  --base-model obadx/muaalem-model-v3_2 \
  --adapter abdo666666666/quran-muaalem-joint-ghunnah-madd-lora \
  --output-dir ./merged_joint_ghunnah_madd_model \
  --verify
```

Or if you already have a local copy of `obadx/muaalem-model-v3_2` (and/or local adapter):

```bash
python scripts/merge_lora_with_base.py \
  --base-model /path/to/local/muaalem-model-v3_2 \
  --adapter outputs/joint_ghunnah_madd_lora_24layers/best_checkpoint \
  --output-dir ./merged_joint_ghunnah_madd_model \
  --verify
```

### 3. Run inference with the merged model

```python
import torch
from quran_muaalem import Muaalem

muaalem = Muaalem(
    model_name_or_path="./merged_joint_ghunnah_madd_model",
    device="cuda",
    dtype=torch.bfloat16,
)
```

### 4. (Optional) Combine with another LoRA adapter on the same base model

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

---

## Loading the Dataset from Hugging Face

```python
from datasets import load_dataset

# Load the Madd duration dataset (18,744 clips across 12 Madd types)
madd_ds = load_dataset("abdo666666666/quran-muaalem-ghunnah-madd-dataset", "madd")

# Load the Ghunnah duration dataset (7,670 clips across 10 Ghunnah types)
ghunnah_ds = load_dataset("abdo666666666/quran-muaalem-ghunnah-madd-dataset", "ghunnah")
```
