# Stage 3 Final Fine-Tuning Report (`LoRA r=16` + 11 Trainable CTC Heads)

## 1. Architecture, Parameters & RTX 3060 Hardware Verification (Phase 5)

- **GPU Used:** `NVIDIA GeForce RTX 3060 Laptop GPU` (`6143.5 MiB` VRAM, `bf16=True`).
- **Base Model:** `D:\.cache\huggingface\hub\models--obadx--muaalem-model-v3_2\snapshots\01a1ef9fbe40d144ef845101e89ff924aed3fef5` (`605,754,251` base parameters, completely unmodified on disk).
- **LoRA Config:** `r=16`, `alpha=32`, `dropout=0.05`, targets `['linear_q', 'linear_k', 'linear_v', 'linear_out']` across **all 24 encoder layers + adapter `self_attn`** (`3,276,800` LoRA params).
- **CTC Output Heads:** All **11 heads** in `level_to_lm_head` unfrozen (`76,875` params). Total trainable = **`3,353,675 / 609,031,051` (`0.551%`)**.
- **Global Attention & Stability:** Original global self-attention preserved unmodified (no local window); `ctc_zero_infinity=True`, `layerdrop=0.0`, `apply_spec_augment=False`, `gradient_checkpointing=True (use_reentrant=False)`, `bf16=True`.
- **Two-Sample Gradient & Parity Smoke Test:** All 11 heads finite (`phonemes=0.3468`), non-zero gradients verified across all 24 encoder layers & all 11 CTC heads, checkpoint save/reload weight diff = **`0.0`** (LoRA) / **`0.0`** (Heads), logit diff = **`0.0`**.
- **Peak Training Memory & Config Selection:** Swept up to `28.04 s` (`1,860.7 MiB` mbs=1; `2,209.4 MiB` mbs=2 @ `27.52 s`). Training ran full Stage 4 durations (`max_train_duration_sec=28.5s`) with `micro_batch_size=2`, `effective_batch=16` (`4` matched synthetic pairs [`8` clips] + `8` Golden Replay clips = `50/50`), `AdamW` (`lr_lora=0.0001`, `lr_heads=0.0003`, cosine schedule, 10% warmup).

## 2. Training Progression & Early Stopping (Validation History)

- **Training Runtime:** `4704.2 s` (`496` optimizer steps, early_stopped=`True`, peak VRAM alloc = `2561.0 MiB`).
- **Best Checkpoint:** Epoch **`2.0`** (`E:\Muaalem_Tajweed_Dataset\stage3_training\adapters\best_lora`), validation score = `0.98869`, natural guardrail OK = `True`.

| Epoch | Step | Train Loss | SynVal Strict Rec | SynVal Strict Prec | SynVal Strict F1 | SynVal Broad F1 | SynVal Correct FPR | NatVal PER (Δ) | NatVal Izhar | NatVal Canon Ikhfa | NatVal Noon Ikhfa | Guardrail | Score |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|:---:|---:|
| 0.00 | 0 | — | 1.67% | 100.00% | 3.28% | 99.16% | 0.00% | 0.0008 (+0.0000) | 100.00% | 100.00% | 100.00% | True | 0.0272 |
| 0.50 | 62 | 0.0639 | 78.33% | 100.00% | 87.85% | 97.44% | 0.00% | 0.0003 (-0.0005) | 100.00% | 100.00% | 100.00% | True | 0.8452 |
| 1.00 | 124 | 0.0425 | 96.67% | 100.00% | 98.31% | 99.16% | 0.00% | 0.0008 (+0.0000) | 100.00% | 100.00% | 100.00% | True | 0.9774 |
| 1.50 | 186 | 0.011 | 96.67% | 100.00% | 98.31% | 99.16% | 0.00% | 0.0008 (+0.0000) | 100.00% | 100.00% | 100.00% | True | 0.9774 |
| 2.00 | 248 | 0.01 | 98.33% | 100.00% | 99.16% | 99.16% | 0.00% | 0.0008 (+0.0000) | 100.00% | 100.00% | 100.00% | True | 0.9887 |
| 2.50 | 310 | 0.0059 | 98.33% | 100.00% | 99.16% | 99.16% | 0.00% | 0.0006 (-0.0002) | 100.00% | 100.00% | 100.00% | True | 0.9887 |
| 3.00 | 372 | 0.0069 | 93.33% | 100.00% | 96.55% | 99.16% | 0.00% | 0.0005 (-0.0003) | 100.00% | 100.00% | 100.00% | True | 0.9542 |
| 3.50 | 434 | 0.0061 | 98.33% | 100.00% | 99.16% | 100.00% | 0.00% | 0.0006 (-0.0002) | 100.00% | 100.00% | 100.00% | True | 0.9887 |
| 4.00 | 496 | 0.0084 | 98.33% | 100.00% | 99.16% | 100.00% | 0.00% | 0.0006 (-0.0002) | 100.00% | 100.00% | 100.00% | True | 0.9887 |

## 3. Exact Reproduction Commands

```powershell
python -u E:\Muaalem_Tajweed_Dataset\stage3_training\scripts\phase1_build_targets.py
python -u E:\Muaalem_Tajweed_Dataset\stage3_training\scripts\phase2_build_splits.py
python -u E:\Muaalem_Tajweed_Dataset\stage3_training\scripts\phase3_prepare_replay.py
python -u E:\Muaalem_Tajweed_Dataset\stage3_training\scripts\phase3_complete_cached.py
E:\Muaalem_Tajweed_Dataset\stage3_training\.venv-stage3\Scripts\python.exe -u E:\Muaalem_Tajweed_Dataset\stage3_training\scripts\phase5_smoke_test.py
E:\Muaalem_Tajweed_Dataset\stage3_training\.venv-stage3\Scripts\python.exe -u E:\Muaalem_Tajweed_Dataset\stage3_training\scripts\train_stage3_lora.py --config E:\Muaalem_Tajweed_Dataset\stage3_training\configs\stage3_training_config.json
E:\Muaalem_Tajweed_Dataset\stage3_training\.venv-stage3\Scripts\python.exe -u E:\Muaalem_Tajweed_Dataset\stage3_training\scripts\evaluate_stage3.py --config E:\Muaalem_Tajweed_Dataset\stage3_training\configs\stage3_training_config.json --adapter-dir E:\Muaalem_Tajweed_Dataset\stage3_training\adapters\best_lora
python -u E:\Muaalem_Tajweed_Dataset\stage3_training\scripts\build_phase8_reports.py
```