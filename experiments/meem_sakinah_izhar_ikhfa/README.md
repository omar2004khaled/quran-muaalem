# Meem Sakinah Izhar vs. Inappropriate Concealment — Dataset Pipeline & Stage 3 LoRA Fine-Tuning

Self-contained archive of the synthetic data generation pipeline (`dataset_pipeline/`) and Stage 3 LoRA + 11-CTC-head fine-tuning, evaluation, reports, and best adapter weights (`stage3_training/`) for `obadx/muaalem-model-v3_2`.

## Directory Structure

- `dataset_pipeline/`
  - `scripts/` — Stage 1–4 Hugging Face sparse streaming (`hf_parquet_io.py`), occurrence indexing, donor selection, cross-Ayah splicing, acoustic QC, dashboards, and baseline evaluation scripts.
  - `reports/` — Stage 1–4 validation, investigation, listening dashboards, and training readiness reports.
  - `metadata/` — Stage 3 V2 prototype (`20` samples) and Stage 4 (`4,000` samples / `2,000` pairs) metadata & baseline evaluation outputs.
- `stage3_training/`
  - `scripts/` — Phase 1 target builder, Phase 2 5-way leak-free split builder, Phase 3 Golden Replay & natural eval cache builders, shared dataset/eval utilities, Phase 5 RTX 3060 smoke test, resumable trainer (`train_stage3_lora.py`), evaluator (`evaluate_stage3.py`), report generator (`build_phase8_reports.py`), and localhost comparison UI (`stage3_gradio_app.py`).
  - `configs/stage3_training_config.json` — Frozen training configuration (`LoRA r=16`, `alpha=32`, `dropout=0.05` on `linear_q/k/v/out` across all 24 encoder + adapter layers, all 11 `level_to_lm_head` heads trainable, global self-attention preserved, `bf16`, gradient checkpointing).
  - `metadata/` — Stage 3 split manifests, final training/val/test CSVs, Golden Replay (`2,800`), Natural Val (`150`), Natural Eval (`500`), and full exclusion accountability (`stage3_excluded_samples.csv`).
  - `evaluation/` — Pretrained baseline vs. fine-tuned `best_lora` full metrics (`stage3_eval_results.json`) and clip-level predictions (`stage3_eval_predictions.csv`).
  - `logs/` — Phase 1–5 audit JSONs, `training_history.jsonl`, and `train_summary.json`.
  - `adapters/best_lora/` — Best validation checkpoint (Epoch `2.00`, `global_step=248`, `val_score=0.98869`): `adapter_model.safetensors`, `adapter_config.json`, `ctc_heads.pt`, `best_metrics.json`, `README.md`.
  - `reports/` — Final data quality, training, evaluation, and engineering decisions Markdown reports.

## Key Results Summary (`obadx/muaalem-model-v3_2` Baseline vs. `best_lora`)

| Suite | Metric | Baseline | Fine-Tuned (`best_lora`) |
|---|---|---:|---:|
| **`syn_test`** (`60` pairs / `120` clips, unseen reciters `['7', '8']`, unseen Ayahs) | Strict Incorrect Recall (`'۾...'` + `rikhw`) | `3.33%` | **`100.00%`** |
| **`syn_test`** | Strict Incorrect Precision / F1 | `100.00%` / `6.45%` | **`100.00%` / `100.00%`** |
| **`syn_test`** | Correct Izhar False-Positive Rate | `0.00%` | **`0.00%`** |
| **`syn_test`** | Matched-Pair Strict Consistency | `3.33%` | **`100.00%`** |
| **`syn_test`** | Phoneme PER / Context PER | `0.0516` / `0.0215` | **`0.0021` / `0.0015`** |
| **`nat_eval`** (`500` unedited clips, unseen reciters `['7', '8']`, unseen Ayahs) | Overall PER | `0.0021` | **`0.0011` (`-0.0010`)** |
| **`nat_eval`** | Macro Sifat Accuracy (10 heads) | `0.9998` | **`0.9993`** |
| **`nat_eval`** | Natural Izhar Preservation (`169` fatha + `100` kasra) | `100.00%` | **`100.00%` (`269/269`)** |
| **`nat_eval`** | Canonical Ikhfa Shafawi (`م + ب`) Preservation | `100.00%` | **`100.00%` (`101/101`)** |
| **`nat_eval`** | Noon Ikhfa Haqiqi Preservation | `100.00%` | **`100.00%` (`98/98`)** |
| **`nat_eval`** | Idgham & Iqlab Preservation | `96.55%` | **`98.85%` (`86/87`)** |

> **Scope & Synthetic-vs-Real Caveat:** `syn_test` measures discrimination on cross-Ayah donor-spliced `ikhfaa`-mode concealments (`'۾۾۾'`, `rikhw`); human-annotated spontaneous learner speech validation remains an important next step.

## Intentionally Excluded Local Caches (Kept Under `E:\Muaalem_Tajweed_Dataset\`)

To keep the repository lightweight, the following heavy/transient artifacts stay local on disk under `E:\Muaalem_Tajweed_Dataset\` and are not committed to Git:
- Audio datasets & WAV caches: `stage4_dataset/`, `synthetic_dataset/`, `extracted_segments/`, `original_audio/`, `rejected_samples/`, `manual_review/*.zip`, `stage3_training/golden_replay_cache/`
- Resolved JSONL/Parquet caches & raw logs: `stage3_all4000_resolved_targets.jsonl` (`34.7 MB`), `_parquet_sifat_cache.json`, `*.log`
- Optimizer checkpoints, final epoch weights & virtualenv: `stage3_training/checkpoints/`, `stage3_training/adapters/final_lora/`, `stage3_training/.venv-stage3/`

## Running the Localhost Comparison UI

From an environment where `E:\Muaalem_Tajweed_Dataset\` audio files exist locally:

```powershell
& "E:\Muaalem_Tajweed_Dataset\stage3_training\.venv-stage3\Scripts\python.exe" -u E:\Muaalem_Tajweed_Dataset\stage3_training\scripts\stage3_gradio_app.py --port 7860
```
