# Experiment F — Pure 11-CTC-Head Model Report (`exp_f_ctc_only`, ZERO Extra Heads)

> Architecture: Unmodified **`obadx/muaalem-model-v3_2`** (`Wav2Vec2BertForMultilevelCTC`, 24+1 LoRA `r=16, alpha=32` + 11 unfrozen CTC heads = `3,353,675` trainable params = `0.551%`). **ZERO auxiliary layers or extra classification heads.**

## 1. Held-Out Unseen-Reciter Test (`n=609` clips, Reciters `7` & `8`)

| Mode | Real Macro F1 | Ghunnah Macro F1 | Overall Acc | Error Det F1 | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|
| **Strict Raw Pure-CTC** (`best_hyp` only) | `0.6800` | `0.4902` | `0.8473` | `0.8979` | `0.3097` | `0.0991` |
| **Calibrated Pure-CTC** (`rk>=0.1`, `mk>=0.12`) | `0.6628` | `0.4902` | `0.8440` | `0.8959` | `0.3226` | `0.0991` |

## 2. Natural Quranic Preservation (`n=580` Test + `330` Clean Meem Slots)

- **Overall Natural Test PER (`580` clips):** **`0.00139`**
- **Natural Clean Meem Slot Pass Rates (`330` clips — checking `12/86` Idgham fix!):**
  - `izhar_clean`: Raw `226/249 (0.9076)` | Calibrated `226/249 (0.9076)`
  - `canonical_ikhfa_shafawi`: Raw `87/101 (0.8614)` | Calibrated `87/101 (0.8614)`
  - `canonical_idgham_shafawi`: Raw **`82/86 (0.9535)`** | Calibrated **`82/86 (0.9535)`**

## 3. Five Real Manual Voice Recordings (ZERO Extra Heads)

- **Strict Raw Pure-CTC Solved:** **`1 / 5`**
- **Calibrated Pure-CTC Solved:** **`3 / 5`**

| File | Expected | Raw Hyp | `rk / mk / gh_no` | Raw Verdict | Calibrated Verdict | Match |
|---|---|---|---|---|---|---|
| `idgham-h-g-2-10-0-3.wav` | `concealed_meem + full_sustained` | `مممم` | `0.000 / 0.034 / 0.000` | `none` (1.00/0.80) | `none` (1.00/0.80) | Raw=False / Cal=False |
| `idgham-h-ng-2-10-0-3.wav` | `concealed_meem + none/insufficient` | `ممم` | `0.124 / 0.040 / 0.060` | `insufficient_ghunnah` (0.96/0.65) | `insufficient_ghunnah` (0.96/0.65) | Raw=False / Cal=False |
| `ikhfa-h-ng-13-24-0-3.wav` | `concealed_meem + none/insufficient` | `م` | `0.244 / 0.018 / 0.052` | `izhar_instead_of_ikhfa+absent_ghunnah` (0.97/0.97) | `absent_ghunnah` (0.97/0.97) | Raw=False / Cal=True |
| `izhar-h-g-1-2-0-2.wav` | `concealed_meem + full_sustained` | `۾۾۾` | `0.220 / 0.517 / 0.003` | `ikhfa_instead_of_izhar+inappropriate_ghunnah` (1.00/0.99) | `ikhfa_instead_of_izhar+inappropriate_ghunnah` (1.00/0.99) | Raw=True / Cal=True |
| `izhar-h-ng-1-2-0-2.wav` | `concealed_meem + none/insufficient` | `م` | `0.374 / 0.039 / 0.062` | `none` (0.94/0.94) | `ikhfa_instead_of_izhar` (0.94/0.94) | Raw=False / Cal=True |
