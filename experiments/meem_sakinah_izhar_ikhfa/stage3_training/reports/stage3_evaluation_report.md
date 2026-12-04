# Stage 3 Comprehensive Evaluation Report — Pretrained Baseline vs. Fine-Tuned Best Model

> [!WARNING]
> **Synthetic-vs-Real Disclaimer:** Synthetic test results (`syn_test` / `syn_val`, using unseen reciters and unseen Ayahs) measure discrimination on controlled donor-spliced contrasts (`ikhfaa`-mode donors); they **do not** prove identical accuracy on spontaneous novice errors in the wild without separate human-annotated novice test speech. Natural Quran preservation is measured independently on `500` completely unedited unseen-reciter/unseen-Ayah segments (`nat_eval`).

## 1. Headline Comparison (`syn_test` Unseen Reciters `['7', '8']`, `n=60` Pairs / `120` Clips & `syn_val` `['24', '4']`)

| Metric | `syn_test` Baseline | `syn_test` Fine-Tuned | `syn_val` Baseline | `syn_val` Fine-Tuned |
|---|---:|---:|---:|---:|
| **Strict Incorrect Detection Recall (`'۾...'` + `rikhw`)** | 3.33% | **100.00%** | 1.67% | **98.33%** |
| **Strict Incorrect Precision** | 100.00% | **100.00%** | 100.00% | **100.00%** |
| **Strict Incorrect F1** | 6.45% | **100.00%** | 3.28% | **99.16%** |
| **Broad Non-Izhar Detection Recall** | 96.67% | **100.00%** | 98.33% | **98.33%** |
| **Broad Non-Izhar Detection Precision / F1** | 100.00% / 98.31% | **100.00% / 100.00%** | 100.00% / 99.16% | **100.00% / 99.16%** |
| **Correct Izhar False-Positive Rate (FPR)** | 0.00% | **0.00%** | 0.00% | **0.00%** |
| **Matched-Pair Strict Consistency** | 3.33% | **100.00%** | 1.67% | **98.33%** |
| **Phoneme Error Rate (PER vs. Realization Target)** | 0.0516 | **0.0021** | 0.0362 | **0.0006** |
| **Non-Target Context PER** | 0.0215 | **0.0015** | 0.0145 | **0.0008** |

## 2. Confusion Matrices & Predicted Target Categories (`syn_test`, `n=60+60`)

### 2.1 Binary Decision Confusion Matrix

| True Class | Predicted Izhar (`'م'`+`between`) | Predicted Strict Concealed (`'۾...'`+`rikhw`) | Other Non-Izhar Shift | Model |
|---|---:|---:|---:|---|
| Correct (`n=60`) | 60 | — *(see FPR=0)* | 0 | Baseline |
| **Correct (`n=60`)** | **60** | — *(see FPR=0)* | **0** | **Fine-Tuned** |
| Incorrect (`n=60`) | 2 | 2 | 56 | Baseline |
| **Incorrect (`n=60`)** | **0** | **60** | **0** | **Fine-Tuned** |

### 2.2 Multi-Class Target Phoneme Category Confusion (`syn_test` Incorrect `n=60`)

- **Baseline `Incorrect` categories:** `{'izhar_m': 2, 'meem_ikhfa_۾': 2, 'noon_ikhfa_ں': 18, 'geminated_meem_مم': 28, 'glide_وو_يي': 0, 'other': 3, 'deleted': 7}` | `shidda`: `{'between': 30, 'none': 7, 'rikhw': 23}`
- **Fine-Tuned `Incorrect` categories:** `{'izhar_m': 0, 'meem_ikhfa_۾': 60, 'noon_ikhfa_ں': 0, 'geminated_meem_مم': 0, 'glide_وو_يي': 0, 'other': 0, 'deleted': 0}` | `shidda`: `{'rikhw': 60}`
- **Baseline `Correct` categories:** `{'izhar_m': 60, 'meem_ikhfa_۾': 0, 'noon_ikhfa_ں': 0, 'geminated_meem_مم': 0, 'glide_وو_يي': 0, 'other': 0, 'deleted': 0}` | `shidda`: `{'between': 60}`
- **Fine-Tuned `Correct` categories:** `{'izhar_m': 60, 'meem_ikhfa_۾': 0, 'noon_ikhfa_ں': 0, 'geminated_meem_مم': 0, 'glide_وو_يي': 0, 'other': 0, 'deleted': 0}` | `shidda`: `{'between': 60}`

## 3. Stratified Breakdowns (`syn_test` Unseen Reciters `['7', '8']`)

### 3.1 By Sample Level (`word_level`, `phrase_level`, `ayah_level`)

| Level | Pairs | Base Strict Rec / F1 | FT Strict Rec / F1 | Base FPR | FT FPR | Base PER -> FT PER |
|---|---:|---|---|---:|---:|---|
| `word_level` | 11 | 0.00% / 0.00% | **100.00% / 100.00%** | 0.00% | 0.00% | 0.1018 -> **0.0000** |
| `phrase_level` | 39 | 2.56% / 5.00% | **100.00% / 100.00%** | 0.00% | 0.00% | 0.0673 -> **0.0037** |
| `ayah_level` | 10 | 10.00% / 18.18% | **100.00% / 100.00%** | 0.00% | 0.00% | 0.0171 -> **0.0000** |

### 3.2 By Unseen Reciter & Moshaf (`syn_test` + `syn_val`)

| Split / Reciter-Moshaf | Pairs | Base Strict Rec / F1 | FT Strict Rec / F1 | Base FPR | FT FPR |
|---|---:|---|---|---:|---:|
| `syn_test` `reader=7_moshaf=7.0` | 19 | 5.26% / 10.00% | **100.00% / 100.00%** | 0.00% | 0.00% |
| `syn_test` `reader=8_moshaf=8.0` | 41 | 2.44% / 4.76% | **100.00% / 100.00%** | 0.00% | 0.00% |
| `syn_val` `reader=24_moshaf=24.0` | 39 | 2.56% / 5.00% | **97.44% / 98.70%** | 0.00% | 0.00% |
| `syn_val` `reader=4_moshaf=4.0` | 21 | 0.00% / 0.00% | **100.00% / 100.00%** | 0.00% | 0.00% |

### 3.3 By Duration Bin (Including Longer Ayahs)

| Duration Bin | `syn_test` Samples | Base Strict Rec / F1 | FT Strict Rec / F1 | FT FPR | `nat_eval` Clips | `nat_eval` PER Base -> FT |
|---|---:|---|---|---:|---:|---|
| `<5s` | 39 | 0.00% / 0.00% | 100.00% / 100.00% | 0.00% | 39 | 0.0075 -> 0.0066 |
| `5-12s` | 65 | 2.94% / 5.71% | 100.00% / 100.00% | 0.00% | 295 | 0.0016 -> 0.0011 |
| `12-20s` | 14 | 14.29% / 25.00% | 100.00% / 100.00% | 0.00% | 166 | 0.0021 -> 0.0008 |
| `>20s` | 2 | 0.00% / 0.00% | 100.00% / 100.00% | 0.00% | 0 | — |

### 3.4 By Following Letter (`next_letter`) & Preceding Vowel (`prev_vowel`) on `syn_test`

| `next_letter` | `n` Samples | Base Strict Rec | FT Strict Rec | FT Broad Rec | FT FPR |
|---|---:|---:|---:|---:|---:|
| `و` | 34 | 0.00% | **100.00%** | 100.00% | 0.00% |
| `ف` | 18 | 0.00% | **100.00%** | 100.00% | 0.00% |
| `إ` | 12 | 0.00% | **100.00%** | 100.00% | 0.00% |
| `ل` | 10 | 20.00% | **100.00%** | 100.00% | 0.00% |
| `ت` | 8 | 0.00% | **100.00%** | 100.00% | 0.00% |
| `س` | 8 | 0.00% | **100.00%** | 100.00% | 0.00% |
| `أ` | 6 | 0.00% | **100.00%** | 100.00% | 0.00% |
| `ي` | 6 | 0.00% | **100.00%** | 100.00% | 0.00% |
| `ع` | 4 | 0.00% | **100.00%** | 100.00% | 0.00% |
| `ء` | 2 | 0.00% | **100.00%** | 100.00% | 0.00% |
| `ج` | 2 | 100.00% | **100.00%** | 100.00% | 0.00% |
| `ر` | 2 | 0.00% | **100.00%** | 100.00% | 0.00% |
| `ش` | 2 | 0.00% | **100.00%** | 100.00% | 0.00% |
| `ظ` | 2 | 0.00% | **100.00%** | 100.00% | 0.00% |
| `ك` | 2 | 0.00% | **100.00%** | 100.00% | 0.00% |
| `ن` | 2 | 0.00% | **100.00%** | 100.00% | 0.00% |

| `prev_vowel` | `n` Samples | Base Strict Rec | FT Strict Rec | FT FPR |
|---|---:|---:|---:|---:|
| `damma` | 112 | 3.57% | **100.00%** | 0.00% |
| `kasra` | 8 | 0.00% | **100.00%** | 0.00% |

## 4. Natural Quran-Recitation Regression & Sifat Evaluation (`nat_eval`, `n=500` Unseen Clips)

- **Overall PER:** Baseline `0.0021` -> Fine-Tuned **`0.0011`** (`Δ = -0.0010`).
- **Macro Sifat Accuracy (10 heads):** Baseline `0.9998` -> Fine-Tuned **`0.9993`** (`Δ = -0.0005`).
- **Canonical Ikhfa Shafawi (`م + ب`) Preservation Check:** Baseline `{'targets': 101, 'preserved_strict': 101, 'flagged_izhar': 0, 'shifted_noon': 0, 'other': 0}` -> Fine-Tuned **`{'targets': 101, 'preserved_strict': 101, 'flagged_izhar': 0, 'shifted_noon': 0, 'other': 0}`**.
- **Natural Izhar Clean Specificity by Vowel Subtype:** Baseline `{'izhar_fatha': {'targets': 169, 'preserved': 169, 'flagged_concealed': 0, 'specificity': 1.0}, 'izhar_kasra': {'targets': 100, 'preserved': 100, 'flagged_concealed': 0, 'specificity': 1.0}}` -> Fine-Tuned **`{'izhar_fatha': {'targets': 169, 'preserved': 169, 'flagged_concealed': 0, 'specificity': 1.0}, 'izhar_kasra': {'targets': 100, 'preserved': 100, 'flagged_concealed': 0, 'specificity': 1.0}}`**.

| Natural Evaluation Bucket | Clips | Targets | Base Preservation | FT Preservation | Base PER -> FT PER |
|---|---:|---:|---:|---:|---|
| `canonical_ikhfa_shafawi` | 100 | 101 | 100.00% | **100.00%** | 0.0016 -> **0.0007** |
| `general_non_meem_quran` | 100 | 0 | — | **—** | 0.0017 -> **0.0014** |
| `idgham_and_iqlab` | 75 | 87 | 96.55% | **98.85%** | 0.0043 -> **0.0013** |
| `izhar_clean` | 150 | 269 | 100.00% | **100.00%** | 0.0013 -> **0.0007** |
| `noon_ikhfa_haqiqi` | 75 | 98 | 100.00% | **100.00%** | 0.0028 -> **0.0024** |

### Per-Sifat Head Accuracy Comparison (`nat_eval`)

| Sifat Head | Baseline Acc | Fine-Tuned Acc | Δ |
|---|---:|---:|---:|
| `ghonna` | 0.9999 | 0.9991 | -0.0008 |
| `hams_or_jahr` | 0.9995 | 0.9987 | -0.0008 |
| `istitala` | 0.9999 | 0.9997 | -0.0002 |
| `itbaq` | 0.9998 | 0.9996 | -0.0002 |
| `qalqla` | 0.9998 | 0.9998 | +0.0000 |
| `safeer` | 0.9998 | 0.9996 | -0.0002 |
| `shidda_or_rakhawa` | 0.9994 | 0.9979 | -0.0015 |
| `tafashie` | 0.9997 | 0.9999 | +0.0002 |
| `tafkheem_or_taqeeq` | 0.9997 | 0.9992 | -0.0005 |
| `tikraar` | 1.0000 | 0.9998 | -0.0002 |