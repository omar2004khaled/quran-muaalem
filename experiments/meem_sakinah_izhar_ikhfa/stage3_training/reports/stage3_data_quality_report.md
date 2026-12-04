# Stage 3 Fine-Tuning — Data Quality, Target Verification & Leak-Free Split Report

> **Strict Non-Modification Notice:** All source audio and metadata in `E:\Muaalem_Tajweed_Dataset\stage4_dataset\`, `synthetic_dataset\`, and `D:\quran-muaalem\` remain completely unmodified.

## 1. Phase 1: Complete 4,000-Sample Target Resolution & Acoustic Verification

- **Total Stage 4 Records Audited:** `4000` samples (`2000` matched pairs).
- **Locally Resolved via `quran_phonetizer` + Full `MoshafAttributes`:** `3962` / `4000`.
- **Resolved via Authoritative Source HF Parquet Metadata (`17` row groups, `2636.3 KB`, zero audio):** `38` / `4000`.
- **All 11 CTC Heads Verified:** Chunk-count parity = **`4000 / 4,000`**, CTC sequence-length feasibility = **`4000 / 4,000`** (tightest CTC headroom = `+16` frames).
- **Honest Target Semantics:**
  - `Correct` (`Izhar_Shafawi`): `'م'` (`id=24`), `shidda_or_rakhawa = 'between'` (`id=2`), `ghonna = 'maghnoon'` (`id=1`).
  - `Incorrect` (`Inappropriate_Meem_Concealment_Nasalization`, `ikhfaa`-mode donors only): acoustic realization target **`'۾۾۾'`** (`id=40` × 3) + **`shidda_or_rakhawa = 'rikhw'`** (`id=3`), while preserving `target_rule = Izhar_Shafawi` at the rule layer (never mislabeled as canonical Ikhfa Shafawi).

### 1.1 Incorrect Realization Audit (Including the 220 Unshifted Samples)

| Incorrect Cohort | Count | Median Donor Dur (ms) | Median Nasal Ratio | Median Donor `P(ikhfa)` | Median Proc `P(meem)` | Median `shidda_between` vs `rikhw` | Phase 1 Disposition |
|---|---:|---:|---:|---:|---:|---|---|
| `shifted_pass` | 1455 | 523.69 | 0.9095 | 0.9998 | 0.2118 | `0.0093` vs `0.0391` | **Eligible (if Correct also clean Tier-A)** |
| `shifted_borderline` | 325 | 517.62 | 0.8932 | 0.9999 | 0.2964 | `0.0126` vs `0.0358` | Excluded (`manual_review_borderline_acoustics`) |
| `unshifted_explicit_172` | 172 | 454.78 | 0.9005 | 0.9998 | 0.9443 | `0.0716` vs `0.0092` | Excluded (baseline still heard Izhar) |
| `unshifted_masked_in_borderline_48` | 48 | 420.09 | 0.9005 | 0.9998 | 0.9223 | `0.0738` vs `0.0138` | Excluded (hidden unshifted inside borderline) |
| `unshifted_all_220` | 220 | 439.94 | 0.9005 | 0.9998 | 0.9414 | `0.0718` vs `0.0105` | **Combined unshifted (`172 + 48`)** |

### 1.2 Phase 1 & Phase 2 Exclusion Accountability (`4,000 / 4,000` Samples Accounted)

- **Phase 1 Eligible Tier-A Pairs:** `1364` pairs (`2728` samples); Excluded at Phase 1 = `636` pairs (`1272` samples).
- **Phase 2 Prototype Overlap Excluded:** `163` pairs (`326` samples).
- **Phase 2 Ayah + Reciter Isolation Pruned:** `587` pairs (`1174` samples).
- **Final Strictly Isolated Training/Val/Test Manifest:** **`614` pairs (`1228` samples)** + **`2772` excluded samples** = **`4,000 / 4,000`** preserved in [stage3_excluded_samples.csv](file:///E:/Muaalem_Tajweed_Dataset/stage3_training/metadata/stage3_excluded_samples.csv).

## 2. Phase 2: 5-Way Leakage-Free Split Verification

| Split | Pairs | Samples | Reciters (`0` overlap) | Moshafs | `word / phrase / ayah` | Unique `src / don / all` Ayahs |
|---|---:|---:|---|---|---|---:|
| `train` | 494 | 988 | `0, 1, 11, 12, 13, 19, 2, 22, 25, 27, 29, 3, 30, 5, 9` | 19 | 92 / 301 / 101 | 386 / 379 / 571 |
| `val` | 60 | 120 | `24, 4` | 2 | 8 / 32 / 20 | 60 / 100 / 151 |
| `test` | 60 | 120 | `7, 8` | 2 | 11 / 39 / 10 | 60 / 103 / 158 |

- **Verified Leakage Checks (`stage3_split_manifest.csv`):** Reciter overlap = `0`, Moshaf overlap = `0`, All-Ayah (`src + cor_don + inc_don`) overlap = `0`, Recording overlap = `0`, Occurrence overlap = `0`, Stage 3 prototype overlap = `0` (`all_assertions_passed = True`).

## 3. Phase 3: Golden Replay & Natural Evaluation Suites (`obadx/muaalem-annotated-v3`)

- **Selective Sparse Streaming Cache:** Avoided full `97.34 GB` Hugging Face download by scanning `185` shard headers/footers and streaming only target row groups (`3,388.2 MB` across the final dense-`ikhfaa` RG completion pass plus prior val/test/train RG caches), yielding `5,296` cached WAVs (`1.765 GB` on disk) pruned to `3,450` finalized clips.
- **Strict Anti-Leakage Partitioning:**
  - `natural_val` (**`150` clips**, `reciters=['24', '4']`): `0` Ayah overlap with ALL Stage 4 (`train/val/test`) & Stage 3 prototype Ayahs (`810` excluded eval Ayahs total) and disjoint from `natural_eval`: `{'canonical_ikhfa_shafawi': 30, 'idgham_and_iqlab': 20, 'izhar_clean': 45, 'noon_ikhfa_haqiqi': 25, 'general_non_meem_quran': 30}`.
  - `natural_eval` (**`500` clips**, `reciters=['7', '8']`): `0` Ayah overlap with ALL Stage 4 (`train/val/test`) & Stage 3 prototype Ayahs and disjoint from `natural_val`: `{'canonical_ikhfa_shafawi': 100, 'idgham_and_iqlab': 75, 'izhar_clean': 150, 'noon_ikhfa_haqiqi': 75, 'general_non_meem_quran': 100}`.
  - `train_replay` (**`2800` clips**, `16` training reciters): `0` Ayah overlap with ALL evaluation/prototype Ayahs (`syn_val | syn_test | nat_val | nat_eval | proto`), `0` reciter overlap with held-out eval reciters `{'24','4','7','8'}`, and `0` source/donor segment/recording overlap with ANY Stage 4 clip: `{'canonical_ikhfa_shafawi': 700, 'idgham_and_iqlab': 350, 'izhar_clean': 840, 'noon_ikhfa_haqiqi': 350, 'general_non_meem_quran': 560}` (subtypes incl. fatha/kasra Izhar & Iqlab/Idgham: `{'canonical_ikhfa_shafawi': 700, 'iqlab': 146, 'idgham': 204, 'izhar_fatha': 840, 'noon_ikhfa_haqiqi': 350, 'general_quran': 560}`).
  - Automated assertions verified (`leakage_assertions_passed = True`).