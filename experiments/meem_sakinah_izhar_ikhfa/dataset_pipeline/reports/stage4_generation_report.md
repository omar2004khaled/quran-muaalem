# Stage 4 Full-Scale Dataset Generation Report

> **Run Status:** `COMPLETE`  
> **Generated At (UTC):** `2026-12-04T01:57:22.361178+00:00`

## Task Definition & Honest Labeling Guarantee
- **Correct (`label = "Correct"`):** Meem Sakinah pronounced with **Izhar Shafawi** (`actual_pronunciation_class = "Izhar_Shafawi"`, `donor_source_rule = "izhar_shafawi_cross_ayah"`).
- **Incorrect (`label = "Incorrect"`):** **Deliberate inappropriate concealment/nasalization of Meem where Izhar is required** (`actual_pronunciation_class = "Inappropriate_Meem_Concealment_Nasalization"`, `donor_source_rule = "ikhfa_shafawi_before_baa"`).
- Synthetic Incorrect samples before non-Baa letters are **not** mislabeled as canonical Ikhfa Shafawi (`ikhfa_shafawi_before_baa` records only the source acoustic donor rule).

## Deliverables
- Sample Metadata CSV (`4000` rows): [stage4_samples.csv](file:///E:/Muaalem_Tajweed_Dataset/metadata/stage4_samples.csv)
- Matched-Pair Metadata CSV (`2000` rows): [stage4_pairs.csv](file:///E:/Muaalem_Tajweed_Dataset/metadata/stage4_pairs.csv)
- Dataset Summary JSON: [stage4_dataset_summary.json](file:///E:/Muaalem_Tajweed_Dataset/dataset_metadata/stage4_dataset_summary.json)
- Quality Validation Report: [stage4_validation_report.md](file:///E:/Muaalem_Tajweed_Dataset/reports/stage4_validation_report.md)
- Rejection Log (`15589` rejections): [stage4_rejections.csv](file:///E:/Muaalem_Tajweed_Dataset/stage4_dataset/rejected_samples/stage4_rejections.csv)
- Paginated Listening Dashboard: [stage4_listening_dashboard.html](file:///E:/Muaalem_Tajweed_Dataset/reports/stage4_listening_dashboard.html)
- Execution Log: [run_stage4_generation.log](file:///E:/Muaalem_Tajweed_Dataset/logs/run_stage4_generation.log)

---

## 1. Actual Generated Counts vs. Targets

| Metric | Actual Generated | Target | Notes |
|---|---:|---:|---|
| Matched Pairs | **2000** | 2000 | Completion: **100.0%** (Remaining: `0`) |
| Total Audio Samples | **4000** | 4000 | `16,000 Hz`, mono, `PCM_16` WAV |
| Correct Samples (`Izhar_Shafawi`) | **2000** | 2000 | 100% cross-Ayah same-moshaf Izhar donor splice |
| Incorrect Samples (`Inappropriate_Meem_Concealment_Nasalization`) | **2000** | 2000 | 100% cross-Ayah same-moshaf nasal concealment splice |
| Unique Reciters / Unique Moshafs | **20 / 24** | 20 / 24 | Pure `meem_mokhfah = "ikhfaa"` pool |
| Unique Source Ayahs / Unique Donors | **1067 / 4000** | — | Zero duplicate `(moshaf_id, source_ayah)` or reused donors |
| Cross-Split Ayah Leakage | **0** | 0 | Deterministic Ayah-grouped 80 / 10 / 10 split |
| Network Transfer (HF Range Reads) | **15863.53 MB** | — | Elapsed GPU+IO runtime: **13606.4 s** |

---

## 2. Sample-Level Distribution (20% Word / 60% Phrase / 20% Ayah)

| Sample Type | Generated Pairs | Generated Samples | Target Pairs | Actual Share |
| --- | --- | --- | --- | --- |
| `word_level` | 400 | 800 | 400 | 20.00% |
| `phrase_level` | 1200 | 2400 | 1200 | 60.00% |
| `ayah_level` | 400 | 800 | 400 | 20.00% |

---

## 3. Leakage-Free Split Distribution (Grouped by `source_ayah`)

| Split | Pairs | Samples | Pair Share | Unique Source Ayahs |
| --- | --- | --- | --- | --- |
| `train` | 1620 | 3240 | 81.00% | 856 |
| `val` | 200 | 400 | 10.00% | 111 |
| `test` | 180 | 360 | 9.00% | 100 |

---

## 4. Moshaf & Reciter Diversity (24 Moshafs / 20 Reciters)

| Moshaf | Reciter | Speed | Pairs | Samples | Word | Phrase | Ayah | Unique Ayahs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0.0` | Mahmoud Khalil Al-Husari | `murattal` | 83 | 166 | 17 | 49 | 17 | 83 |
| `0.1` | Mahmoud Khalil Al-Husari | `above_murattal` | 53 | 106 | 11 | 31 | 11 | 53 |
| `0.2` | Mahmoud Khalil Al-Husari | `mujawad` | 9 | 18 | 2 | 5 | 2 | 9 |
| `0.3` | Mahmoud Khalil Al-Husari | `above_murattal` | 55 | 110 | 11 | 33 | 11 | 55 |
| `1.0` | Mohammed Sidiq Al-Minshawi | `murattal` | 150 | 300 | 30 | 90 | 30 | 150 |
| `11.0` | Abdel Rashid Soufi | `murattal` | 106 | 212 | 21 | 64 | 21 | 106 |
| `12.0` | Mohammed Ayoub | `murattal` | 99 | 198 | 19 | 61 | 19 | 99 |
| `13.0` | Ibrahim Al-Akhdar | `murattal` | 114 | 228 | 23 | 68 | 23 | 114 |
| `19.0` | Mishary Rashid Al-Fasi | `murattal` | 130 | 260 | 26 | 78 | 26 | 130 |
| `2.0` | Abdul Basit Abdus Samad | `mujawad` | 6 | 12 | 1 | 4 | 1 | 6 |
| `2.1` | Abdul Basit Abdus Samad | `murattal` | 140 | 280 | 28 | 84 | 28 | 140 |
| `22.0` | Ahmed Khalil Shaheen | `murattal` | 23 | 46 | 5 | 13 | 5 | 23 |
| `24.0` | Khalifa A-Tunaiji | `murattal` | 180 | 360 | 35 | 108 | 37 | 180 |
| `25.0` | Yasser Slama | `hadr` | 61 | 122 | 12 | 37 | 12 | 61 |
| `27.0` | Ahmed Al-Rozayky | `murattal` | 110 | 220 | 22 | 66 | 22 | 110 |
| `28.0` | Ahmed Mohammed Slamah | `murattal` | 8 | 16 | 2 | 4 | 2 | 8 |
| `29.0` | Ahmed Neanea | `murattal` | 10 | 20 | 2 | 6 | 2 | 10 |
| `3.0` | Mahmoud Ali Al-Banna | `murattal` | 96 | 192 | 19 | 58 | 19 | 96 |
| `30.0` | Ali Haggag Al-Swisie | `murattal` | 11 | 22 | 2 | 6 | 3 | 11 |
| `4.0` | Mustafa Ismail | `murattal` | 66 | 132 | 14 | 39 | 13 | 66 |
| `5.0` | Ahmed Mohamed Amer | `murattal` | 122 | 244 | 24 | 74 | 24 | 122 |
| `7.0` | Ahmed Issa Al-Ma'srawi | `murattal` | 87 | 174 | 18 | 52 | 17 | 87 |
| `8.0` | Ali Al-Hudhaify | `murattal` | 164 | 328 | 33 | 99 | 32 | 164 |
| `9.0` | Mahmoud Abdel-Hakam | `murattal` | 117 | 234 | 23 | 71 | 23 | 117 |

---

## 5. Phonetic Context Coverage (Preceding Vowel & Following Letter)

### Preceding Vowel (`prev_vowel` — Exact `donor_prev2_ph == target_prev2_ph`)
| Preceding Vowel | Pairs |
| --- | --- |
| `damma` | 1814 |
| `kasra` | 183 |
| `fatha` | 3 |

### Top 15 Following Consonant Letters (`next_letter`)
| Following Letter | Pairs |
| --- | --- |
| `ف` | 371 |
| `و` | 357 |
| `ل` | 174 |
| `ي` | 161 |
| `أ` | 130 |
| `ع` | 124 |
| `ت` | 118 |
| `إ` | 114 |
| `ك` | 56 |
| `ق` | 55 |
| `ر` | 49 |
| `س` | 35 |
| `ح` | 32 |
| `خ` | 26 |
| `ص` | 26 |

---

## 6. Checkpoints & How to Resume
- **Checkpoint Files:** `stage4_dataset/checkpoints/stage4_state.json`, `accepted_samples.jsonl`, `accepted_pairs.jsonl`, `rejections.jsonl`, `clean_occurrences.parquet`.
- **Stage 3 Immutability:** Zero prototype audio WAVs, CSVs, evaluations, or `D:\quran-muaalem` files were altered.
- **Exact Resume / Rebuild Commands:**
```bash
python E:\Muaalem_Tajweed_Dataset\scripts\run_stage4_generation.py --resume --target-pairs 2000 --batch-checkpoint-every 25
python E:\Muaalem_Tajweed_Dataset\scripts\build_stage4_reports.py
```
