# Stage 3 V2 — Full Muaalem Evaluation Report

> [!IMPORTANT]
> **Evaluation Scope & Ground-Truth Separation:** This report documents **model recognition outputs** from the unmodified `obadx/muaalem-model-v3_2` pipeline across the 20 Stage 3 V2 prototype samples (10 matched pairs). Muaalem predictions are treated strictly as **diagnostic model signals**, not human-confirmed Tajweed ground truth. Stage 4 (`4,000` samples) remains **blocked** pending manual listening review and explicit user approval.

## Related Deliverables
- Evaluation Script: [evaluate_stage3_v2_muaalem.py](file:///E:/Muaalem_Tajweed_Dataset/scripts/evaluate_stage3_v2_muaalem.py)
- Sample-Level Evaluation CSV (20 rows, 41 columns): [stage3_v2_muaalem_evaluation.csv](file:///E:/Muaalem_Tajweed_Dataset/metadata/stage3_v2_muaalem_evaluation.csv)
- Lossless Full Outputs JSON: [stage3_v2_muaalem_full_outputs.json](file:///E:/Muaalem_Tajweed_Dataset/metadata/stage3_v2_muaalem_full_outputs.json)
- Side-by-Side Comparison Dashboard: [stage3_v2_muaalem_dashboard.html](file:///E:/Muaalem_Tajweed_Dataset/reports/stage3_v2_muaalem_dashboard.html)
- Evaluation Log: [evaluate_stage3_v2_muaalem.log](file:///E:/Muaalem_Tajweed_Dataset/logs/evaluate_stage3_v2_muaalem.log)
- Frozen Prototype Metadata & Review Reports: [prototype_samples.csv](file:///E:/Muaalem_Tajweed_Dataset/metadata/prototype_samples.csv), [prototype_validation_report.md](file:///E:/Muaalem_Tajweed_Dataset/reports/prototype_validation_report.md), [prototype_listening_review.html](file:///E:/Muaalem_Tajweed_Dataset/reports/prototype_listening_review.html)

---

## 1. Execution Summary

- **Repository & Model:** Unmodified `D:\quran-muaalem` (`Muaalem`, `obadx/muaalem-model-v3_2` loaded from local Hugging Face cache snapshot `D:\.cache\huggingface\hub\models--obadx--muaalem-model-v3_2\snapshots\01a1ef9fbe40d144ef845101e89ff924aed3fef5`).
- **Runtime Settings:** `device="cuda"`, `dtype=torch.bfloat16`, standard `16,000 Hz` mono waveform loading via `librosa.core.load(..., sr=16000, mono=True)`, and standard phonetic script input via `quran_transcript.quran_phonetizer(..., remove_spaces=True)`.
- **Batching & Parity:** Executed in 10 matched-pair batches (`[Correct, Incorrect]` per batch), completing all 20 inferences in **`6.43 s`** (`batch` times `50.56 ms` to `470.30 ms`). Single-sample vs. batched parity check on `pair_01_0_0_correct` confirmed an **exact match** with single-sample inference.
- **Inference Completion:**
  - Total samples evaluated: **`20`** (`10` Correct + `10` Incorrect across `10` matched pairs)
  - Successful inferences: **`20 / 20` (100.0%)**
  - Failed inferences: **`0`**
- **Decoder Warnings (`18 / 20` samples):** `18` samples (all pairs except `pair_08_12_0`) emitted `INFO` log messages from `multilevel_greedy_decode` in `decode.py` of the form:
  `Sequence: `<idx>` has mismatch Level: <attribute>` (warning counts per sample: `1` in `pair_04_1_0`, `2` in `pair_06_8_0`, `3` in `pair_02_0_0`, `4` in `pair_01_0_0` and `pair_05_8_0`, `10` in `pair_09_19_0` and `pair_10_19_0`, `11` in `pair_03_1_0`, `13` in `pair_07_12_0`).
  These occur when a predicted CTC Sifa-level sequence length differs from `len(chunked_phonemes_batch)` (`<= ref_len`). When `decode.py` enters that alignment branch (line 525), two upstream behaviors appear directly in the captured outputs and are preserved faithfully without altering Muaalem:
  1. Some Sifa attributes report integer token/class IDs (`1.0`, `2.0`, `3.0`) in `.prob` instead of posterior probabilities.
  2. When a Sifa head omits an aligned step (observed in `pair_10_19_0_incorrect`), `[PAD]` (`prob=0.0`, `idx=0`) is emitted on the affected attribute (`hams_or_jahr`, `shidda_or_rakhawa`, `ghonna`).

---

## 2. Quantitative Model Recognition Results

Because `obadx/muaalem-model-v3_2` is trained on canonical Tajweed recordings (where `'۾'` only appears before `'ب'` and concealed `'ں'` appears in Ikhfa Haqiqi), evaluating synthetic Ikhfa Shafawi errors in non-`'ب'` contexts exposes both acoustic sensitivity and sequence-prior bias:

### 2.1 Sample-Level Recognition Breakdown

| Metric / Recognition Class | Correct (`n = 10`) | Incorrect (`n = 10`) | Interpretation |
| :--- | :---: | :---: | :--- |
| **`izhar_consistent`** (`'م'`, `maghnoon`, `between`) | **`10 / 10` (100.0%)** | **`0 / 10` (0.0%)** | Zero false Izhar collapses on Incorrect; clean 100% Izhar recognition on Correct |
| **`ikhfa_explicit`** (`'۾۾۾'`, `maghnoon`, `rikhw`) | `0 / 10` (0.0%) | **`1 / 10` (10.0%)** | Strict explicit Ikhfa Shafawi (`pair_04_1_0` only) |
| **`concealed_nasal_ikhfa_haqiqi_shift`** (`'ںںں'`, `maghnoon`, `rikhw`) | `0 / 10` (0.0%) | **`3 / 10` (30.0%)** | Model detects concealed nasal (`rikhw` + `maghnoon`) but spells it as Noon Ikhfa (`pair_02`, `pair_07`, `pair_09`) |
| **`prolonged_nasal_shift`** (`'مم'` / `'ممم'`, `maghnoon`, `between`) | `0 / 10` (0.0%) | **`3 / 10` (30.0%)** | Model detects prolonged nasal ghunnah on Meem without switching manner to `rikhw` (`pair_01`, `pair_06`, `pair_08`) |
| **`ambiguous_or_other`** | `0 / 10` (0.0%) | **`3 / 10` (30.0%)** | Assimilation / adjacent-vowel drop / Sifa `[PAD]` (`pair_03`, `pair_05`, `pair_10`) |
| **Broad Non-Izhar Nasal Shift** (`ikhfa_explicit` + `ںںں` + prolonged `'مم'`) | — | **`7 / 10` (70.0%)** | Clear acoustic sensitivity to the spliced Ikhfa ghunnah |
| **Strict Expected Match** (`Correct=izhar_consistent`, `Incorrect=ikhfa_explicit`) | **`10 / 10` (100.0%)** | **`1 / 10` (10.0%)** | Strict label agreement before fine-tuning |
| **Mean Phoneme CER** | **`0.0387`** | **`0.0936`** | Higher Incorrect CER reflects intentional deviation from canonical `'م'` reference |
| **Mean Phoneme Token Prob** | `0.9397` | `0.9337` | Comparable overall acoustic confidence across both classes |

### 2.2 Pairwise Discrimination Breakdown (`n = 10` Pairs)

| Pairwise Discrimination Class | Count | Share | Pairs |
| :--- | :---: | :---: | :--- |
| **`explicit_ikhfa_discrimination`** | `1` | **10.0%** | `pair_04_1_0` |
| **`non_izhar_nasal_shift_discrimination`** | `6` | **60.0%** | `pair_01_0_0`, `pair_02_0_0`, `pair_06_8_0`, `pair_07_12_0`, `pair_08_12_0`, `pair_09_19_0` |
| **`ambiguous_divergence`** | `3` | **30.0%** | `pair_03_1_0`, `pair_05_8_0`, `pair_10_19_0` |
| **`no_discrimination_identical_izhar`** | `0` | **0.0%** | — |
| **`contradictory_or_failed`** | `0` | **0.0%** | — |
| **Any Target-Level Output Divergence (`pair_outputs_differ_at_target`)** | **`10`** | **100.0%** | All 10 matched pairs |

---

## 3. Complete 10-Pair Side-by-Side Comparison

| Pair ID | Level | Reader / Ayah | Target & Next | Correct Target (`pred` / junction / `ghonna` / `shidda`) | Incorrect Target (`pred` / junction / `ghonna` / `shidda`) | Correct CER / Incorrect CER | Warnings (Batch) | Pairwise Class |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| `pair_01_0_0` | `word_level` | Al-Husari (`23:60`) | `وَّقُلُوبُهُمْ وَجِلَةٌ` (`و`) | `م` / `هُموَ` / `maghnoon` (1.0) / `between` (1.0) | `مم` / `هُمموَ` / `maghnoon` (0.715) / `between` (0.570) | `0.0345` / `0.0690` | `4` | `non_izhar_nasal_shift_discrimination` |
| `pair_02_0_0` | `phrase_level` | Al-Husari (`24:12`) | `بِأَنفُسِهِمْ خَيْرًۭا` (`خ`) | `م` / `هِمخَ` / `maghnoon` (1.0) / `between` (2.0*) | `ںںں` / `هِںںںخَ` / `maghnoon` (0.996) / `rikhw` (3.0*) | `0.0189` / `0.0755` | `3` | `non_izhar_nasal_shift_discrimination` |
| `pair_03_1_0` | `phrase_level` | Al-Minshawi (`7:85`) | `أَشْيَآءَهُمْ وَلَا` (`و`) | `م` / `هُموَ` / `maghnoon` (1.0) / `between` (1.0) | `<merged:وووَ>` / `هُوووَ` / `not_maghnoon` (1.0) / `rikhw` (0.996) | `0.1053` / `0.1579` | `11` | `ambiguous_divergence` |
| `pair_04_1_0` | `ayah_level` | Al-Minshawi (`23:61`) | `وَهُمْ لَهَا` (`ل`) | `م` / `هُملَ` / `maghnoon` (1.0) / `between` (1.0) | `۾۾۾` / `هُ۾۾۾لَ` / `maghnoon` (1.0) / `rikhw` (1.0) | `0.0000` / `0.0500` | `1` | `explicit_ikhfa_discrimination` |
| `pair_05_8_0` | `word_level` | Al-Hudhaify (`23:73`) | `لَتَدْعُوهُمْ إِلَىٰ` (`إ`) | `م` / `هُمءِ` / `maghnoon` (0.938) / `between` (0.891) | `ننِ` / `هُننِ` / `maghnoon` (0.570) / `between` (0.486) | `0.0526` / `0.2105` | `4` | `ambiguous_divergence` |
| `pair_06_8_0` | `phrase_level` | Al-Hudhaify (`23:59`) | `بِرَبِّهِمْ لَا` (`ل`) | `م` / `هِملَ` / `maghnoon` (1.0) / `between` (1.0) | `مم` / `هِمملَ` / `maghnoon` (0.957) / `between` (0.467) | `0.0238` / `0.0476` | `2` | `non_izhar_nasal_shift_discrimination` |
| `pair_07_12_0` | `phrase_level` | M. Ayoub (`10:10`) | `دَعْوَىٰهُمْ فِيهَا` (`ف`) | `م` / `هُمفِ` / `maghnoon` (1.0) / `between` (2.0*) | `ںںں` / `هُںںںفِ` / `maghnoon` (1.0) / `rikhw` (3.0*) | `0.0476` / `0.1190` | `13` | `non_izhar_nasal_shift_discrimination` |
| `pair_08_12_0` | `ayah_level` | M. Ayoub (`10:46`) | `نَعِدُهُمْ أَوْ` (`أ`) | `م` / `هُمءَ` / `maghnoon` (1.0) / `between` (1.0) | `ممم` / `هُمممءَ` / `maghnoon` (0.980) / `between` (0.961) | `0.0000` / `0.0152` | `0` | `non_izhar_nasal_shift_discrimination` |
| `pair_09_19_0` | `phrase_level` | Al-Fasi (`21:40`) | `فَتَبْهَتُهُمْ فَلَا` (`ف`) | `م` / `هُمفَ` / `maghnoon` (1.0) / `between` (2.0*) | `ںںں` / `هُںںںفَ` / `maghnoon` (1.0) / `rikhw` (1.0) | `0.0678` / `0.1186` | `10` | `non_izhar_nasal_shift_discrimination` |
| `pair_10_19_0` | `phrase_level` | Al-Fasi (`23:75`) | `طُغْيَـٰنِهِمْ يَعْمَهُونَ` (`ي`) | `م` / `هِميَ` / `maghnoon` (1.0) / `between` (1.0) | `مم` / `هِممي` / `[PAD]` (0.0) / `[PAD]` (0.0) | `0.0364` / `0.0727` | `10` | `ambiguous_divergence` |

*\* Integer values `2.0`/`3.0` on `.prob` occur under `decode.py` line 525 when a Sifa level sequence has a length mismatch log.*

---

## 4. Disagreements, Ambiguities & Error Analysis

On **10/10** Correct samples, Muaalem agrees strictly with expected Izhar (`'م'`, `maghnoon`, `between`). Disagreements under strict Ikhfa Shafawi (`'۾'`) labeling occur on **9/10 Incorrect samples**, clustering cleanly into three interpretable failure modes:

### 4.1 Concealed Nasal Mapped to Ikhfa Haqiqi `'ںںں'` (`3 / 10` pairs: `pair_02`, `pair_07`, `pair_09`)
- **Observed Behavior:** Muaalem replaces `'م'` with 3-frame concealed nasal `'ںںں'` (`ghonna=maghnoon` at `0.99609–1.0`, `shidda_or_rakhawa=rikhw`) in `بِأَنفُسِهِمْ خَيْرًۭا` (`'خ'`), `دَعْوَىٰهُمْ فِيهَا` (`'ف'`), and `فَتَبْهَتُهُمْ فَلَا` (`'ف'`).
- **Diagnostic Significance:** Acoustically, Muaalem recognizes a genuine sustained concealed nasal ghunnah (`rikhw` + `maghnoon`, 3 frames long — identical in articulatory Sifat to `'۾۾۾'`). However, because the following consonant (`خ` or `ف`) triggers **Ikhfa Haqiqi** rather than **Ikhfa Shafawi** in canonical orthography, the decoder selects `'ںںں'`.
- Notably, on `pair_02_0_0_incorrect` (`next_letter=خ`), Muaalem even assigns `tafkheem_or_taqeeq = mofakham` (`prob=0.82227`) on `'ںںں'` vs `moraqaq` on Correct `'م'`, hallucinating heavy Noon-Ikhfa rules before `'خ'` rather than labial Meem behavior.

### 4.2 Prolonged Nasal Shift `'مم'` / `'ممم'` Without `rikhw` (`3 / 10` pairs: `pair_01`, `pair_06`, `pair_08`)
- **Observed Behavior:** Muaalem extends the single Izhar `'م'` into `'مم'` (`pair_01` before `'و'`, `pair_06` before `'ل'`) or `'ممم'` (`pair_08` before `'أ'`), preserving `maghnoon` (`0.71484` to `0.98047`) while keeping `shidda_or_rakhawa=between` (`0.4668` to `0.96094`).
- **Diagnostic Significance:** Muaalem clearly detects added nasal duration vs. Correct `'م'`, though in `pair_01` and `pair_06` `shidda_or_rakhawa` confidence drops sharply (`between` at `0.57031` and `0.4668` vs `1.0` on Correct), showing frame-level competition between `between` and `rikhw` before a non-`'ب'` consonant (`'و'`, `'ل'`, `'أ'`).

### 4.3 Ambiguous / Destructive Deviations (`3 / 10` pairs: `pair_03`, `pair_05`, `pair_10`)
These three pairs deviate in ways that could indicate either model confusion on out-of-distribution crops or genuine acoustic/intelligibility issues requiring careful human listening:
1. **`pair_03_1_0_incorrect` (`أَشْيَآءَهُمْ وَلَا`, Phrase, Al-Minshawi, next `'و'`):**
   - Muaalem **deletes `'م'`** and merges the junction into `هُوووَ` (`target_pred_phoneme=<merged:وووَ>`, `ghonna=not_maghnoon`, `shidda=rikhw`). Also notice the crop omits initial syllables (`CER=0.1053` on Correct due to `ننننَااسَ` -> `نننَااسَ` and trailing `ُۥۥ` dropped -> `11` decoder warnings). Needs priority human listening to confirm whether the spliced nasal + crossfade sounds like a clean Ikhfa ghunnah or blends passively into the `'و'` glide.
2. **`pair_05_8_0_incorrect` (`لَتَدْعُوهُمْ إِلَىٰ`, Word, Al-Hudhaify, next `'إ'`):**
   - Muaalem substitutes `هُمءِ` -> `هُننِ`, absorbing `'ءِ'` (`phoneme_cer=0.2105`, `mean_prob` drops from `0.8627` to `0.82689`, `ghonna=maghnoon` at `0.57031`, `shidda=between` at `0.48633`). Additionally, both Correct and Incorrect show a leading `َ` insertion in `pred_phonemes` (`ref=لَتَدڇعُۥۥهُمءِلَاا` vs `pred_correct=َلَتَدڇعُۥۥهُمءِلَاا`). Needs priority human listening to check glottal stop `'ءِ'` clarity after the crossfade into `'إِلَىٰ'`.
3. **`pair_10_19_0_incorrect` (`طُغْيَـٰنِهِمْ يَعْمَهُونَ`, Phrase, Al-Fasi, next `'ي'`):**
   - On the phoneme head, Muaalem lengthens `'م'` -> `'مم'` (`هِممي`), dropping the short `'َ'` after `'ي'`. Crucially, this shift together with trailing madd shortening (`ُۥۥۥۥن` -> `ُۥۥن` in both Correct & Incorrect, `10` warnings) caused `multilevel_greedy_decode` (`decode.py` line 525) to emit **`[PAD]` (`prob=0.0`, `idx=0`)** on `ghonna`, `shidda_or_rakhawa`, and `hams_or_jahr` at the target group, making Sifat classification indeterminate.

### 4.4 Minor Baseline Reference Observations (Non-Target)
- **`pair_01_0_0_correct` Prefix Difference:** `ref_phonemes` starts `ءَااتَووَقُلُ...` whereas `pred_phonemes` starts `ءَااتووَقُلُ...` (`CER=0.0345`), reflecting an initial boundary vowel difference far upstream of target `هُموَ`.
- **Crop-Boundary Suffix Truncations & Shortening:** Phrases (`pair_03`, `pair_07`, `pair_09`, `pair_10`) show right-edge vowel/madd/consonant drops or madd shortening in Muaalem's phoneme predictions in both Correct and Incorrect clips (e.g., `تُفسِدُۥۥ` -> `تُفسِد` in `pair_03`; `هُمممَ` -> `هُممم` in `pair_07`; `يَستَطِۦۦعُۥۥنَ` -> `يَستَطِۦۦعُ` / `عُم` in `pair_09`; `يَعمَهُۥۥۥۥن` -> `يَعمَهُۥۥن` in `pair_10`), which drives `decode.py` length-mismatch logs (`10`–`13` warnings). Whole-ayah crops (`pair_04` with `1` warning, `pair_08` with `0` warnings) avoid this boundary effect cleanly.

---

## 5. Readiness Assessment for Next Stage

- **Pipeline & Diagnostic Readiness (`PASS` as a diagnostic benchmark):**
  - `20 / 20` clips ran through unmodified `Muaalem` without runtime errors.
  - `10 / 10` Correct samples match canonical Izhar (`'م'`), validating that the sham-edit pipeline preserves natural Tajweed recognition without introducing CTC artifacts.
  - `10 / 10` Incorrect samples diverge from Correct at the target junction (`0 / 10` missed as identical Izhar), while explicit `'۾۾۾'` recognition sits at only **`1 / 10` (10%)** — directly corroborating the hypothesis that pre-trained Muaalem suffers from context-driven prior bias when Ikhfa Shafawi occurs outside a following `'ب'`, making this synthetic contrast set directly valuable for future fine-tuning and evaluation once human-verified.
- **Stage 4 Readiness (`BLOCKED` pending human listening & boundary review):**
  1. **Human Tajweed Verification Required First:** Priority manual review on **`pair_03_1_0`** (potential `'و'` glide absorption), **`pair_05_8_0`** (following glottal stop `'إ'` onset), **`pair_10_19_0`** (drop of `'َ'` on `'يَ'`), **`pair_01_0_0`**, and **`pair_08_12_0`**, plus spot-checking the remaining 5 pairs (`pair_02`, `pair_04`, `pair_06`, `pair_07`, `pair_09`) using [stage3_v2_comparisons.zip](file:///E:/Muaalem_Tajweed_Dataset/manual_review/stage3_v2_comparisons.zip) and [stage3_v2_muaalem_dashboard.html](file:///E:/Muaalem_Tajweed_Dataset/reports/stage3_v2_muaalem_dashboard.html).
  2. **Stage 4 Crop-Margin Consideration:** Phrase-level right-edge truncations generated most `decode.py` length-mismatch warnings (`10`–`13` warnings in `pair_03`, `pair_07`, `pair_09`, `pair_10`). Giving phrase/word crops slightly cleaner right-hand word/pause boundaries can be reviewed after human listening feedback before scaling to Stage 4.

---

## 6. Immutability Confirmation

- **Audio Files & Stage 3 V2 Metadata:** Unmodified. Post-evaluation verification confirmed **`0` SHA-256 checksum differences** across all `46` Stage 3 V2 files (all 20 synthetic WAVs, 20 comparison/orig_crop WAVs, ZIP archive, `prototype_samples.csv`, and existing reports/metadata).
- **Muaalem Repository (`D:\quran-muaalem`):** Unmodified. Zero edits to model architecture, weights, tokenizer, or inference code, and zero fine-tuning performed.
