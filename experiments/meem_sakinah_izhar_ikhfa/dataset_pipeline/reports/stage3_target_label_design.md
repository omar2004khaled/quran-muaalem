# Stage 3 — Training Target & Label Design Investigation

> [!IMPORTANT]
> **Investigation Only — Honest Task Definition:**
> - **Correct:** Meem Sakinah pronounced with Izhar Shafawi (`actual_pronunciation_class = "Izhar_Shafawi"`).
> - **Incorrect:** Deliberate inappropriate concealment/nasalization of Meem where Izhar is required (`actual_pronunciation_class = "Inappropriate_Meem_Concealment_Nasalization"`, acoustic donors from `ikhfaa`-mode Ikhfa Shafawi).
> - Synthetic Incorrect samples before non-`'ب'` consonants are **never** labeled as canonical Ikhfa Shafawi (`donor_source_rule` records only the source acoustic donor rule).

## Related Audited Artifacts
- [stage4_samples.csv](file:///E:/Muaalem_Tajweed_Dataset/metadata/stage4_samples.csv) (`4,000` rows, `122` columns)
- [stage4_pairs.csv](file:///E:/Muaalem_Tajweed_Dataset/metadata/stage4_pairs.csv) (`2,000` rows, `52` columns)
- [stage4_dataset_summary.json](file:///E:/Muaalem_Tajweed_Dataset/dataset_metadata/stage4_dataset_summary.json)
- [stage4_validation_report.md](file:///E:/Muaalem_Tajweed_Dataset/reports/stage4_validation_report.md)
- [multi_level_tokenizer.py](file:///D:/quran-muaalem/src/quran_muaalem/modeling/multi_level_tokenizer.py)

---

## 1. Audit of Stage 4 Metadata & The Shared-Token Trap (VERIFIED FACTS)

Inspecting all `4,000` rows of [stage4_samples.csv](file:///E:/Muaalem_Tajweed_Dataset/metadata/stage4_samples.csv) confirms exact metadata consistency and reveals a critical training-target trap:

1. **Class & Rule Column Structure:**
   - `label`: `Correct` (`2,000`) vs. `Incorrect` (`2,000`).
   - `target_rule`: **`"Izhar_Shafawi"` for all `4,000` rows** (the orthographic rule required by the surrounding Quranic text).
   - `actual_pronunciation_class`: `"Izhar_Shafawi"` (`2,000`) vs. `"Inappropriate_Meem_Concealment_Nasalization"` (`2,000`).
   - `donor_source_rule`: `"izhar_shafawi_cross_ayah"` (`2,000`) vs. `"ikhfa_shafawi_before_baa"` (`2,000`).
2. **The Shared `crop_phonemes` Trap (VERIFIED FACT):**
   - For **EVERY** matched pair (`2,000 / 2,000`), `crop_phonemes` and `meem_char_offset_in_crop` are **identical** across `Correct` and `Incorrect`, and `crop_phonemes[meem_char_offset_in_crop]` is always canonical Izhar **`'م'`** (`id=24`).
   - **Consequence:** Training naively on `crop_phonemes` would ask the model to emit the exact same target `'م'` + `between` for both Correct Izhar and Incorrect concealed Meem — destroying the signal that Stage 4 was built to teach!

---

## 2. Recommended Two-Layer Target Design (PROPOSED APPROACH)

To avoid corrupting either Muaalem's phonetic representation or the Tajweed rule semantics, we separate **Acoustic Realization Supervision** (inside CTC loss) from **Tajweed Rule Diagnosis** (at inference/evaluation):

### Layer 1 — Acoustic Realization Targets (Used in CTC Loss During Training)

Because Stage 4 Incorrect donors are sourced 100% from verified `ikhfaa`-mode `'۾۾۾'` (`rikhw`, `maghnoon`) recordings (`donor_orig_p_ikhfa_max >= 0.90`, `nasal_ratio_inserted >= 0.72`, duration `320.2–659.x ms`), the audio actually contains concealed labial Meem realization:

| Training Head | `Correct` Target (at `meem_char_offset_in_crop`) | `Incorrect` Target (at `meem_char_offset_in_crop`) | Surrounding Context (`prefix` & `suffix`) |
|---|---|---|---|
| **`phonemes`** (`w = 0.4000`) | Keep **`'م'`** (`id = 24`, length `1`) | Replace **`'م'`** → **`'۾۾۾'`** (`3× id = 40`) | Identical `crop_phonemes` prefix & suffix |
| **`shidda_or_rakhawa`** (`w = 0.0605`) | **`between`** (`'[بين الشدة والرخاوة]'`, `id = 2`) | Flip ONLY that chunk → **`rikhw`** (`'[رخو]'`, `id = 3`) | Identical Sifat chunks |
| **`ghonna`** (`w = 0.059875`) | **`maghnoon`** (`'[مغن]'`, `id = 1`) | **`maghnoon`** (`'[مغن]'`, `id = 1`) — **unchanged** | Identical Sifat chunks |
| **Other 8 Sifat heads** (`w = 0.479625`) | `jahr`, `moraqaq`, `monfateh`, `no_safeer`, `not_moqalqal`, `not_mokarar`, `not_motafashie`, `not_mostateel` | **Exact same canonical Meem Sifat values** | Identical Sifat chunks |

**Why `'۾۾۾'` + `rikhw` (and not a new token or `'ممم'`)?**
1. `'۾'` (`id=40`) is **already in Muaalem's pretrained 43-token `phonemes` vocabulary** and means *concealed labial nasal Meem* across all `ikhfaa`-mode training data (`obadx/muaalem-annotated-v3`). Even before fine-tuning, `obadx/muaalem-model-v3_2` already outputs `'۾۾۾'` + `rikhw` on `8.80%` (`176 / 2,000`) of Stage 4 Incorrect samples (`pair_04_1_0` at prob `1.0`).
2. Replacing 1 chunk (`['م']`) with 1 chunk (`['۾۾۾']`) preserves the exact Sifat sequence length (`len(chunks)` unchanged) and keeps all 10 Sifat heads synchronized via `chunck_phonemes`.
3. Every non-target chunk (`prefix` and `suffix`) has bitwise-identical PCM-16 audio (`max_abs_diff = 0`) AND identical phoneme/Sifat targets across the pair, giving the optimizer clean contrastive credit assignment strictly at the target Meem frames!

### Layer 2 — Tajweed Rule Diagnostic Layer (Inference / Evaluation — Preserves Honest Labeling)

At evaluation/application time, we compare Muaalem's **predicted acoustic sequence** against `quran_phonetizer(uthmani_text)` **canonical expected sequence** (`target_rule`):
- Canonical context requires Izhar Shafawi (`ref == 'م'` before non-`'ب'`/`'م'`), model predicts **`'م'` + `between`** → **Correct (`Izhar_Shafawi`)**.
- Canonical context requires Izhar Shafawi (`ref == 'م'` before non-`'ب'`/`'م'`), model predicts **`'۾۾۾'` + `rikhw`** *(or elongated/substituted nasal `'مم'`, `'ممم'`, `'ںںں'`)* → **Incorrect (`Inappropriate_Meem_Concealment_Nasalization`)** — flagged as an inappropriate concealment/ghunnah error where Izhar is required, **never mislabeled as canonical Ikhfa Shafawi**.
- Canonical context requires Ikhfa Shafawi (`ref == '۾۾۾'` before `'ب'`), model predicts **`'۾۾۾'` + `rikhw`** → **Correct (`Canonical_Ikhfa_Shafawi`)** *(explicitly protected by Golden Replay)*.

### Worked Examples Directly From Stage 4 Pairs (VERIFIED FORMATS)

1. **`pair_0002_0_0` (`word_level`, `23:60`, `أَنَّهُمْ إِلَىٰ`, offset `9`, `prev2='هُ'`, `next='إ'`):**
   - **Correct Audio (`2.1727 s`):**
     - `phonemes`: `'ءَننننَهُمءِلَاا'` (`chunks` = `['ءَ','ننننَ','هُ','م','ءِ','لَ','اا']`, `len=7`)
     - `shidda` slot `[3]`: `[بين الشدة والرخاوة]` (`id=2`)
   - **Incorrect Audio (`2.5343 s`):**
     - `phonemes`: `'ءَننننَهُ۾۾۾ءِلَاا'` (`chunks` = `['ءَ','ننننَ','هُ','۾۾۾','ءِ','لَ','اا']`, `len=7`)
     - `shidda` slot `[3]`: `[رخو]` (`id=3`)
2. **`pair_0001_0_0` (`phrase_level`, `5:41`, offset `26`, `next='و'`):**
   - **Correct (`6.8768 s`):** `...بِءَفوَااهِهِموَلَمتُءمِ...` → target chunk `'م'` (`between`)
   - **Incorrect (`7.2432 s`):** `...بِءَفوَااهِهِ۾۾۾وَلَمتُءمِ...` → target chunk `'۾۾۾'` (`rikhw`)
   - *Note non-target Meem localization:* Look at `'لَمتُءمِ'` (`'م'` at offset `30`) and final `'قُلُۥۥبُهُم'` (`'م'` at offset `50`) in the very same phrase — both remain `'م'` (`between`), teaching the model per-occurrence localization!
3. **`pair_0003_0_0` (`ayah_level`, `23:52`, offset `67`, `next='ف'`):**
   - Contains **four `'م'` occurrences** (`ءُممممَتُ`, `كُم` [preserved Izhar!], `ءُممممَتَ`, `كُمفَتتَقُ` [target at offset `67`]). Only offset `67` flips `'م' → '۾۾۾'` (`rikhw`), while the earlier `كُم` stays `'م'` (`between`).

---

## 3. Target Feasibility & 11-Head Crop Sifat Reconstruction Audit (VERIFIED FACTS)

Running programmatic checks across **all `4,000` samples** of `stage4_samples.csv`:

| Feasibility / Consistency Check (N = 4,000) | Verified Result | Notes & Implications |
|---|---:|---|
| Target `crop_phonemes[meem_char_offset_in_crop] == 'م'` | **`4,000 / 4,000` (`100.0%`)** | Zero offset indexing errors |
| Standalone target chunk `['م']` in `chunck_phonemes(crop_phonemes)` | **`4,000 / 4,000` (`100.0%`)** | Zero attached harakah/shadda (`'مَ'`/`'مم'`) on target |
| Exact chunk parity: `len(chunks(Correct)) == len(chunks(Incorrect with '۾۾۾'))` | **`4,000 / 4,000` (`100.0%`)** | **Zero** chunk-count shifts across all 4,000 clips |
| CTC sequence-length feasibility (`logit_frames >= min_ctc_frames(target_ph)`) | **`4,000 / 4,000` (`100.0%`, 0 short)** | Minimum headroom = **`+17` logit frames** (`pair_0117_12_0_correct`, `1.1248 s`, `27` frames vs `10` min needed) |
| Inserted `'۾۾۾'` span vs `5` frames (`200 ms`, `'۾'` + blank + `'۾'` + blank + `'۾'`) | **Min Incorrect donor = `320.2 ms` (`~8` frames)** | Ample temporal budget for 3-token `'۾۾۾'` CTC alignment |
| Re-phonetize `uthmani_text` via `quran_phonetizer` → exact chunk-aligned Sifat slice of `crop_phonemes` | **`3,962 / 4,000` (`99.05%`) exact** (`0` mid-chunk splits) | `38 / 4,000` (`0.95%`, `19` pairs) did not match exact substring (`sifat` length vs `chunks` on full ayah was `0` mismatches) |

### Resolving the `38 / 4,000` (`0.95%`) Sifat Reconstruction Mismatches (VERIFIED FACT + FIX)

- **Why 38 samples (`19` pairs) failed naive `quran_phonetizer(uthmani_text)` substring matching:** Inspection showed segment-boundary wasl/waqf endings (e.g., `pair_0473_1_0` ends crop with `سَنَتَاا`, whereas isolated `quran_phonetizer` on `uthmani_text` stops with `سَنَه`) or corpus-specific `MoshafAttributes` flags (e.g., `pair_0013_0_0`: `ءَااسَفُۥۥنَااںںںتَقَمنَا` vs `ءَااسَفُۥۥنَںںںتَقَمنَا`).
- **VERIFIED EXACT FIX (Zero Audio Download Needed):** Each row of `stage4_samples.csv` already records `source_parquet_file`, `source_row_group_idx`, and `source_row_in_rg`. Every Parquet shard in `obadx/muaalem-annotated-v3` stores the exact authoritative `phonemes` and 11-field `sifat` columns (`0.036%` of shard size — `< 10 MB` metadata-only HTTP Range fetch via existing `hf_parquet_io.py`). Reading the authoritative `sifat` list for those parquet rows and slicing by chunk offset resolves **all `4,000 / 4,000` (`100.0%`)** 11-level target sequences before training.

---

## 4. Alternative Formulations Considered & Documented Nuance

### 4.1 Why Alternative Phoneme Targets Were Rejected (PROPOSED REASONING)

1. **Rejected — Target `'ممم'` (`between`) for Incorrect:** Collides directly with Idgham Shafawi (`'مممم'`) and Mushaddad Meem (`ثُمَّ` → `'ممم'`), loses the `rikhw` articulation distinction, and contradicts Stage 4's actual `ikhfaa`-mode acoustics (`11.00%` baseline behavior aside, donors have open/concealed bilabial realization).
2. **Rejected — Adding a 44th custom phoneme class (e.g., `'م_مخفاة'`):** Modifies `vocab.json` and `level_to_lm_head["phonemes"]` dimensions (violates checkpoint compatibility, breaks `quran_transcript.chunck_phonemes`, breaks `explain.py`, and throws away pretrained `'۾'` representations).
3. **Rejected — Keeping `'م'` and only flipping `shidda_or_rakhawa` (`between → rikhw`):** Fights the encoder/CTC coupling learned across 848 hours (`'م'`↔`between`, `'۾۾۾'`↔`rikhw`) and disables `diff_match_patch` phoneme-level error spans in `explain.py`.

### 4.2 Important Generalization Nuance for Closed-Lip Prolonged Errors (DOCUMENTED LIMITATION)

- All Stage 4 Incorrect donors use `meem_mokhfah = "ikhfaa"` (`'۾۾۾'`, `rikhw`). In real novice recitations, a student might occasionally produce a *closed-lip* prolonged ghunnah (`'ممم'`, `between`).
- Therefore, **at inference/evaluation time**, we track **two complementary decision rules**:
  1. **Strict target match:** Model predicts `'۾۾۾'` + `rikhw` where canonical Izhar `'م'` is expected.
  2. **Broad non-Izhar violation detection (`Layer 2` rule detector):** Any non-Izhar Meem realization where Izhar is expected (`'۾'`/`'۾۾۾'`, `rikhw` on `'م'`, `'مم'`/`'ممم'`, `'ںںں'`, or `P(م)` collapse) counts as detected inappropriate nasalization/concealment, while keeping **acoustic honesty** separated from rule taxonomy.

---

## 5. Do We Need an Additional Training Objective?

### Verdict: **NO Extra Objective for Run 1** (PROPOSED APPROACH)

1. **Run 1 Objective — Existing 11-Head Multi-Level CTC + Contrastive Matched-Pair Batching:**
   - Because each training mini-batch pairs `[Correct_i, Incorrect_i]` from the exact same `pair_id`, their `input_features` and labels are **identical outside the target Meem splice**. Thus the batch gradient on all context tokens cancels variance cleanly while concentrating gradient updates onto the target Meem (`'م'`/`between` vs `'۾۾۾'`/`rikhw`) — providing an implicit pairwise contrastive signal without distorting calibrated CTC log-probabilities.
   - Keep `config.level_to_loss_weight` untouched for Run 1 (`phonemes = 0.4`, `shidda_or_rakhawa = 0.0605`, `tafkheem_or_taqeeq = 0.0605`, remaining 8 Sifat `= 0.059875` each), **or** verify in a short Run 1 diagnostic whether weighting `shidda_or_rakhawa` slightly higher (e.g., `0.10` with proportional scaling) helps convergence. Keep baseline weights first for minimal deviation.
2. **Why NOT add an Auxiliary Binary Utterance Classifier Head:**
   - Fails to localize *which* Meem Sakinah in multi-Meem Ayahs (e.g., `pair_0003_0_0` has 4 Meems) is mispronounced.
   - Alters `Wav2Vec2BertForMultilevelCTC` forward outputs and adds inference maintenance overhead.
3. **Contingency for Run 2 ONLY (Training-Time-Only Localized Window Loss):**
   - If after Run 1 on Tier-A data, recall before Ikhfa-Haqiqi trigger letters (`ف`, `ت`, `ك`, `ق` — where baseline wrongly predicted `'ںںں'` on ~89–91%) or long `ayah_level` recall lags `< 90%`, add a **training-time-only** localized penalty on logits inside frame window `[f0, f1]` derived from `left_join_in_crop` / `right_join_in_crop`:
     - Cross-entropy / frame-max margin pushing `P('۾')` + `P(rikhw)` up and suppressing `P('ں')`, `P('م')` inside `[f0, f1]` on Incorrect clips (and vice-versa on Correct clips).
     - **Discarded at inference** — zero architectural change to `Wav2Vec2BertForMultilevelCTC`.
