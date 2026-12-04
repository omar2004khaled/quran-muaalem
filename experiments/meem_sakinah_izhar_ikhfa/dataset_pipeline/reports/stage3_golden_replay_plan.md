# Stage 3 — Golden Replay Plan (`obadx/muaalem-annotated-v3`)

> [!IMPORTANT]
> **Investigation Only:** No replay clips have been downloaded or written yet. All pool statistics below are verified directly against [dataset_summary.json](file:///E:/Muaalem_Tajweed_Dataset/dataset_metadata/stage4_dataset_summary.json), [tajweed_occurrences.csv](file:///E:/Muaalem_Tajweed_Dataset/dataset_metadata/tajweed_occurrences.csv) (`168,837` rows), [stage4_samples.csv](file:///E:/Muaalem_Tajweed_Dataset/metadata/stage4_samples.csv), and [prototype_samples.csv](file:///E:/Muaalem_Tajweed_Dataset/metadata/prototype_samples.csv).

---

## 1. Why Golden Replay Is Essential for This Task

Fine-tuning a 605.75M multi-level CTC speech model solely on synthetic spliced audio pairs carries four specific failure risks that Golden Replay directly prevents:

1. **Splice-Shortcut Prevention (Anti-Artifact Anchoring — VERIFIED NEED):**
   - In Stage 4, **both** Correct and Incorrect samples undergo cross-Ayah splicing. Even with strict parity gates (`max_jump_ratio_max <= 1.40`, `max_flux_vs_orig_max <= 3.50`, `max_pair_rms_diff_db = 1.18 dB`), statistical Mann-Whitney comparisons across `N=2,000` show slight mean differences at join boundaries (`jump_ratio_max` mean `0.569` Correct vs `0.655` Incorrect; `left/right_phase_corr` mean `0.715/0.712` vs `0.662/0.648`). Without **unedited natural recitations**, LoRA weights could overfit to subtle splice-density priors or lose calibration on natural continuous speech.
2. **Protecting Confusable Tajweed Decision Boundaries (VERIFIED BASELINE FAILURE ANALYSIS):**
   - On Stage 4 Incorrect samples (`n = 2,000`), unmodified Muaalem misclassified **`35.15%` (`703`) as Noon Ikhfa Haqiqi `'ںںں'`** (`90.6%` before `'ف'`, `89.3%` before `'ك'`, `89.1%` before `'ق'`, `88.1%` before `'ت'`) and **`32.95%` (`659`) as `'مم'/'ممم'`** (`73.1%` before `'أ'`, `63.7%` before `'ع'`, `62.1%` before `'ي'`).
   - Pushing LoRA weights away from `'ںںں'` and `'ممم'` on Incorrect Meem examples creates a direct risk of breaking **real Noon Ikhfa Haqiqi (`'ںںں'`)**, **real Idgham Shafawi (`'مممم'`)**, **real Iqlab (`'۾۾۾'`)**, and **real canonical Ikhfa Shafawi before `'ب'` (`'۾۾۾'`)**. Replaying authentic clean instances of every confusable rule is mandatory to keep those decision boundaries sharp.
3. **Counteracting Stage 4 `prev_vowel` Skew (VERIFIED FACT):**
   - Stage 4 pairs (`n = 2,000`, inherited from natural `م + ب` frequency in `ikhfaa` donors matching pronouns `هُم`/`كُم`/`تُم`) are **`90.70%` (`1,814`) `damma`**, **`9.15%` (`183`) `kasra` (`هِم`)**, and only **`0.15%` (`3`) `fatha` (`ءَم`)**. Natural Izhar replay allows intentional oversampling of `fatha` and `kasra` contexts so the model does not fail Izhar recognition on words like `أَنْعَمْتَ`, `ٱلْحَمْدُ`, or `بِهِمْ`.
4. **Preserving All 43 Phonemes & 10 Sifat Heads:** Replaying general non-Meem Quranic segments stabilizes Qalqalah, Tafkheem/Tarqeeq, Safeer, Tafashie, Istitala, Tikraar, Madd lengths, and Hams/Jahr across all 11 heads.

---

## 2. Verified Clean Replay Pool in `obadx/muaalem-annotated-v3` (VERIFIED FACTS)

Auditing `168,837` Meem occurrences (`150,108` in `24` `ikhfaa`-mode moshafs, `18,729` in `3` `meem`-mode moshafs) plus full-corpus statistics in `dataset_summary.json` (`286,537` total segments / `268,183` clean; `250,687` segments / `234,387` clean in `24` `ikhfaa`-mode moshafs):

| Clean Verified Replay Pool (`is_clean_segment=True`, `phoneme_verified=True`) | Unique Ayahs | Clean Izhar Shafawi Occurrences | Clean Ikhfa Shafawi (`م + ب`) Occurrences | Excluded / Separate Clean Categories (Corpus-Wide / `ikhfaa`-mode) |
|---|---:|---:|---:|---|
| **Full Corpus (all 27 moshafs / 22 readers)** | 3,226 *(in occ table)* | 143,810 *(53,182 full-ayah)* | 12,512 | Idgham Shafawi: `22,751`; Iqlab: `15,044`; Waqf-end Meem: `18,532` |
| **`24 ikhfaa`-mode moshafs (20 readers)** | — | **127,523** *(48,742 full-ayah)* | **11,080** | Idgham Shafawi: **`20,188`**; Iqlab: **`13,345`**; Waqf-end Meem: **`15,883`** |
| **Disjoint from Current `val + test + Stage 3 proto` (`565` Ayahs)** *(all modes)* | **2,661** | 112,689 | 6,155 | — |
| **Disjoint from Current `val + test + Stage 3 proto` (`565` Ayahs)** *(`ikhfaa` mode only)* | **2,661** | **99,896** (`67,436` unique segs; `39,925` full-ayah) | **5,446** (`5,329` unique segs; `2,074` full-ayah) | More than `18×` larger than needed! |
| **Disjoint from ALL Stage 4 (`train+val+test`) + Stage 3 (`1,236` Ayahs)** *(all modes)* | **1,990** | 79,907 | 3,747 | — |
| **Disjoint from ALL Stage 4 (`train+val+test`) + Stage 3 (`1,236` Ayahs)** *(`ikhfaa` mode only)* | **1,990** | **70,847** (`49,366` unique segs) | **3,315** (`3,244` unique segs) | **Zero Ayah overlap even with synthetic `train`!** |
| **Non-Meem Quranic Clean Segments** *(across `24` `ikhfaa` moshafs)* | — | — | — | `> 100,000` clean segments *(234,387 clean segments minus Meem-rule segments)* across 20 reciters & 4 speeds (`murattal`, `above_murattal`, `mujawad`, `hadr`) |

**Key Takeaway:** Even after excluding **ALL `1,236` Ayahs** ever touched as either `source_ayah` or `donor_ayah` in Stage 4 OR Stage 3 prototype, **`1,990` completely unseen Ayahs** (`49,366` clean Izhar segments and `3,244` clean Ikhfa Shafawi segments across all `20` reciters and all `4` recitation speeds) remain available for Golden Replay and natural holdout evaluation!

---

## 3. Recommended Golden Replay Size, Stratification & Mixing Ratio (PROPOSED APPROACH)

### 3.1 Total Replay Budget: `2,800` Training Replay Clips + `500` Separate Natural Eval Clips

- **Training Replay Pool Size:** **`2,800` unedited clean segments** (`ikhfaa`-mode moshafs only), giving an exact **`~1:1` clip parity** with Stage 4's clean Tier-A / leak-free synthetic training pool (`~2,190–2,740` synthetic clips across `1,095–1,370` pairs).
- **Natural Regression Evaluation Holdout:** **`500` completely separate unedited clean segments** (disjoint Ayahs and disjoint held-out reciters from all synthetic and training replay pools) to measure real-speech Tajweed preservation every epoch.
- **Policy on the 3 `meem`-mode Moshafs (`6.0`, `26.0`, `26.1`):**
  - **Exclude from training replay.** Those moshafs transcribe `مْ + ب` and `نۢ + ب` as `'ممم'` (`between`), which directly conflicts with teaching `'۾۾۾'` (`rikhw`) concealment detection.
  - Keep a small clean subset from `6.0`/`26.0`/`26.1` strictly as an **out-of-distribution diagnostic check** after training.

### 3.2 Five-Bucket Stratified Sampling Design (`2,800` Training Replay Clips)

| Replay Bucket | Count | Share | Exact Sampling Criteria & Purpose |
|---|---:|---:|---|
| **1. Natural Unedited Izhar Shafawi** | **840** | **30%** | Disjoint Ayahs, `ikhfaa`-mode moshafs. Deliberately oversample **`fatha` (`~300`)**, **`kasra` (`~240`)**, and **labial-next `و`/`ف` (`~300`, `damma` included)** so natural Izhar covers the exact vowel/next-letter regions underrepresented or confusable in Stage 4! |
| **2. Canonical Ikhfa Shafawi (`مْ + ب`)** | **700** | **25%** | Clean `ikhfaa`-mode `'۾۾۾'` + `rikhw` before `'ب'`. Prevents LoRA from suppressing genuine `'۾۾۾'` in canonical contexts and gives **authentic acoustic variety** beyond isolated cropped donors. |
| **3. Confusable Tajweed Anchors** | **700** | **25%** | Stratify across: **`350` Noon Ikhfa Haqiqi (`'ںںں'`)** (emphasizing `'ف'`, `'ت'`, `'ك'`, `'ق'` so the model separates labial `'۾۾۾'` from alveolar/dental `'ںںں'`), **`200` Idgham Shafawi (`'مممم'`) & Mushaddad Meem**, and **`150` Iqlab (`'۾۾۾'` from `نۢ + ب`)**. |
| **4. General Non-Meem Quranic Recitation** | **560** | **20%** | Clean verified segments containing **no** concealed/sakinah Meem bias — covers Qalqalah (`ق/ط/ب/ج/د`), Tafkheem (`ص/ض/ط/ظ/ق/غ/خ`), Safeer (`ص/ز/س`), Tafashie (`ش`), Istitala (`ض`), Tikraar (`ر`), Hams, and Madds (`2/4/5/6` harakat) to prevent drift across all 43 phonemes and 10 Sifat heads. |
| **Total Training Golden Replay** | **2,800** | **100%** | — |

### 3.3 Duration, Speed & Reciter Matching

To guarantee duration and reciter identity never become spurious cues separating synthetic from natural clips:
1. **Duration Stratification (Match Stage 4 Profile):**
   - `20%` short (`1.5–5.0 s`), `60%` medium (`5.0–12.0 s`), `20%` longer (`12.0–20.0 s` on `6.00 GiB` local RTX 3060, or up to `25.0 s` on `>= 16 GB` GPU), rejecting `< 1.1 s` clips so CTC frame margin always exceeds `+15` frames.
2. **Reciter & Speed Balance:**
   - Sample replay ONLY from the **training reciters** (zero held-out val/test reciters; see Section 4 & [stage3_training_readiness.md](file:///E:/Muaalem_Tajweed_Dataset/reports/stage3_training_readiness.md)).
   - Maintain corpus speed diversity (`~85%` `murattal`, `~8%` `above_murattal`, `~4%` `hadr`, `~3%` `mujawad`).

### 3.4 Dynamic Batch-Level Mixing Ratio

- **Recommended Mixing Ratio:** **`50%` Synthetic (`4` matched pairs = `8` samples) : `50%` Golden Replay (`8` samples)** per effective optimizer step of `16` clips (`1:1` balance).
- **Epoch Mechanics:** Oversample/cycle the smaller pool slightly per epoch so every effective step sees balanced gradients from (a) contrastive matched synthetic pairs and (b) unedited multi-rule natural Quranic audio.
- **Concrete Tuning Triggers During Validation:**
  - If **Natural PER increases `> +0.3%`** OR **Noon Ikhfa Haqiqi `'ںںں'` accuracy drops `> 1.0%`** OR **Natural Izhar specificity drops `< 98.0%`** → shift ratio to **`40%` Synthetic : `60%` Replay** (or lower LR).
  - If **Natural metrics hold flat** while synthetic `'۾۾۾'` recall plateaus **`< 88%`** after 3 epochs → allow **`60%` Synthetic : `40%` Replay** for epochs 4–6 while monitoring natural holdout every half-epoch.

---

## 4. Strict Zero-Overlap Exclusion Rules & Bandwidth Plan

### 4.1 Programmatic Anti-Leakage Assertions (MUST Enforce Before Caching Replay)

Let $\mathcal{A}_{\text{eval}}$ be the union of `source_ayah`, `correct_donor_ayah`, and `incorrect_donor_ayah` for ALL pairs assigned to `val`, `test`, **and Stage 3 prototype** (`prototype_samples.csv`). Let $\mathcal{R}_{\text{eval}}$ be all reciters held out in the leak-free `val`/`test` split (if reciter-disjoint evaluation is used), and $\mathcal{S}_{\text{eval}}$ be all `(moshaf_id, sura_idx, aya_idx)` tuples in `val`/`test`/`proto`.

Enforce all four hard assertions at replay-manifest build time:
1. `assert replay_ayahs.isdisjoint(eval_all_ayahs)` — **Zero Ayah overlap** with `val`, `test`, or `prototype_samples.csv` (preferably draw from the **`1,990` Ayahs disjoint from ALL Stage 4 + Stage 3 Ayahs**, leaving `0` overlap even with `train`).
2. `assert replay_reciters.isdisjoint(eval_heldout_reciters)` — If speaker-disjoint `val`/`test` splits hold out e.g. 4 reciters, exclude those 4 reciters from training replay as well.
3. `assert replay_segment_keys.isdisjoint(stage4_used_segment_keys)` — No exact `(moshaf_id, parquet_file, row_group_idx, row_in_rg)` reused from any synthetic source or donor.
4. `assert set(replay_moshaf_modes) == {"ikhfaa"}` — Zero `meem`-mode moshafs inside training replay or standard val/test.

### 4.2 Selective Bandwidth Plan (No Full 97.34 GB Download)

- Reuse [hf_parquet_io.py](file:///E:/Muaalem_Tajweed_Dataset/scripts/hf_parquet_io.py) with HTTP Range reads over `parquet_file` and `row_group_idx` sorted/coalesced by row group.
- Selecting `~3,300` clean clips (`2,800` train replay + `500` natural eval) at `~7.0 s` mean × `32 KB/s` (`~224 KB` audio/row, plus compressed row-group overhead if spread sparsely, mitigated by sampling clustered row groups per reciter) requires **`~1.0–2.5 GB` total transfer**, saving **> 97%** of the `97.34 GB` Hugging Face repository and using `< 1%` of `E:\`'s remaining free space.
