# Stage 1 & Stage 2 Inspection Report — Muaalem Synthetic Tajweed Dataset

**Dataset Source:** [`obadx/muaalem-annotated-v3`](https://huggingface.co/datasets/obadx/muaalem-annotated-v3)  
**Target Local Workspace:** `E:\Muaalem_Tajweed_Dataset\`  
**Execution Scope Completed:** Stage 1 (Repository & Schema Inspection), Stage 2 (Full-Corpus Candidate Discovery across all 27 Moshafs / 22 Readers), and 4-Utterance CTC Forced-Alignment Proof-of-Concept  
**Status:** **GO — Ready for Stage 3 Prototype (Awaiting User Approval)**

---

## 1. Executive Summary & Go/No-Go Verdict

**Verdict: GO.** `obadx/muaalem-annotated-v3` contains more than enough cleanly annotated, same-reciter, phoneme-verified Quranic audio segments to build the 4,000-sample synthetic Izhar Shafawi / Ikhfa Shafawi dataset (2,000 Correct + 2,000 Incorrect) without mixing reciters, without reusing donor audio clips, and without downloading the full 97.34 GB repository.

Key findings from Stages 1 & 2:
1. **Minimal Bandwidth Used:** Using coalesced HTTP Range Parquet reads (`scripts/hf_parquet_io.py`), Stages 1 & 2 scanned **all 211 Parquet shards (286,537 segments / 847.99 hours)** while transferring only **115.47 MB** (0.12% of the 97.34 GB repository). Including the 4-utterance audio alignment POC (**78.52 MB**), total network transfer so far is **193.98 MB**.
2. **Sufficient Same-Moshaf Clean Candidates:** Focusing on the **24 `meem_mokhfah = "ikhfaa"` moshafs** (20 reciters), we discovered **127,523 clean, phoneme-verified Izhar Shafawi** occurrences across **3,086 unique Ayahs** and **11,080 clean, phoneme-verified Ikhfa Shafawi** occurrences across **460 unique Ayahs**, at **99.91% row-level Uthmani-to-phoneme verification** — with **zero** contamination from Idgham Shafawi (22,751 excluded), Iqlab (15,044 excluded), or Waqf-end Meem (18,532 excluded).
3. **Critical Scholarly Pronunciation Discovery (`meem_mokhfah`):** 2 reciters (3 moshafs: Ayman Rushdi Swaid `6.0`, Saber Abd El-Hakam `26.0` & `26.1`) use `meem_mokhfah = "meem"` (full lip contact `'ممم'`, `shidda_or_rakhawa = "between"`). Excluding them from the Ikhfa donor pool guarantees every donor segment exhibits true concealed labial Ikhfa (`'۾۾۾'`, `shidda_or_rakhawa = "rikhw"`).
4. **Forced Alignment Works Cleanly on GPU:** Using locally cached `obadx/muaalem-model-v3_2` + `torchaudio.functional.forced_align` on RTX 3060, all 4 POC utterances aligned with **95.3%–100.0% Meem alignment confidence**, **100% greedy phoneme exact match**, and clear acoustic separation between Izhar `'م'` (**40.4–41.4 ms**) and Ikhfa `'۾۾۾'` (**319.8–359.1 ms**).

---

## 2. Disk Space & Bandwidth Audit

| Metric | Value | Notes |
|---|---:|---|
| Local Drive (`E:\`) Total / Free | 321.16 GB / **311.00 GB free** | Checked before creation (`10.16 GB` used) |
| HF Repo Size (`obadx/muaalem-annotated-v3`) | 90.656 GiB (**97.341 GB SI**) | 218 files across 27 `moshaf_*` configs + metadata |
| Stage 1 Transfer (`inspect_dataset.py`) | **3.688 MB** | `README.md`, `moshaf_metadata`, `reciters_metadata`, 29 footers |
| Stage 2 Transfer (`find_tajweed_occurrences.py`) | **111.779 MB** | Metadata/text columns only across all 211 shards (326.0s) |
| Alignment POC Transfer (`align_audio.py --poc`) | **78.52 MB** | 2 row groups fetched in memory to extract 4 WAVs |
| **Total Transferred (Stages 1 + 2 + POC)** | **193.98 MB** | **99.80% bandwidth saved** vs 97.34 GB |

### Estimated Local Disk Footprint for Stages 3 & 4
- **Stage 3 (Prototype: 10 Correct + 10 Incorrect + controls):** `< 25 MB` total.
- **Stage 4 (Full 4,000-sample Dataset @ 16 kHz, 16-bit PCM mono WAV = 32,000 B/s):**
  - 4,000 synthetic WAVs (20% word ~1.5 s, 60% phrase ~4.5 s, 20% ayah ~12.0 s; weighted mean ~5.4 s): **~691.2 MB**
  - Cached unique original source Ayah WAVs (~4,000 unique utterances × ~10 s): **~1,280.0 MB**
  - Extracted Izhar/Ikhfa segment clips + unmodified external evaluation holdout: **~450.0 MB**
  - **Estimated Total Stage 4 Footprint:** **~2.42 GB** (plus `~104 MB` for `tajweed_occurrences.csv`), well under **1%** of the **311.00 GB** free space on `E:\`.

---

## 3. Repository Structure, Parquet Schema & Audio Storage

### Repository Layout (`218` files)
- **Root files (5):** `.gitattributes` (2,461 B), `README.md` (79,029 B), `histogram_all_lengths.png` (25,371 B), `reciter.png` (90,525 B), `stats.png` (22,997 B).
- **Metadata configs (2):** `moshaf_metadata/train-00000-of-00001.parquet` (31,424 B, 27 rows) and `reciters_metadata/train-00000-of-00001.parquet` (3,647 B, 22 rows).
- **Recitation configs (27 `moshaf_*` folders, 211 Parquet shards):** `286,537` total segments totaling `847.99` hours.

### Schema & Audio Storage Mechanism
- **Schema Uniformity:** All 27 `moshaf_*` configs share an **identical 24-column Arrow schema** compressed with `SNAPPY` (`all_moshaf_schemas_identical: true`).
- **Key Columns Available:**
  - `audio`: `struct<bytes: binary, path: string>` — **Embedded `RIFF/WAVE` 16,000 Hz mono audio** (`embedded_orig_path: null` in all 4 POC samples).
  - Reader/Moshaf IDs: `moshaf_id`, `moshaf_name`, `reciter_id`, `reciter_arabic_name`, `reciter_english_name`.
  - Ayah/Segment Coordinates: `segment_index`, `sura_or_aya_index`, `index_type`, `start_span` (`sura_idx`, `aya_idx`, `imlaey`, `uthmani`), `end_span` (struct).
  - Quality & Non-Quran Flags: `has_quran`, `has_istiaatha`, `has_bismillah`, `has_sadaka`, `match_ratio`, `duration_seconds`, `timestamp_seconds`.
  - Phonetic & Tajweed Annotations: `uthmani`, `imlaey`, `tarteel_transcript`, `phonemes` (space-separated word tokens of `quran_transcript` phonemes), `sifat` (11-attribute list per phoneme chunk: `ghonna`, `hams_or_jahr`, `istitala`, `itbaq`, `phonemes`, `qalqla`, `safeer`, `shidda_or_rakhawa`, `tafashie`, `tafkheem_or_taqeeq`, `tikraar`).
- **Byte Breakdown (`moshaf_0.0` Shard 0, 1,305 rows / 475.63 MB):**
  - `audio.bytes` + `audio.path`: **474.88 MB (99.861%)**
  - `sifat` columns: **0.17 MB (0.036%)**
  - Text & metadata columns: **0.49 MB (0.103%)**
- **Muaalem v3.2 Training Data Note:** The model card for `obadx/muaalem-model-v3_2` cites `obadx/muaalem-annotated-v3` as its training dataset without enumerating excluded subsets. In `moshaf_metadata`, all 27 moshafs have `rewaya = "hafs"` and `is_annotated = True`; only `moshaf_9.0` (Mahmoud Abdel-Hakam) is incomplete (`is_complete = False`, `106/114` Surahs).

---

## 4. Tajweed Rule Identification & Scientific Constraints

### 4.1 Phonetic Encoding in `quran_transcript` / `muaalem-annotated-v3`
Using `quran_transcript` (`phonemes` & `sifat`) verified directly against the corpus:
- **Izhar Shafawi (`م` + any letter except `ب`/`م`):** Encoded as single `'م'` with `ghonna = "maghnoon"`, `shidda_or_rakhawa = "between"`.
- **Ikhfa Shafawi (`م` + `ب`):**
  - When `meem_mokhfah = "ikhfaa"` (**24 moshafs / 20 reciters**): encoded as `'۾۾۾'` (`ghonna = "maghnoon"`, `shidda_or_rakhawa = "rikhw"`).
  - When `meem_mokhfah = "meem"` (**3 moshafs / 2 reciters**: `6.0`, `26.0`, `26.1`): encoded as `'ممم'` (`ghonna = "maghnoon"`, `shidda_or_rakhawa = "between"`).
  - **Actionable Rule:** Restrict Stage 3–4 Ikhfa donors (and target pairs) to the **24 `ikhfaa`-mode moshafs** so every synthetic Incorrect segment splices genuine concealed labial Ikhfa (`'۾۾۾'`, `rikhw`).
- **Idgham Shafawi (`م` + `م`):** Encoded as `'مممم'` (`between`). **Strictly excluded** (`22,751` occurrences counted and filtered).
- **Iqlab (`ن`/Tanween + `ب`):** Also encoded as `'۾۾۾'` in `phonemes`. **Strictly separated** using Uthmani orthography (`15,044` occurrences counted and filtered out from Ikhfa Shafawi).
- **Waqf-End Meem Sakinah (`مْ` at segment end):** Excluded (`18,532` occurrences) because no following consonant exists in the segment.

### 4.2 Corpus-Wide Discovery Totals
| Subset | Total Segments | Quran Segments | Clean Segments (`mr>=0.99`, no Istiaatha/Bismillah) | Row Phoneme Verify % | Clean Verified Izhar | Full-Ayah Izhar | Labial-Next Izhar (`و`/`ف`) | Clean Verified Ikhfa | Excluded Idgham / Iqlab / Waqf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All 27 Moshafs (22 Readers)** | 286,537 | 283,083 | 268,183 | **99.91%** | 143,810 | 53,182 | 35,528 | 12,512 | 22,751 / 15,044 / 18,532 |
| **24 `ikhfaa`-mode Moshafs (20 Readers)** | 250,687 | 247,911 | 234,387 | **99.91%** | **127,523** | **48,742** | **31,612** | **11,080** | 20,188 / 13,345 / 15,883 |
| **3 `meem`-mode Moshafs (2 Readers)** | 35,850 | 35,172 | 33,796 | **99.92%** | 16,287 | 4,440 | 3,916 | 1,432 | 2,563 / 1,699 / 2,649 |

---

## 5. Reader & Moshaf Candidate Index (All 22 Readers / 27 Moshafs)

To guarantee identical voice, microphone acoustics, and recitation speed, donor and target audio will be matched strictly within the **same `moshaf_id`**.

| Moshaf | Reciter ID | English Name | `meem_mokhfah` | Speed | Complete | Surahs | Ayahs | Clean Izhar (Full-Ayah / Before `و,ف`) | Clean Ikhfa (Damma / Kasra / Fatha) | Excluded Idgham / Iqlab |
|---|---:|---|---|---|---|---:|---:|---:|---:|---:|
| `0.0` | 0 | Mahmoud Khalil Al-Husari | `ikhfaa` | `murattal` | Yes | 114 | 6,236 | 5,664 (2,820 / 1,484) | **489** (446 / 40 / 3) | 841 / 560 |
| `0.1` | 0 | Mahmoud Khalil Al-Husari | `ikhfaa` | `above_murattal` | Yes | 114 | 6,235 | 5,407 (1,979 / 1,314) | **481** (438 / 39 / 4) | 832 / 553 |
| `0.2` | 0 | Mahmoud Khalil Al-Husari | `ikhfaa` | `mujawad` | Yes | 114 | 6,235 | 5,560 (2,245 / 1,425) | **476** (433 / 39 / 4) | 854 / 554 |
| `0.3` | 0 | Mahmoud Khalil Al-Husari | `ikhfaa` | `above_murattal` | Yes | 114 | 6,233 | 5,469 (1,186 / 1,321) | **469** (428 / 37 / 4) | 833 / 557 |
| `1.0` | 1 | Mohammed Sidiq Al-Minshawi | `ikhfaa` | `murattal` | Yes | 114 | 6,236 | 5,459 (1,845 / 1,339) | **476** (434 / 38 / 4) | 853 / 553 |
| `2.0` | 2 | Abdul Basit Abdus Samad | `ikhfaa` | `mujawad` | Yes | 114 | 6,235 | 5,307 (2,201 / 1,340) | **467** (426 / 38 / 3) | 865 / 573 |
| `2.1` | 2 | Abdul Basit Abdus Samad | `ikhfaa` | `murattal` | Yes | 114 | 6,235 | 5,473 (2,102 / 1,368) | **472** (429 / 39 / 4) | 846 / 561 |
| `3.0` | 3 | Mahmoud Ali Al-Banna | `ikhfaa` | `murattal` | Yes | 114 | 6,234 | 5,516 (2,139 / 1,391) | **483** (439 / 40 / 4) | 836 / 557 |
| `4.0` | 4 | Mustafa Ismail | `ikhfaa` | `murattal` | Yes | 114 | 6,236 | 5,194 (1,850 / 1,250) | **460** (419 / 37 / 4) | 839 / 553 |
| `5.0` | 5 | Ahmed Mohamed Amer | `ikhfaa` | `murattal` | Yes | 114 | 6,236 | 5,153 (1,675 / 1,212) | **448** (407 / 37 / 4) | 831 / 556 |
| `6.0` | 6 | Ayman Rushdi Swaid | `meem` | `above_murattal` | Yes | 114 | 6,223 | 5,524 (1,257 / 1,335) | *489* (446 / 39 / 4) | 864 / 576 |
| `7.0` | 7 | Ahmed Issa Al-Ma'srawi | `ikhfaa` | `murattal` | Yes | 114 | 6,224 | 5,191 (2,327 / 1,302) | **439** (404 / 32 / 3) | 827 / 546 |
| `8.0` | 8 | Ali Al-Hudhaify | `ikhfaa` | `murattal` | Yes | 114 | 6,236 | 5,545 (1,947 / 1,415) | **485** (442 / 39 / 4) | 867 / 567 |
| `9.0` | 9 | Mahmoud Abdel-Hakam | `ikhfaa` | `murattal` | **No** | 106 | 5,748 | 4,686 (1,477 / 1,143) | **425** (390 / 32 / 3) | 822 / 542 |
| `11.0` | 11 | Abdel Rashid Soufi | `ikhfaa` | `murattal` | Yes | 114 | 6,224 | 5,254 (2,089 / 1,275) | **455** (418 / 34 / 3) | 829 / 553 |
| `12.0` | 12 | Mohammed Ayoub | `ikhfaa` | `murattal` | Yes | 114 | 6,236 | 5,721 (2,241 / 1,458) | **497** (454 / 39 / 4) | 872 / 576 |
| `13.0` | 13 | Ibrahim Al-Akhdar | `ikhfaa` | `murattal` | Yes | 114 | 6,236 | 5,525 (2,722 / 1,423) | **466** (422 / 40 / 4) | 828 / 546 |
| `19.0` | 19 | Mishary Rashid Al-Fasi | `ikhfaa` | `murattal` | Yes | 114 | 6,223 | 5,481 (1,600 / 1,349) | **469** (430 / 35 / 4) | 851 / 558 |
| `22.0` | 22 | Ahmed Khalil Shaheen | `ikhfaa` | `murattal` | Yes | 114 | 6,233 | 5,439 (2,060 / 1,364) | **463** (423 / 36 / 4) | 868 / 567 |
| `24.0` | 24 | Khalifa A-Tunaiji | `ikhfaa` | `murattal` | Yes | 114 | 6,236 | 5,560 (2,376 / 1,411) | **490** (446 / 40 / 4) | 830 / 552 |
| `25.0` | 25 | Yasser Slama | `ikhfaa` | `hadr` | Yes | 114 | 5,970 | 4,309 (2,575 / 1,093) | **362** (333 / 28 / 1) | 825 / 552 |
| `26.0` | 26 | Saber Abd El-Hakam | `meem` | `murattal` | Yes | 114 | 6,234 | 5,379 (1,654 / 1,296) | *470* (427 / 39 / 4) | 843 / 560 |
| `26.1` | 26 | Saber Abd El-Hakam | `meem` | `murattal` | Yes | 114 | 6,235 | 5,384 (1,529 / 1,285) | *473* (429 / 40 / 4) | 856 / 563 |
| `27.0` | 27 | Ahmed Al-Rozayky | `ikhfaa` | `murattal` | Yes | 114 | 6,236 | 5,316 (1,856 / 1,276) | **471** (428 / 39 / 4) | 827 / 552 |
| `28.0` | 28 | Ahmed Mohammed Slamah | `ikhfaa` | `murattal` | Yes | 114 | 6,230 | 4,669 (1,784 / 1,115) | **412** (373 / 35 / 4) | 841 / 557 |
| `29.0` | 29 | Ahmed Neanea | `ikhfaa` | `murattal` | Yes | 114 | 6,154 | 5,281 (1,891 / 1,260) | **456** (413 / 39 / 4) | 834 / 547 |
| `30.0` | 30 | Ali Haggag Al-Swisie | `ikhfaa` | `murattal` | Yes | 114 | 6,171 | 5,344 (1,755 / 1,284) | **469** (427 / 38 / 4) | 837 / 553 |

---

## 6. Phonetic Context Compatibility, Length Diversity & Leakage-Free Split Plan

### 6.1 Preceding Vowel Matching & Following Letter Diversity (`ikhfaa`-mode pool)
- **Preceding Vowel (`prev_vowel`):**
  - `damma` (e.g., `هُمْ`, `كُمْ`, `أَنفُسَهُمْ`): **85,588** Izhar vs **10,102** Ikhfa (`91.2%` of Ikhfa pool).
  - `kasra` (e.g., `عَلَيْهِمْ`, `بِهِمْ`, `إِلَيْهِمْ`): **15,976** Izhar vs **890** Ikhfa (`8.0%`).
  - `fatha` (e.g., `أَنْعَمْتَ`, `لَمْ`, `أَمْ`): **24,975** Izhar vs **88** Ikhfa (`0.8%`).
  - **Design Recommendation:** Match `prev_vowel` between donor and target (`damma -> damma` for ~91% of pairs, `kasra -> kasra` for ~8–9%, avoiding cross-vowel mismatches). Since `11,080` unique Ikhfa donors exist across 24 moshafs, we can achieve **1-to-1 unique donor pairing** for all `2,000` Incorrect samples without donor reuse!
- **Following Letter for Izhar (`next_letter`):**
  - Top following letters in clean `ikhfaa`-mode Izhar: `و` (18,864), `ف` (12,748), `ي` (11,621), `أ` (10,767), `ل` (10,550), `ت` (9,502), `ع` (7,988), `ر` (7,188), `إ` (6,274), `س` (3,995), `ك` (3,690), `ن` (3,582), `ق` (2,871).
  - Labial/labiodental `و` and `ف` alone account for **31,612** clean targets — ideal for prioritizing classic Tajweed confusion contexts (`احذر لدى واو وفا أن تختفي`) alongside diverse coronal/velar/pharyngeal letters.

### 6.2 Length Diversity Feasibility (20% Word / 60% Phrase / 20% Ayah)
From the `127,523` clean `ikhfaa`-mode Izhar candidates:
- **Word-level (20% = 400 Correct + 400 Incorrect):** All `127,523` occurrences have verified `word_idx >= 0`; with forced alignment of `word_uthmani` + surrounding acoustic buffer (~1.0–2.0 s including preceding/following consonant release), we can cleanly crop word-level segments.
- **Phrase-level (60% = 1,200 Correct + 1,200 Incorrect):** `124,130` occurrences sit inside segments with `>= 4` words (median segment: `10` words / `13.17 s`), allowing clean phrase extraction (`3–6` words centered on the target Meem, bounded at phoneme pauses/boundaries).
- **Ayah-level (20% = 400 Correct + 400 Incorrect):** `48,742` occurrences sit inside exact **full-Ayah** recordings (`is_full_ayah == True`).

### 6.3 Leakage-Free Splitting & Unmodified External Holdout Plan
- **80% Train / 10% Validation / 10% Test** grouped BEFORE synthetic generation by `(sura_idx, aya_idx)` (and ensuring no source segment, Ayah text, or synthetic pair crosses splits).
- **External Unmodified Evaluation Holdout:** Reserve a dedicated subset of **unmodified original Ayahs** (plus optional held-out reciter(s) such as `moshaf_29.0` / `moshaf_30.0`) untouched by any splicing/crossfade so future evaluation can verify whether Muaalem improves on real unedited speech rather than learning edit boundaries.

---

## 7. Alignment Proof-of-Concept Results (4 Real Utterances)

Executed via [`align_audio.py`](file:///E:/Muaalem_Tajweed_Dataset/scripts/align_audio.py) on **NVIDIA GeForce RTX 3060 (`torch.bfloat16`)**, loading `obadx/muaalem-model-v3_2` from local HF cache and aligning with `torchaudio.functional.forced_align` (`frame_duration = 40.0 ms`):

| Moshaf | Rule | Ayah (`seg_idx`) | Word Context | Target Phoneme | Raw Dur (ms) | ZCR Dur (ms) | Align Conf | Nasal Energy (`<600Hz`) | `p_meem` Mean | `p_ikhfa` Mean | Greedy Exact Match | GPU Infer (ms) |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `0.0` (Al-Husari) | Izhar | `2:9` (`002.0010`) | `أَنفُسَهُمْ وَمَا` | `م` | 40.08 | **40.44** | **1.0000** | 0.9926 | **1.0000** | 0.0000 | Yes (`94/94`) | 2677.1* |
| `0.0` (Al-Husari) | Ikhfa | `2:8` (`002.0009`) | `هُم بِمُؤْمِنِينَ` | `۾۾۾` | 319.86 | **319.75** | **0.9998** | 0.9816 | 0.0000 | **0.3906** (max 0.9999) | Yes (`91/91`) | 168.4 |
| `8.0` (Al-Hudhaify) | Izhar | `2:15` (`002.0019`) | `وَيَمُدُّهُمْ فِى` | `م` | 40.00 | **41.38** | **1.0000** | 0.9694 | **1.0000** | 0.0000 | Yes (`64/64`) | 141.8 |
| `8.0` (Al-Hudhaify) | Ikhfa | `2:8` (`002.0010`) | `هُم بِمُؤْمِنِينَ` | `۾۾۾` | 359.87 | **359.12** | **0.9527** | 0.9347 | 0.0001 | **0.4132** (max 0.9998) | Yes (`93/93`) | 185.7 |

*\*First utterance includes CUDA kernel warmup; steady-state inference is **142–186 ms/utterance** (~10–15 minutes GPU time for 4,000+ alignments).*

### Critical Acoustic Finding from the POC for Stage 3 Extraction & Splicing
Inspecting the exact forced-alignment frame timestamps reveals a critical CTC property:
- Because CTC emits **blank (`0`) frames** around sharp consonant spikes, an Izhar `'م'` spike lasts `40 ms` (`1` frame), while the surrounding blank transitions (`prev_end_sec .. next_start_sec`) span **~240 ms** (`7.695s .. 7.936s` in `0.0_002.0010`; `4.400s .. 4.640s` in `8.0_002.0019`).
- Conversely, an Ikhfa `'۾۾۾'` span occupies **320–360 ms** (`8–9` frames) plus blank tail before `'ب'` (`8.556s .. 9.236s` in `0.0_002.0009`; `10.037s .. 11.436s` in `8.0_002.0010` — note `8.0` also exhibits a short breath/pause gap before `'ب'`).
- **Stage 3 Design Implications:**
  1. **Never cut fixed 40 ms spikes:** Extract the Meem replacement region using `[prev_end_sec .. next_start_sec]` constrained by waveform RMS/zero-crossing energy boundaries (trimming any silence/breath gap and stripping the donor's final `'ب'` bilabial burst/release).
  2. **Time-Slot Preservation & Rhythm:** Replacing a ~40–80 ms Izhar Meem with a ~200–350 ms sustained nasal Ikhfa Meem naturally expands the utterance at that junction (`splice` insertion rather than overwriting adjacent consonants), preserving the preceding vowel (`ُ`) and following consonant (`و`/`ف`/etc.) intact with RMS matching and raised-cosine crossfades.
  3. **Sham-Edit Symmetry for Correct Samples:** Every Correct sample must undergo the exact same boundary cut, re-insertion, RMS normalization, and crossfade pipeline (or matched same-reader sham splice) so edit artifacts never leak class identity.
  4. **Mandatory Validation Before Labeling `Incorrect`:** After splicing, run Muaalem unforced inference AND acoustic checks (sustained ghunnah duration `>= 140 ms`, absence of `'ب'` burst insertion before the target consonant, zero clipping/discontinuity, and human listening check in Stage 3) before accepting any sample as `Incorrect`.

---

## 8. Stage Gate — Awaiting Approval

All Stage 1 and Stage 2 deliverables are saved on `E:\Muaalem_Tajweed_Dataset\`:
- Metadata & candidate index: `dataset_metadata\repository_structure.json`, `parquet_schema.json`, `readers.json`, `dataset_summary.json`, `tajweed_occurrences.csv` (`168,837` rows), `alignment_poc_results.json`.
- Original POC audio WAVs: `original_audio\alignment_poc\` (`4` files).
- Scripts: `scripts\hf_parquet_io.py`, `scripts\inspect_dataset.py`, `scripts\identify_readers.py`, `scripts\find_tajweed_occurrences.py`, `scripts\align_audio.py`.

**Next Stage (Pending Your Approval):** **Stage 3 — Small Prototype** (`10` processed Correct + `10` synthetic Incorrect samples across word/phrase/ayah levels, plus side-by-side original vs Correct vs Incorrect comparison pack for listening inspection and automatic QA validation).
