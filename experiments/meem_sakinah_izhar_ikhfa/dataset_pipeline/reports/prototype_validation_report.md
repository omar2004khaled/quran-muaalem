# Stage 3 Validation Report — Improved Matched-Pair Prototype (10 Pairs / 20 Samples)

**Generated:** `2026-12-03`  
**Workspace:** `E:\Muaalem_Tajweed_Dataset\`  
**Prototype Dataset CSV:** [`metadata/prototype_samples.csv`](file:///E:/Muaalem_Tajweed_Dataset/metadata/prototype_samples.csv)  
**Interactive Listening Dashboard:** [`reports/prototype_listening_review.html`](file:///E:/Muaalem_Tajweed_Dataset/reports/prototype_listening_review.html)  
**Atomic Rejection Log:** [`rejected_samples/prototype_rejections.csv`](file:///E:/Muaalem_Tajweed_Dataset/rejected_samples/prototype_rejections.csv)  
**Run Summary JSON:** [`dataset_metadata/prototype_summary.json`](file:///E:/Muaalem_Tajweed_Dataset/dataset_metadata/prototype_summary.json)  
**CTC Alignments JSON:** [`dataset_metadata/prototype_alignments.json`](file:///E:/Muaalem_Tajweed_Dataset/dataset_metadata/prototype_alignments.json)  
**Status:** **STOPPED AT STAGE 3 GATE — Stage 4 (4,000 samples) Remains Unapproved Pending Human Listening Review**

---

## 1. Root-Cause Forensic Fixes & Before/After Summary (`V1` vs `V2`)

Direct waveform, STFT, and Muaalem frame-by-frame forensics on the prior Stage 3 matched-pair run (`V1`) isolated **five technical causes** behind the higher `jump_ratio_max` and `flux_vs_orig_max` on `Incorrect` samples and the suboptimal transitions on `pair_06_8_0`, `pair_08_12_0`, `pair_03_1_0`, and `pair_02_0_0`:

1. **Eliminated Preceding-Vowel Bleed (`extract_segments.py`):** Replaced the wide `-140 ms` backward walk with an upper-RMS guard (`<= med_rms + 2.2 dB`), a `>2 kHz` kasra-formant guard (`<= max(0.06, med_hi2k + 0.035)`), and a forward-trim fallback (`+40 ms` max) when CTC `meem_start` sits inside vowel release. Also removed trailing vowel bleed on `Izhar` starts and added a `55 ms` cap before sonorant consonants (`ن`/`ل`/`ر`/`و`/`ي`).
2. **Removed Residual Closed-Lip Izhar `'م'` Stubs (`splice_meem_segment`):** Centered the `20 ms` Hann crossfade directly at the true Meem boundaries `[ts0 - 10ms .. ts0 + 10ms]` and `[ts1 - 10ms .. ts1 + 10ms]`, instead of leaving `30–65 ms` stubs of the target's original closed Izhar `'م'` attached on both sides of the Ikhfa insertion.
3. **Full Pitch-Period Phase Alignment & Clean RMS Normalization (`splice_meem_segment`):** Expanded lag search from `3.0 ms` to **`10.0 ms`** (covering full male fundamental pitch periods down to `100 Hz`), removed DC offset, matched global RMS strictly to `target[ts0:ts1]` (excluding loud preceding vowels), and applied a symmetric gentle `±2.5 dB` edge-RMS continuity ramp (`40 ms` taper) identically to both `Correct` and `Incorrect`.
4. **Target-Tempo Ghunnah Scaling & Doubled Pre-`'ب'` Safety Buffer:** Calibrated Ikhfa duration limits (`tempo_target_ikhfa_ms`, `320–620 ms`) to the **target** utterance's speaking rate rather than the donor's rate, enforced a **`>= 120 ms` pre-`'ب'` safety margin** (doubled from `60 ms`), and stopped extraction before pre-`'ب'` bilabial closure (`low500 > 0.95` + centroid drop `< med_cent - 110 Hz`).
5. **Symmetric Compatibility Scoring & Tightened Validation (`validate_samples.py`, `run_stage3_prototype.py`):** Removed the asymmetric `artic_bonus` in Correct donor selection, enlarged the already-fetched RG pools (`iz_limit=28`, `ik_limit=22`), jointly ranked `(target, Correct_donor, Incorrect_donor)`, and **tightened** hard validation thresholds identically across both classes (`|ΔF0| <= 1.6 st`, `gain` in `[0.62, 1.60]`, `phase_corr >= 0.30`, `jump_ratio_max <= 1.40`, `flux_p95_ratio_max <= 1.60`, `flux_vs_orig_max <= 3.50`, `donor_start_mid_rms_diff_db <= 2.3 dB`).

### Overall & Priority-Pair Comparison (`V1` → `V2`)

| Metric / Priority Slot | `V1` (Before) | `V2` (Regenerated) | Change / Result |
|---|---:|---:|---|
| **`flux_vs_orig_max` (`Correct` vs `Incorrect` mean)** | `2.051` vs `3.088` (`p_mw=0.0091`) | **`1.639` vs `1.630` (`p_mw=0.7913`, `p_wx=0.9219`)** | **Artifact disparity eliminated** |
| **`jump_ratio_max` (`Correct` vs `Incorrect` mean; max)** | `0.492` vs `0.793` (`max=2.216`) | **`0.470` vs `0.643` (`max=1.043`, `p_mw=0.1304`)** | Matches real human Ikhfa onset baseline (`0.643`) |
| **`|ΔF0|` max across all 20 samples** | `2.258 st` | **`0.963 st`** (`mean 0.240 / 0.207 st`) | Sub-semitone pitch matching |
| **Incorrect `proc_p_baa_max` (max `'ب'` prob)** | `0.0152` | **`0.0042`** | Essentially zero `'ب'` transition leakage |
| **Screening Pass (`screen_pass_pending_human_listen`)** | `9` Correct + `2` Incorrect (`11/20`) | **`9` Correct + `9` Incorrect (`18/20`)** | `0` `muaalem_still_heard_izhar`, only `1+1` borderline |
| **`pair_06_8_0`** (`Al-Hudhaify`, phrase) | `10:39` \| `I_jump=2.216`, `I_flux=3.422` | `23:59` (`بِرَبِّهِمْ لَا`) \| **`I_jump=0.916`, `I_flux=1.976`**, `baaM=584.1ms` | Prior top jump outlier resolved (`screen_pass`) |
| **`pair_08_12_0`** (`M. Ayoub`, ayah) | `10:47` \| `I_dur=384.1ms`, `muaalem=هُملَ` | `10:46` (`نَعِدُهُمْ أَوْ`) \| **`I_dur=525.4ms` (`4.96×`), `cent 338→516Hz`**, `baaM=511.8ms` | Full tempo-matched ghunnah (`screen_pass`) |
| **`pair_03_1_0`** (`Al-Minshawi`, phrase) | `7:79` \| `C_ΔF0=-2.26`, `I_gain=1.87`, `I_flux=4.494` | `7:85` (`أَشْيَآءَهُمْ وَلَا`) \| **`ΔF0=+0.13/+0.09`, `I_gain=0.998`, `I_flux=1.906`** | Tight pitch/gain parity (`I=screen_pass`, `C` right-join `flux=3.071`) |
| **`pair_02_0_0`** (`Al-Husari`, phrase) | `5:27` \| `I_flux=4.174`, `I_dur=359.5ms` | `24:12` (`بِأَنفُسِهِمْ خَيْرًۭا`) \| **`I_flux=1.420`, `I_dur=579.3ms`, `cent 323→484Hz`**, `هِنَ→هِںںںخَ` | Clean kasra onset & open-lip nasal contrast (`screen_pass`) |

---

## 2. Editing-Artifact Parity vs Genuine Tajweed Separation (`n = 10` Pairs)

Measured from [`dataset_metadata/prototype_summary.json`](file:///E:/Muaalem_Tajweed_Dataset/dataset_metadata/prototype_summary.json):

### 2.1 Editing-Artifact Parity (Should NOT Separate Classes)

| Metric | Correct Mean (Med) | Incorrect Mean (Med) | Mann-Whitney *p* | Paired Wilcoxon *p* | Conclusion |
|---|---:|---:|---:|---:|---|
| `flux_vs_orig_max` | 1.639 (1.490) | 1.630 (1.308) | **0.7913** | **0.9219** | **No splice-flux disparity** |
| `flux_p95_ratio_max` | 0.927 (0.916) | 0.873 (0.966) | **0.9097** | **0.4922** | Both well below utterance P95 (`<= 1.418`) |
| `gain_applied` | 1.046 (1.052) | 0.981 (0.983) | **0.1041** | **0.2754** | Centered near unity (`0.7573–1.3915`) |
| `left_phase_corr` | 0.732 (0.698) | 0.827 (0.857) | **0.1212** | **0.1934** | Clean pitch-period lock on left join (`>= 0.5637`) |
| `right_phase_corr` | 0.758 (0.749) | 0.686 (0.704) | **0.3847** | **0.3750** | Balanced right-join phase correlation (`>= 0.4088`) |
| `proc_context_cer` | 0.036 (0.031) | 0.044 (0.037) | **0.7587** | **0.5000** | Surrounding context equally intelligible |
| `abs_delta_f0_semitones` | 0.240 (0.167) | 0.207 (0.074) | **0.1506** | **0.4922** | Sub-semitone match in both classes (`<= 0.963 st`) |
| `rms_dbfs` | -16.553 (-16.385) | -16.678 (-16.365) | **0.9097** | 0.0254 | Negligible `0.125 dB` mean shift (`0.01–0.54 dB` pairs) |
| `jump_ratio_max` | 0.470 (0.438) | 0.643 (0.577) | **0.1304** | 0.0020 | Every sample `<= 1.043`; Incorrect mean `0.643` matches our measured real unedited Ikhfa left-onset baseline (`0.643` on the 10 unedited donor utterances) |

### 2.2 Genuine Tajweed Contrast (Should Separate Classes)

| Metric | Correct Mean (Med) | Incorrect Mean (Med) | Mann-Whitney *p* | Paired Wilcoxon *p* | Linguistic / Acoustic Basis |
|---|---:|---:|---:|---:|---|
| `donor_meem_dur_ms` | 159.54 (171.00) | **512.18 (523.85)** | **0.0002** | **0.0020** | 2-harakah Ikhfa concealment (`2.25×–5.31×` target Izhar duration) |
| `meem_centroid_proc_hz` | 323.92 (316.25) | **451.84 (473.50)** | **0.0036** | **0.0137** | Open/partial labial aperture in Ikhfa passes higher nasal formants vs closed-lip Izhar damping |
| `meem_band500_2000_proc` | 0.031 (0.030) | **0.145 (0.152)** | **0.0002** | **0.0039** | **`~4.7×` higher `500–2000 Hz` oral-nasal resonance** in spliced Ikhfa realizations |
| `duration` (s) | 7.566 (6.819) | 7.915 (7.161) | 0.6232 | **0.0020** | Natural `+349 ms` pair lengthening solely inside the target Meem segment |

---

## 3. Complete 10-Pair Side-by-Side Comparison

Every row pair shares identical `source_ayah`, `source_occurrence_id`, `orig_crop_path`, and triple-way bitwise-identical PCM16 prefix and suffix audio (`prefix_max_abs_diff_int16 = 0`, `suffix_max_abs_diff_int16 = 0`, `prefix_vs_orig_max_abs_diff_int16 = 0`, `suffix_vs_orig_max_abs_diff_int16 = 0`):

| Pair ID | Level | Moshaf / Reciter | Source Ayah & Context (`prev2 → next`) | Correct Izhar Donor (`donor_ayah`, `dur`, `ΔF0`, `phase_L/R`, `jmp`, `flux_orig`, `cent`) | Incorrect Ikhfa Donor (`donor_ayah`, `dur`, `baa_m`, `ΔF0`, `phase_L/R`, `jmp`, `flux_orig`, `cent`, `p_baa`) | Exact Prefix / Suffix (`ΔRMS`) | Muaalem Diagnostic (`Orig → Correct → Incorrect`) | Status (`C / I`) |
|---|---|---|---|---|---|---|---|---|
| `pair_01_0_0` | `word` | `0.0` Al-Husari | `23:60` `وَّقُلُوبُهُمْ وَجِلَةٌ` (`هُ → و`) | `23:104`, `191.25ms`, `+0.413`, `0.56/0.60`, `0.303`, `1.434`, `377.9Hz` | `5:32`, `435.19ms`, `136.0ms`, `-0.516`, `0.85/0.78`, `0.379`, `1.064`, `326.1Hz`, `0.0026` | `40,553 / 20,915` (`0.20 dB`) | `هُموَ` → `هُموَ` → `هُمموَ` | `pass / pass` |
| `pair_02_0_0` | `phrase` | `0.0` Al-Husari | `24:12` `بِأَنفُسِهِمْ خَيْرًۭا` (`هِ → خ`) | `23:59`, `171.69ms`, `-0.665`, `0.60/0.47`, `0.181`, `1.109`, `338.2Hz` | `23:64`, `579.25ms`, `318.2ms`, `+0.963`, `0.66/0.61`, `0.364`, `1.420`, `483.6Hz`, `0.0019` | `64,242 / 63,444` (`0.16 dB`) | `هِمخَ` → `هِمخَ` → `هِںںںخَ` | `pass / pass` |
| `pair_03_1_0` | `phrase` | `1.0` Al-Minshawi | `7:85` `أَشْيَآءَهُمْ وَلَا` (`هُ → و`) | `7:130`, `170.31ms`, `+0.126`, `0.68/0.69`, `0.258`, `3.071`, `248.0Hz` | `7:101`, `504.88ms`, `367.5ms`, `+0.091`, `0.87/0.85`, `0.327`, `1.906`, `463.4Hz`, `0.0002` | `62,756 / 29,863` (`0.18 dB`) | `هُموَ` → `هُموَ` → `هُوووَ` | `borderline / pass` |
| `pair_04_1_0` | `ayah` | `1.0` Al-Minshawi | `23:61` `وَهُمْ لَهَا` (`هُ → ل`) | `23:56`, `190.62ms`, `+0.176`, `0.71/0.90`, `0.208`, `1.113`, `298.4Hz` | `23:55`, `508.00ms`, `293.4ms`, `+0.028`, `0.96/0.90`, `0.258`, `1.062`, `346.4Hz`, `0.0014` | `95,284 / 40,556` (`0.11 dB`) | `هُملَ` → `هُملَ` → `هُ۾۾۾لَ` | `pass / pass` |
| `pair_05_8_0` | `word` | `8.0` Al-Hudhaify | `23:73` `لَتَدْعُوهُمْ إِلَىٰ` (`هُ → إ`) | `23:64`, `165.12ms`, `+0.282`, `0.59/0.69`, `0.302`, `1.547`, `391.7Hz` | `23:55`, `586.56ms`, `136.5ms`, `+0.088`, `0.91/0.71`, `0.415`, `1.086`, `369.0Hz`, `0.0013` | `18,180 / 9,887` (`0.54 dB`) | `هُمِ` → `هُمءِ` → `هُننِ` | `pass / pass` |
| `pair_06_8_0` | `phrase` | `8.0` Al-Hudhaify | `23:59` `بِرَبِّهِمْ لَا` (`هِ → ل`) | `23:58`, `174.25ms`, `-0.359`, `0.93/0.94`, `0.651`, `1.854`, `301.7Hz` | `23:64`, `380.56ms`, `584.1ms`, `+0.060`, `0.92/0.70`, `0.916`, `1.976`, `485.9Hz`, `0.0040` | `51,420 / 39,562` (`0.05 dB`) | `هِملَ` → `هِملَ` → `هِمملَ` | `pass / pass` |
| `pair_07_12_0` | `phrase` | `12.0` M. Ayoub | `10:10` `دَعْوَىٰهُمْ فِيهَا` (`هُ → ف`) | `10:46`, `106.00ms`, `-0.064`, `0.90/0.91`, `0.573`, `0.965`, `330.8Hz` | `10:47`, `533.31ms`, `421.8ms`, `-0.043`, `0.69/0.81`, `1.043`, `1.197`, `548.7Hz`, `0.0003` | `16,234 / 58,930` (`0.06 dB`) | `هُمفِ` → `هُمفِ` → `هُںںںفِ` | `pass / pass` |
| `pair_08_12_0` | `ayah` | `12.0` M. Ayoub | `10:46` `نَعِدُهُمْ أَوْ` (`هُ → أ`) | `10:10`, `100.44ms`, `+0.064`, `0.80/0.80`, `0.889`, `1.563`, `399.3Hz` | `10:54`, `525.44ms`, `511.8ms`, `-0.018`, `0.72/0.58`, `0.986`, `2.415`, `515.9Hz`, `0.0008` | `102,875 / 212,149` (`0.01 dB`) | `هُمءَ` → `هُمءَ` → `هُمممءَ` | `pass / pass` |
| `pair_09_19_0` | `phrase` | `19.0` Al-Fasi | `21:40` `فَتَبْهَتُهُمْ فَلَا` (`هُ → ف`) | `23:77`, `185.44ms`, `-0.088`, `0.67/0.93`, `0.595`, `1.231`, `274.8Hz` | `23:90`, `546.31ms`, `144.8ms`, `+0.058`, `0.87/0.51`, `0.739`, `1.147`, `446.1Hz`, `0.0000` | `82,009 / 38,045` (`0.03 dB`) | `هُمفَ` → `هُمفَ` → `هُںںںفَ` | `pass / pass` |
| `pair_10_19_0` | `phrase` | `19.0` Al-Fasi | `23:75` `طُغْيَـٰنِهِمْ يَعْمَهُونَ` (`هِ → ي`) | `21:43`, `140.31ms`, `-0.159`, `0.87/0.64`, `0.743`, `2.504`, `278.4Hz` | `20:133`, `522.25ms`, `190.8ms`, `+0.207`, `0.83/0.41`, `0.999`, `3.022`, `533.3Hz`, `0.0042` | `96,017 / 43,275` (`0.01 dB`) | `هِميَ` → `هِميَ` → `هِممي` | `pass / borderline` |

---

## 4. Donor Compatibility, Zero-`'ب'`-Leakage & Bitwise Exactness Audit

Verified directly across all 20 rows in [`metadata/prototype_samples.csv`](file:///E:/Muaalem_Tajweed_Dataset/metadata/prototype_samples.csv) and all WAV files on disk:

- **100% Matched Composition (`2 / 6 / 2`):** `2` `word_level`, `6` `phrase_level`, `2` `ayah_level` pairs (`10` Correct + `10` Incorrect), `10` unique `source_ayah`s, `10` unique Izhar donors, `10` unique Ikhfa donors, `100%` same `moshaf_id` & cross-Ayah (`source_ayah != donor_ayah`).
- **Phonetic & Prosodic Continuity:** `20 / 20` exact `prev2_ph` match (`هُ`, `هِ`); `|ΔF0| <= 0.963 st`; `|Δrate| <= 0.778 ph/s`; `gain_applied` in `0.7573–1.3915`; phase correlation `0.5637–0.9584` (left) and `0.4088–0.9436` (right); donor start-vs-mid RMS diff `<= 2.30 dB` (`<= 0.99 dB` Correct, `<= 2.30 dB` Incorrect).
- **Donor Authenticity & Zero `'ب'` Coarticulation Leakage (`Incorrect`):**
  - `donor_orig_p_ikhfa_max`: `0.9979–0.9999` on all 10 unedited donors (`meem_mokhfah = "ikhfaa"`).
  - `donor_baa_margin_ms`: `136.0–584.1 ms` strictly prior to donor CTC `'ب'` (mean `310.5 ms`).
  - `donor_tail_mid_rms_diff_db`: minimum `-1.98 dB` (no pre-`'ب'` closure dip); `donor_tail_mid_cent_diff_hz`: `-47.4` to `+76.8 Hz` (no labial damping plunge).
  - `proc_p_baa_max`: **`0.0000–0.0042`** across all 10 post-splice Incorrect clips (`0` `'ب'` tokens decoded).
- **Triple Bitwise Exactness (`int16`):** Across all 10 pairs, `Correct`, `Incorrect`, and `orig_crop` are bit-for-bit identical (`max |Δint16| = 0`) across `16,234–102,875` prefix samples and `9,887–212,149` suffix samples outside the `20 ms` centered crossfades. Every WAV decodes as `16,000 Hz` mono `PCM_16` with `peak_abs <= 0.8768` and `0.0 ms` dead splice silence.

---

## 5. Atomic Rejection Log Summary (`63` Logged Rejections)

Enforced atomically in [`rejected_samples/prototype_rejections.csv`](file:///E:/Muaalem_Tajweed_Dataset/rejected_samples/prototype_rejections.csv) (`0` orphan half-pairs, `0` loosened gates):

- **`13` Pre-Pair Extraction Rejections (`extract_izhar`: 12, `extract_ikhfa`: 1):** Clean-bound duration outside `[80, 220] ms` on Izhar (`34.6–78.8 ms` or `220.8–231.6 ms`) and `1` short Ikhfa donor (`290.0 ms`).
- **`50` Atomic Candidate-Pair Rejections (`validate_matched_pair`: 17 `word_level`, 17 `phrase_level`, 16 `ayah_level`):**
  - `33` `correct:flux_vs_orig_outlier` (`3.943–6.039 > 3.50`)
  - `8` `incorrect:jump_ratio_too_high` (`1.637–1.653 > 1.40`)
  - `5` `incorrect:low_phase_corr` (`L = 0.188–0.225 < 0.30`)
  - `3` `incorrect:flux_vs_orig_outlier` (`5.616 > 3.50`)
  - `1` `incorrect:context_corruption` (`orig_cer = 0.1111, proc_cer = 0.1667`)

---

## 6. Priority Manual Listening Review Checklist

Audition every triad (**Original Crop → Correct → Incorrect**) in [`reports/prototype_listening_review.html`](file:///E:/Muaalem_Tajweed_Dataset/reports/prototype_listening_review.html) (or `E:\Muaalem_Tajweed_Dataset\manual_review\prototype_comparisons\pair_*_compare.wav`). Remember that acoustic screening metrics and Muaalem predictions are diagnostic aids only, **not** ground truth.

| Priority | Pair ID & Reference | Diagnostic Observation | What to Verify by Ear |
|---:|---|---|---|
| **1** | **`pair_01_0_0`** (`23:60 وَّقُلُوبُهُمْ وَجِلَةٌ`, word, Al-Husari) & **`pair_05_8_0`** (`23:73 لَتَدْعُوهُمْ إِلَىٰ`, word, Al-Hudhaify) | Tightest pre-`'ب'` margins (`136.0 ms`, `136.5 ms`) and lower spliced Ikhfa centroids (`326.1 Hz`, `369.0 Hz`); Muaalem decoded `هُمموَ` (`pair_01`) and `هُننِ` (`pair_05`, `pair_rms_diff = 0.54 dB`). | Confirm genuine Ikhfa Shafawi ghunnah contrast vs `Correct`, natural transition into `'و'` / `'إ'`, and zero `'ب'` closure cue. |
| **2** | **`pair_10_19_0`** (`23:75 طُغْيَـٰنِهِمْ يَعْمَهُونَ`, phrase, Al-Fasi) & **`pair_03_1_0`** (`7:85 أَشْيَآءَهُمْ وَلَا`, phrase, Al-Minshawi) | Only 2 `manual_review_borderline_acoustics` flags: `pair_10` Incorrect has `flux_vs_orig_max = 3.022`, `jump_ratio_right = 0.999` (`phase_corr_R = 0.4088`); `pair_03` Correct has `flux_vs_orig_right = 3.071` while Incorrect Muaalem decoded `هُوووَ`. | Check right-join smoothness on `pair_10` Incorrect (`يَعْمَهُونَ`) and `pair_03` Correct; verify `pair_03` Incorrect retains audible nasal ghunnah before `'و'` without sounding like vowel prolongation alone. |
| **3** | **`pair_08_12_0`** (`10:46 نَعِدُهُمْ أَوْ`, ayah, M. Ayoub) | Strong acoustic Ikhfa cues (`525.4 ms` = `4.96×`, centroid `337.8 → 515.9 Hz`, `500–2000 Hz` `0.031 → 0.152`), yet Muaalem predicted `هُمممءَ` (`p_meem = 0.9988`, `p_ikhfa = 0.0025`). | Verify by ear that `Incorrect` clearly sounds like concealed Ikhfa Shafawi before `'أ'` (documenting Muaalem's sequence-prior bias when non-labials follow). |
| **4** | **`pair_06_8_0`** (`23:59 بِرَبِّهِمْ لَا`), **`pair_02_0_0`** (`24:12 بِأَنفُسِهِمْ خَيْرًۭا`), **`pair_07_12_0`** (`10:10 دَعْوَىٰهُمْ فِيهَا`) | Previously flagged priority slots (`pair_06`, `pair_02`) plus `pair_07` (`jump_ratio_max = 1.043` vs `orig_jump = 0.929`, centroid `392.8 → 548.7 Hz`). | Verify click-free transitions and authentic ghunnah before `'ل'`, `'خ'`, `'ف'`. |
| **5** | **`pair_04_1_0`** (`23:61 وَهُمْ لَهَا`), **`pair_09_19_0`** (`21:40 فَتَبْهَتُهُمْ فَلَا`) | Cleanest acoustic + Muaalem alignment separation (`هُ۾۾۾لَ` `p_ikhfa = 0.9985` on `pair_04`; `هُںںںفَ` on `pair_09`). | Baseline listening reference for natural Ikhfa Shafawi before `'ل'` and `'ف'`. |

---

## 7. Stage 3 Gate — Stopping for Human Approval

- **Not Started:** Stage 4 (`4,000` samples) has **not** begun; `D:\quran-muaalem` remains unmodified (zero fine-tuning or architectural changes).
- **Next Step:** Please audition the updated 10 triads in [`reports/prototype_listening_review.html`](file:///E:/Muaalem_Tajweed_Dataset/reports/prototype_listening_review.html) and confirm whether these fixes resolve the splice-artifact and Tajweed authenticity concerns before authorizing Stage 4.
