# Stage 4 Quality Validation & Artifact-Parity Report

> **Validated Pairs:** **2000** (**4000** samples)  
> **Threshold Policy:** Strict Stage 3 V2 hard thresholds preserved with **zero relaxations**.

## 1. Hard Gate & Bitwise Exactness Audit

| Check / Constraint | Enforced Threshold | Observed Value | Status |
|---|---|---|---|
| Atomic Matched-Pair Count | `Correct == Incorrect` per `pair_id` | `2000 == 2000` (2000 pairs) | **PASS** |
| Max `prefix_max_abs_diff_int16` (`Correct` vs `Incorrect`) | `== 0` | `0` | **PASS** |
| Max `suffix_max_abs_diff_int16` (`Correct` vs `Incorrect`) | `== 0` | `0` | **PASS** |
| Max `prefix_vs_orig_max_abs_diff_int16` | `== 0` | `0` | **PASS** |
| Max `suffix_vs_orig_max_abs_diff_int16` | `== 0` | `0` | **PASS** |
| Max `pair_rms_diff_db` | `<= 1.50 dB` | `1.18` dB | **PASS** |
| Max `jump_ratio_max` | `<= 1.40` | `1.4` | **PASS** |
| Max `flux_p95_ratio_max` | `<= 1.60` | `1.599` | **PASS** |
| Max `flux_vs_orig_max` | `<= 3.50` | `3.499` | **PASS** |
| Min Incorrect `donor_baa_margin_ms` | `>= 120.0 ms` | `133.41` ms | **PASS** |
| Max Audio `peak_abs` | `< 0.99` | `0.9898` | **PASS** |
| Incorrect Records Mislabeled `Ikhfa_Shafawi*` | `== 0` | `0` | **PASS** |
| Cross-Split `source_ayah` Overlap | `== 0` | `0` | **PASS** |
| Duplicate `donor_occurrence_id` or `(moshaf_id, source_ayah)` | `== 0` | `0` / `0` | **PASS** |

---

## 2. Task-Definition & Screening Status Breakdown

| Label | Task Pronunciation Class | Validation Status | Count | Class Share |
| --- | --- | --- | --- | --- |
| Correct | `Izhar_Shafawi` | `manual_review_borderline_acoustics` | 176 | 8.80% |
| Correct | `Izhar_Shafawi` | `screen_pass_pending_human_listen` | 1824 | 91.20% |
| Incorrect | `Inappropriate_Meem_Concealment_Nasalization` | `manual_review_borderline_acoustics` | 373 | 18.65% |
| Incorrect | `Inappropriate_Meem_Concealment_Nasalization` | `manual_review_muaalem_still_heard_izhar` | 172 | 8.60% |
| Incorrect | `Inappropriate_Meem_Concealment_Nasalization` | `screen_pass_pending_human_listen` | 1455 | 72.75% |

---

## 3. Editing-Artifact Parity vs. Genuine Tajweed Contrast

### 3.1 Editing-Artifact Parity (Should Remain Balanced Across Classes)
| Metric | Correct Mean | Correct Median | Incorrect Mean | Incorrect Median | Mann-Whitney p | Paired Wilcoxon p |
| --- | --- | --- | --- | --- | --- | --- |
| `jump_ratio_max` | 0.569 | 0.523 | 0.655 | 0.611 | 0.0 | 0.0 |
| `flux_p95_ratio_max` | 0.952 | 0.962 | 0.975 | 0.997 | 0.0014 | 0.0 |
| `flux_vs_orig_max` | 1.574 | 1.403 | 1.666 | 1.482 | 0.0002 | 0.0 |
| `gain_applied` | 1.03 | 1.02 | 0.943 | 0.925 | 0.0 | 0.0 |
| `left_phase_corr` | 0.715 | 0.737 | 0.662 | 0.673 | 0.0 | 0.0 |
| `right_phase_corr` | 0.712 | 0.74 | 0.648 | 0.651 | 0.0 | 0.0 |
| `proc_context_cer` | 0.031 | 0.011 | 0.029 | 0.0 | 0.4187 | 0.0003 |
| `rms_dbfs` | -18.519 | -18.03 | -18.639 | -18.16 | 0.2035 | 0.0 |
| `abs_delta_f0_semitones` | 0.223 | 0.134 | 0.403 | 0.262 | 0.0 | 0.0 |

### 3.2 Genuine Tajweed Acoustic Contrast (Should Differ Strongly Between Classes)
| Metric | Correct Mean | Correct Median | Incorrect Mean | Incorrect Median | Mann-Whitney p | Paired Wilcoxon p |
| --- | --- | --- | --- | --- | --- | --- |
| `donor_meem_dur_ms` | 163.492 | 169.69 | 515.989 | 516.44 | 0.0 | 0.0 |
| `meem_centroid_proc_hz` | 354.064 | 332.3 | 421.873 | 411.05 | 0.0 | 0.0 |
| `meem_band500_2000_proc` | 0.07 | 0.051 | 0.123 | 0.104 | 0.0 | 0.0 |
| `duration` | 7.125 | 5.765 | 7.477 | 6.119 | 0.0004 | 0.0 |

---

## 4. Rejection Log Summary (`15589` Total Rejected Candidates/Attempts)
| Top Rejection Reason | Count |
| --- | --- |
| `correct:clipping:peak=1.0000` | 2383 |
| `incorrect:low_nasal_energy:0.622` | 189 |
| `incorrect:low_nasal_energy:0.618` | 151 |
| `izhar_duration_out_of_range:40.1ms` | 128 |
| `incorrect:low_nasal_energy:0.681` | 123 |
| `incorrect:low_nasal_energy:0.639` | 120 |
| `izhar_duration_out_of_range:40.2ms` | 120 |
| `correct:context_corruption:orig_cer=0.3333,proc_cer=0.3333` | 111 |
| `incorrect:low_nasal_energy:0.677` | 107 |
| `izhar_duration_out_of_range:39.9ms` | 106 |
| `correct:context_corruption:orig_cer=0.1538,proc_cer=0.1538` | 106 |
| `incorrect:low_nasal_energy:0.679` | 103 |
| `incorrect:low_nasal_energy:0.644` | 93 |
| `incorrect:low_nasal_energy:0.703` | 89 |
| `incorrect:low_nasal_energy:0.664` | 86 |
| `incorrect:low_nasal_energy:0.706` | 86 |
| `incorrect:low_nasal_energy:0.674` | 82 |
| `incorrect:low_nasal_energy:0.613` | 78 |
| `izhar_duration_out_of_range:39.8ms` | 77 |
| `incorrect:low_nasal_energy:0.680` | 76 |
| `izhar_duration_out_of_range:40.0ms` | 70 |
| `incorrect:low_nasal_energy:0.576` | 70 |
| `incorrect:low_nasal_energy:0.579` | 66 |
| `incorrect:low_nasal_energy:0.635` | 60 |
| `incorrect:low_nasal_energy:0.508` | 57 |
