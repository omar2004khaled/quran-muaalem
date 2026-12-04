# Stage 3 — Training Readiness Audit & Final Architectural Decisions

> [!IMPORTANT]
> **Investigation Only:** Stage 4 (`2,000` pairs / `4,000` samples), Stage 3 prototype (`20` samples), and `D:\quran-muaalem` remain completely untouched.
>
> **Headline Readiness Verdict:** **CONDITIONALLY READY — Do NOT launch Run 1 until the Cross-Split Donor-Ayah Leakage, Unshifted/Borderline QA, Crop Sifat Fetch (`38` rows), Replay Caching, and `peft` + VRAM Smoke-Test Gates are completed.**

---

## 1. Stage 4 Data Quality Audit & Suitability Tiers (VERIFIED FACTS)

Cross-tabulating `validation_status` across all **`2,000` matched pairs** (`4,000` samples) in [stage4_pairs.csv](file:///E:/Muaalem_Tajweed_Dataset/metadata/stage4_pairs.csv) and inspecting [stage4_validation.py](file:///E:/Muaalem_Tajweed_Dataset/scripts/stage4_validation.py):

| Tier | Correct Status | Incorrect Status | Pairs | % | Current Splits (`tr / va / te`) | Run 1 Action |
|---|---|---|---:|---:|---|---|
| **Tier A (Clean Screened)** | `screen_pass_pending_human_listen` | `screen_pass_pending_human_listen` | **1,370** | **68.5%** | `1,095 / 147 / 128` | **USE FOR RUN 1** *(after stratified human listening QA on `60–100` pairs)* (`word=249`, `phrase=822`, `ayah=299`) |
| **Tier B1** | `screen_pass_pending_human_listen` | `manual_review_borderline_acoustics` | **290** | **14.5%** | `237 / 29 / 24` | **HOLD OUT** *(contains `48` hidden unshifted Incorrect cases!)* |
| **Tier B2** | `manual_review_borderline_acoustics` | `screen_pass_pending_human_listen` | **85** | **4.25%** | `71 / 4 / 10` | **HOLD OUT** *(splice-boundary Correct outlier)* |
| **Tier B3** | `manual_review_borderline_acoustics` | `manual_review_borderline_acoustics` | **83** | **4.15%** | `73 / 6 / 4` | **HOLD OUT** *(both sides acoustically borderline)* |
| **Tier C1** | `screen_pass_pending_human_listen` | `manual_review_muaalem_still_heard_izhar` | **164** | **8.20%** | `136 / 14 / 14` | **HUMAN ADJUDICATION REQUIRED** before training OR evaluation |
| **Tier C2** | `manual_review_borderline_acoustics` | `manual_review_muaalem_still_heard_izhar` | **8** | **0.40%** | `8 / 0 / 0` | **EXCLUDE / ADJUDICATE LAST** |
| **Total** | — | — | **2,000** | **100.0%** | `1,620 / 200 / 180` | — |

### 1.1 Critical Screening Code Finding in `stage4_validation.py` (VERIFIED FACT)

Inspecting `stage4_validation.py:254-275`:
- An Incorrect sample receives `manual_review_muaalem_still_heard_izhar` only in the `elif` branch *after* `if borderline:` (`flux_vs_orig_max > 2.8` or `jump_ratio_max > 1.1` or `|ΔF0| > 1.3 st`).
- Auditing `stage4_samples.csv` proves that **`48` of the `373` Incorrect samples labeled `manual_review_borderline_acoustics` ALSO failed `shifted_from_izhar`**.
- **True unshifted Incorrect count:** `172 + 48 =` **`220 / 2,000` (`11.00%`)** — all `220` require human listening verification (or exclusion from Run 1/benchmark) because they may represent either genuine weak-concealment donors or hard-to-detect genuine concealment.

### 1.2 Other Verified Dataset Properties Affecting Training

- **Hard Bitwise & Purity Guarantees Verified (`N=2,000` pairs):** Zero prefix/suffix int16 difference (`0 / 0`), `max_pair_rms_diff_db = 1.18 dB`, `min_donor_baa_margin_ms = 133.41 ms`, `max_peak_abs = 0.9898`, zero duplicate `donor_occurrence_id`, zero duplicate `(moshaf_id, source_ayah)`, zero Incorrect mislabeled `Ikhfa_Shafawi*`.
- **`prev_vowel` Imbalance:** `90.70%` `damma` (`1,814`), `9.15%` `kasra` (`183`), `0.15%` `fatha` (`3`) — directly mitigated by our Golden Replay `fatha`/`kasra` oversampling plan.
- **Length Profile:** Max duration `28.15 s` (`27` samples `> 25 s`, `109` `> 20 s`), mean `7.30 s`, p50 `5.96 s`.

---

## 2. CRITICAL FINDING — Cross-Split Donor-Ayah & Recording Leakage (VERIFIED FACTS)

While Stage 4 guaranteed **`0` `source_ayah` overlap** and **`0` reused `donor_occurrence_id`**, auditing `stage4_samples.csv` reveals **severe cross-split leakage through `donor_ayah` and `(moshaf_id, ayah)`**:

| Split Comparison | `source_ayah ∩ source_ayah` | `donor_ayah ∈ train.(src\|don)` | `src ∈ train.don` | **Pairs w/ ANY Ayah Overlap w/ `train`** | **Pairs w/ EXACT `(moshaf_id, ayah)` Recording Overlap w/ `train`** |
|---|---:|---:|---:|---:|---:|
| **`val` (`200` pairs) vs `train`** | `0` | `199` | `141` | **`199 / 200` (`99.5%`)** | **`104 / 200` (`52.0%`)** *(only 96 recording-clean)* |
| **`test` (`180` pairs) vs `train`** | `0` | `180` | `130` | **`180 / 180` (`100.0%`)** | **`113 / 180` (`62.8%`)** *(only 67 recording-clean)* |
| **`val` vs `test`** | `0` | *96 shared `donor_ayah`s* | `18 val.src∩te.don` / `20 te.src∩va.don` | — | `2 val.src∩te.don` / `4 te.src∩va.don` / `22 don∩don` |
| **Stage 3 Prototype (`10` pairs)** | — | — | — | `9/10` proto `src` & `17/17` proto `don` ∈ Stage 4 `train` | Do **NOT** use Stage 3 prototype as an unseen holdout! |

### Why Did This Happen & How Do We Fix It Cleanly? (VERIFIED GRAPH TOPOLOGY + PROPOSED FIX)

- **Why:** Verified `ikhfaa` donor Ayahs (`مْ + ب`) are concentrated in **`295` unique `donor_ayah`s** across the Quran (e.g., `5:48` and `5:42` each supply `36` Incorrect donors across reciters). At pure Quranic-Ayah graph level (`src ↔ don`), **`1,993 / 2,000` pairs collapse into 1 connected component**, so grouping purely by Ayah text across reciters cannot isolate 2,000 pairs cleanly.
- **HOWEVER, at `(moshaf_id, ayah)` recording level, the graph cleanly fractures into `959` small connected components (largest component = only `61` pairs)!** And all `20` reciters have disjoint donor & source moshafs (`source_reader == donor_reader` 100%).
- **PROPOSED NON-DESTRUCTIVE REMEDIATION (Create `metadata/stage4_splits_v2_leakfree.csv` without modifying WAVs or frozen Stage 4 CSVs):**
  Use a **Two-Pronged Leak-Free Evaluation Protocol**:
  1. **Primary Benchmark — Speaker-Disjoint + Recording-Disjoint Split (`stage4_splits_v2_leakfree.csv`):**
     Hold out **4 complete unseen reciters** cleanly stratified by style/sample count (e.g., `2` unseen reciters for `val` [~195–210 pairs] and `2` unseen reciters for `test` [~180–205 pairs], e.g. from `{1: 150, 2: 146, 19: 130, 5: 122, 9: 117, 13: 114, 27: 110, 11: 106, 12: 99, 3: 96, 7: 87}` while keeping single-style reciters like `25: hadr` or multi-speed `0: Husari` balanced or explicitly evaluated). Because donors are strictly same-moshaf, reciter holdout immediately achieves:
     - **`0%` Speaker leakage**
     - **`0%` `(moshaf_id, ayah)` recording leakage**
     - **Zero discarded Stage 4 pairs (`100%` retention)**
  2. **Secondary Validation Check (Recording-Disjoint Within-Reciter Subset + Unseen-Ayah Natural Benchmark):**
     Track both `(a)` synthetic generalization on unseen reciters AND `(b)` the **`500`-clip unedited Natural Tajweed Benchmark** drawn from the **`1,990` completely unseen Ayahs** (`0%` Ayah overlap, `0%` recording overlap, testing true Izhar specificity and real Ikhfa Shafawi/Haqiqi recall).
     *(Optionally, if an Ayah-text-disjoint synthetic check is also desired, either report the subset of held-out-reciter pairs whose `source_ayah` AND `donor_ayah` do not appear anywhere in `train` +/or build ~100 unseen-Ayah validation pairs later if needed.)*

---

## 3. Recommended Training Configuration (Summary for Decision #3)

Grounded directly in audited `config.json`, `model.safetensors`, Dhal-Zay findings, Stage 4 duration statistics, and local GPU constraints:

| Hyperparameter / Setting | Recommended Value (Run 1) | Verified Basis / Reasoning |
|---|---|---|
| **Base Checkpoint** | `obadx/muaalem-model-v3_2` | Unmodified local HF cache (`605.75M` params) |
| **Adapter Architecture** | **LoRA `rank = 16`**, `lora_alpha = 32`, `lora_dropout = 0.05`, `bias = "none"`, `task_type = None` | Scaling factor `alpha/r = 2.0` matches standard Conformer LoRA dynamics; `task_type=None` avoids causal-LM `input_ids` assumptions |
| **LoRA Target Modules** | `["linear_q", "linear_k", "linear_v", "linear_out"]` across **all 24 encoder layers** + **`adapter.layers.0.self_attn`** (`3,276,800` LoRA params) | Adapts global acoustic-vs-prior attention at every depth (incl. post-downsample adapter attention); avoids bloating trainable capacity across 11M FFN params on ~2.5K pairs |
| **CTC Output Heads** | **All 11 heads in `level_to_lm_head` unfrozen** (`76,875` params) | Re-calibrates `'م'`/`'۾'`/`'ں'` and `between`/`rikhw` boundaries alongside encoder LoRA (`Total Trainable = 3,353,675` = **`0.554%`**) |
| **Attention Window** | **Original global self-attention (NO forced local window)** | Verified `Wav2Vec2BertSelfAttention` has no local window; Dhal-Zay showed tight crops destroy CTC decoding |
| **CTC Stability Config Overrides** | `ctc_zero_infinity = True`, `ctc_loss_reduction = "mean"`, `layerdrop = 0.0`, `mask_time_prob = 0.0`, `mask_feature_prob = 0.0` | `config.json` defaults `ctc_zero_infinity=False` — overriding prevents NaN if any short sequence triggers length spikes; SpecAugment disabled on splice boundaries in Run 1 |
| **Training Objective** | Standard `Wav2Vec2BertForMultilevelCTC` weighted 11-head CTC loss (`phonemes=0.40`, `shidda=0.0605`, `tafkheem=0.0605`, other 8=`0.059875`) | Paired `[Correct_i, Incorrect_i]` batching provides natural contrastive signal without modifying loss equations or adding unlocalized binary heads |
| **Data Filter (Run 1)** | **Tier-A (`screen_pass_pending_human_listen` both sides)** under leak-free `v2` split (`~1,095–1,100` train pairs = `~2,190–2,200` synthetic clips) + **`2,800` Golden Replay** (`1:1`) | Excludes `220` unshifted Incorrect + `380–458` borderline pairs until human-adjudicated |
| **Optimizer & Schedule** | `AdamW` (`weight_decay=0.01`, `betas=(0.9, 0.999)`), **differential LR: `1e-4` (LoRA) / `3e-4` (11 CTC heads)**, cosine decay, `10%` linear warmup, grad clip `1.0` | Higher LR on tiny linear heads (`76.8K`) lets CTC boundaries move smoothly while `1e-4` prevents encoder drift |
| **Batching & Precision** | Effective batch = **`16`** (`4` matched pairs [`8` syn] + `8` Golden Replay), **`bfloat16` mixed precision** (CTC loss auto-cast to `fp32` by `modeling_multi_level_ctc.py`), **`gradient_checkpointing_enable()`** | Matched-pair balancing ensures every step contrasts identical prefix/suffix context with natural speech replay |
| **Duration & Hardware Execution** | **Local RTX 3060 (`6.00 GiB`, `bf16=True`):** `micro_batch_size=1–2` + `grad_accum=8–16`, length-bucketed sampler, **`max_duration <= 20.0 s`** (`97.3%` coverage) *(OR uncropped `28.15 s` on `16–24 GB` GPU)* | Global attention on `28.15 s` (`1,408` frames) risks OOM on `6.00 GiB`; smoke-test `20 s` vs `28.15 s` first |
| **Epochs & Model Selection** | `5` max epochs (eval every `0.5` epoch), **early stop on combined validation score**: Synthetic `val` Macro-F1 (strict `'۾۾۾'`+`rikhw` & Izhar `'م'`+`between`) gated by Natural `val` PER (`<= +0.5%` regression) and Noon `'ںںں'` / Ikhfa `'۾۾۾'` retention (`<= 1.0%` drop) | Prevents overfitting to synthetic splice artifacts |

---

## 4. Mandatory Pre-Training Readiness Checklist (Complete Before Run 1)

| Gate | Requirement | Specific Action Before Run 1 | Verification Criterion |
|---:|---|---|---|
| **1** | **Human Listening QA** | Listen to a stratified spot-check of `60–100` Tier-A pairs (`stage4_listening_dashboard.html`) AND adjudicate the `172 + 48 = 220` unshifted Incorrect samples + sample of Tier-B borderline pairs | Signed-off clean pair allowlist; zero unverified `still_heard_izhar` items in `train` or `test` |
| **2** | **Fix Cross-Split Donor Leakage** | Generate non-destructive `metadata/stage4_splits_v2_leakfree.csv` using reciter-disjoint holdout (plus optional unseen-Ayah natural suite), strictly excluding all Stage 3 prototype Ayahs | `0%` cross-split speaker & `(moshaf_id, ayah)` overlap verified by script |
| **3** | **Build 100%-Verified 11-Level Target Manifest** | Fetch metadata-only `phonemes` + `sifat` columns (`< 10 MB`) for the `38` mismatched rows (`source_parquet_file`, `row_group`, `row_in_rg`), construct `crop_phonemes` (`'م'` vs `'۾۾۾'`) + `sifat` (`between` vs `rikhw`) for all 11 heads | `4,000 / 4,000` (`100%`) chunk parity & `MultiLevelTokenizer` roundtrip verified |
| **4** | **Build & Cache Golden Replay + Natural Eval Pools** | Sample `2,800` training replay clips + `500` natural evaluation clips from `ikhfaa`-mode moshafs (`~1–2.5 GB` selective Parquet fetch via `hf_parquet_io.py`) | Hard assertions: `0` Ayah / speaker / segment overlap with `val`/`test`/`proto` |
| **5** | **Environment & RTX 3060 VRAM Smoke Test** | Install `peft` in the CUDA PyTorch 3.13 env; run a dry-run forward+backward pass (`bf16`, gradient checkpointing, `ctc_zero_infinity=True`, `PeftModel` with dict `labels`) at `16 s`, `20 s`, `28.15 s` | Confirm `< 5.2 GiB` peak VRAM on RTX 3060 (or trigger cloud `16–24 GB` GPU if needed) |
| **6** | **Author Training & Dual-Evaluation Harness** | Implement clean standalone training + dual evaluation script under `E:\Muaalem_Tajweed_Dataset\scripts\` logging all metrics (strict & binary detection, per-level, per-`next_letter`, per-`prev_vowel`, natural regression) | Dry-run unit tests pass; **`D:\quran-muaalem` git status remains completely unmodified** |

---

## 5. Final 4-Point Investigation Decision

1. **Can we fine-tune using existing CTC/Sifat targets?**
   **YES — VERIFIED FEASIBLE (`4,000 / 4,000` samples).** Map `Correct` (`Izhar_Shafawi`) to canonical `'م'` (`phonemes`) + `between` (`shidda_or_rakhawa`), and map `Incorrect` (`Inappropriate_Meem_Concealment_Nasalization`, `ikhfaa`-mode donors) to **`'۾۾۾'` (`phonemes`, `id=40`) + `rikhw` (`shidda_or_rakhawa`, `id=3`)**, leaving all other 9 Sifat heads (including `ghonna = maghnoon`) and all context chunks unchanged. Keep **acoustic target semantics** strictly separated from **Tajweed rule naming** at inference (`explain.py` & Layer-2 rule interpretation).
2. **Do we need an additional training objective?**
   **NO for Run 1.** Existing 11-head multi-level CTC loss + matched-pair mini-batching (`[Correct_i, Incorrect_i]`) already provides paired contrastive supervision without extra heads or loss-scale tuning. Reserve a **training-time-only** localized target-window (`[f0, f1]`) penalty on `phonemes`/`shidda` solely as a Run 2 contingency if recall before Ikhfa-Haqiqi letters (`ف/ت/ك/ق`) or on long `ayah_level` segments falls `< 90%`.
3. **What exact training configuration do you recommend?**
   `obadx/muaalem-model-v3_2` + **`LoRA r=16`, `alpha=32`, `dropout=0.05`** on `["linear_q", "linear_k", "linear_v", "linear_out"]` across **all 24 encoder Conformer layers + `adapter.layers.0.self_attn`** (`3,276,800` LoRA params) + **all 11 unfrozen `level_to_lm_head` heads** (`76,875` params) = **`3,353,675` trainable parameters (`0.554%`)**; **original global attention (no local window)**; `ctc_zero_infinity=True`; `AdamW` (`lr=1e-4` LoRA / `3e-4` heads, cosine decay, `10%` warmup); **50% Tier-A synthetic pairs / 50% Golden Replay** (`2,800` clips across Izhar [`fatha`/`kasra`-enriched], canonical Ikhfa `'۾۾۾'`, Noon Ikhfa `'ںںں'`, Idgham `'مممم'`, Iqlab, and general speech); `bf16` + gradient checkpointing, `<= 20 s` on local `6.00 GiB` RTX 3060 (or uncropped on `16–24 GB` GPU).
4. **What must be completed before the first training run?**
   Complete all 6 readiness gates above — specifically: **(1)** human listening QA & adjudication of the `220` unshifted Incorrect + borderline pairs, **(2)** generating the leak-free `stage4_splits_v2_leakfree.csv` split fixing the **`99.5%` val / `100.0%` test donor-Ayah overlap** and `52.0%`/`62.8%` recording overlap, **(3)** building the `4,000/4,000` 11-level target manifest resolving the `38` Sifat alignment rows, **(4)** caching the `2,800` Golden Replay + `500` natural benchmark clips with zero-overlap assertions, **(5)** installing `peft` and running the RTX 3060 `bf16` VRAM smoke test, and **(6)** implementing the standalone training/evaluation harness outside `D:\quran-muaalem`.
