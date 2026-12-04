# Stage 3 — Fine-Tuning Architecture Investigation (`obadx/muaalem-model-v3_2`)

> [!IMPORTANT]
> **Investigation Only — Zero Modifications Made:** No model weights were modified, no fine-tuning was executed, no packages were installed, `D:\quran-muaalem` remains completely clean, and all Stage 3 / Stage 4 datasets and artifacts remain untouched.
>
> **Epistemic Tagging Used Throughout:**
> - **VERIFIED FACT:** Directly observed in `D:\quran-muaalem` source code, Hugging Face snapshot files (`config.json`, `preprocessor_config.json`, `vocab.json`, `model.safetensors`), `quran_transcript` runtime execution, Stage 4 CSV/JSON data, or local hardware/environment checks.
> - **PROPOSED APPROACH:** Engineering recommendation grounded in the verified facts, with explicit reasoning.

## Related Audited Artifacts & Source Files
- Modeling architecture: [modeling_multi_level_ctc.py](file:///D:/quran-muaalem/src/quran_muaalem/modeling/modeling_multi_level_ctc.py)
- Configuration class: [configuration_multi_level_ctc.py](file:///D:/quran-muaalem/src/quran_muaalem/modeling/configuration_multi_level_ctc.py)
- Multi-level tokenizer: [multi_level_tokenizer.py](file:///D:/quran-muaalem/src/quran_muaalem/modeling/multi_level_tokenizer.py)
- Vocabulary builder: [vocab.py](file:///D:/quran-muaalem/src/quran_muaalem/modeling/vocab.py)
- Inference & phoneme chunking: [inference.py](file:///D:/quran-muaalem/src/quran_muaalem/inference.py)
- CTC greedy decode & Sifat alignment: [decode.py](file:///D:/quran-muaalem/src/quran_muaalem/decode.py)
- Explanation / diff report logic: [explain.py](file:///D:/quran-muaalem/src/quran_muaalem/explain.py)
- Cached HF checkpoint directory: `D:\.cache\huggingface\hub\models--obadx--muaalem-model-v3_2\snapshots\01a1ef9fbe40d144ef845101e89ff924aed3fef5` (`config.json`, `preprocessor_config.json`, `vocab.json`, `model.safetensors`)

---

## 1. Executive Summary

- **VERIFIED FACT:** `obadx/muaalem-model-v3_2` (`Wav2Vec2BertForMultilevelCTC`) has **`605,754,251`** total parameters across **`816`** tensors (`float32`), structured as a 160→1024 `feature_projection`, **24 structurally identical global Conformer layers** (`580,326,912` params, `95.802%`), a stride-2 **downsampling adapter block** (`25,185,280` params, `4.158%`) containing a **25th global `self_attn` + `ffn` module**, and **11 parallel linear CTC heads** (`76,875` params, `0.013%`).
- **VERIFIED FACT:** `Wav2Vec2BertSelfAttention.forward` uses full-sequence global self-attention with Shaw `relative_key` embeddings (`left_max_position_embeddings=64`, `right_max_position_embeddings=8`) and **zero local/sliding attention window**.
- **VERIFIED FACT:** Of the 11 CTC heads, **`ghonna` and 8 other Sifat heads do not distinguish** Izhar Shafawi from concealed labial Meem (`ghonna = maghnoon` for all Meem types). **Only two heads carry discriminative signal**: `phonemes` (`'م'` `[id=24]` vs. `'۾۾۾'` `[id=40]`) and `shidda_or_rakhawa` (`[بين الشدة والرخاوة]` `[id=2]` vs. `[رخو]` `[id=3]`).
- **VERIFIED FACT:** On Stage 4's `4,000` samples, unmodified Muaalem achieves strong acoustic contrast (`100.0%` Izhar `'م'` on Correct, `0.0%` `'۾'`), yet emits explicit `'۾'` on only **`8.80%`** (`176 / 2,000`) of Incorrect samples because global attention overrides acoustic cues using the following Arabic consonant (`90.6%`→`'ںںں'` before `'ف'`, `73.1%`→`'مم'`/`'ممم'` before `'أ'`).
- **VERIFIED FACT:** Existing Dhal-Zay artifacts in `D:\quran-muaalem` (`codex/zay-dhal-research-bundle`) contain only an experimental 2-row phoneme logit adapter (`scripts/train_zay_dhal_adapter.py`) and context-window audit; **no v4 LoRA training script exists in this workspace**, and `peft` is **not yet installed** in any local Python environment.
- **PROPOSED APPROACH:** Adapt the v4 LoRA strategy cleanly via a standalone training pipeline (`E:\Muaalem_Tajweed_Dataset\scripts\`) using `LoRA r=16` (`alpha=32`) across all 24 encoder `self_attn.{linear_q,k,v,out}` blocks + the adapter `self_attn` (`3,276,800` LoRA params) plus all **11 unfrozen CTC heads** (`76,875` params) = **`3,353,675` trainable parameters (`0.554%`)**, keeping full global attention intact and anchoring pretrained behavior with unedited Golden Replay.

---

## 2. Architecture Inspection: All 24 Encoder Layers, Adapter & 11 CTC Heads (VERIFIED FACTS)

### 2.1 Front-End & Global Parameter Breakdown

From `preprocessor_config.json`, `config.json`, and direct `model.safetensors` header parsing (`2,423,124,012` bytes, `816` tensors):

1. **Acoustic Front-End (`SeamlessM4TFeatureExtractor`):**
   - Sampling rate: `16,000 Hz` mono.
   - `num_mel_bins = 80`, `stride = 2` (stacks 2 adjacent 10 ms mel frames into `160`-dim vectors at **`20 ms` / frame**).
   - Output feature sequence length $T_{\text{feat}} \approx \lfloor T_{\text{mel}} / 2 \rfloor$.
2. **`wav2vec2_bert.feature_projection` (`165,184` params — `0.027%`):**
   - `layer_norm`: `160` weight + `160` bias (`320`).
   - `projection`: Linear `(160 → 1024)` + bias (`163,840 + 1,024 = 164,864`).
3. **`wav2vec2_bert.encoder.layers.0..23` (`580,326,912` params — `95.802%`):**
   - **24 structurally identical Conformer layers** (`32` tensors each, `24,180,288` params/layer).
4. **`wav2vec2_bert.adapter` (`25,185,280` params — `4.158%`):**
   - Active (`add_adapter = true`, `num_adapter_layers = 1`, `adapter_kernel_size = 3`, `adapter_stride = 2`, `adapter_act = "relu"`, `use_intermediate_ffn_before_adapter = false`).
   - Applies stride-2 temporal downsampling (padding `= kernel_size // 2 = 1`), yielding output logit rate **$\approx 40\text{ ms}$ per frame (`25 Hz`)** via `_get_feat_extract_output_lengths`.
   - **Crucial architectural discovery:** `adapter.layers.0` is NOT just a tiny pooling layer — it includes two `(2048, 1024, 3)` convs (`self_attn_conv` and `residual_conv`), a full 16-head **`self_attn.{linear_q, linear_k, linear_v, linear_out}`** block (`(1024, 1024)` each), and an **`ffn` (`1024 → 4096 → 1024`)**. Note: `adapter.layers.0.self_attn` has no `distance_embedding`.
5. **`level_to_lm_head` (`76,875` params — `0.013%`):**
   - `nn.ModuleDict` of 11 parallel linear layers mapping `dropout(hidden_states)` `(B, T_out, 1024)` to per-level logits.

| Component Group | Submodule Prefix | Tensors | Exact Parameters | % of Model |
|---|---|---:|---:|---:|
| Feature Projection | `wav2vec2_bert.feature_projection.*` | 4 | 165,184 | 0.027% |
| **Encoder Conformer Blocks (×24)** | `wav2vec2_bert.encoder.layers.0..23.*` | **768** | **580,326,912** | **95.802%** |
| Downsampling Adapter Block (×1) | `wav2vec2_bert.adapter.layers.0.*` | 22 | 25,185,280 | 4.158% |
| Multi-Level CTC Heads (×11) | `level_to_lm_head.*` | 22 | 76,875 | 0.013% |
| **Total (`obadx/muaalem-model-v3_2`)** | — | **816** | **605,754,251** | **100.000%** |

---

### 2.2 Internal Anatomy of Each Encoder Layer (`layers.0` through `layers.23`)

Verified across all 24 layers (`layer_counts = {0: 32, ..., 23: 32}`, identical suffix/shape structure verified programmatically):

| Order in Conformer Block | Tensor / Submodule Path (`layers.{i}.*`) | Weight Shape | Params (W + B) | Functional Role & LoRA Eligibility |
|---|---|---|---:|---|
| 1. First Macaron FFN Norm | `ffn1_layer_norm.{weight,bias}` | `(1024,)` | 2,048 | Pre-norm for `ffn1` |
| 1a. FFN1 Up-Projection | `ffn1.intermediate_dense` | `(4096, 1024)` + `(4096,)` | 4,198,400 | `swish` expansion (`1024 → 4096`) — `nn.Linear` |
| 1b. FFN1 Down-Projection | `ffn1.output_dense` | `(1024, 4096)` + `(1024,)` | 4,195,328 | Projection (`4096 → 1024`) — `nn.Linear` |
| 2. Self-Attention Norm | `self_attn_layer_norm.{weight,bias}` | `(1024,)` | 2,048 | Pre-norm for global MHSA |
| 2a. Attention Query (`Q`) | `self_attn.linear_q` | `(1024, 1024)` + `(1024,)` | 1,049,600 | 16 heads × 64d — **Primary LoRA target** |
| 2b. Attention Key (`K`) | `self_attn.linear_k` | `(1024, 1024)` + `(1024,)` | 1,049,600 | 16 heads × 64d — **Primary LoRA target** |
| 2c. Attention Value (`V`) | `self_attn.linear_v` | `(1024, 1024)` + `(1024,)` | 1,049,600 | 16 heads × 64d — **Primary LoRA target** |
| 2d. Attention Output (`O`) | `self_attn.linear_out` | `(1024, 1024)` + `(1024,)` | 1,049,600 | Concatenation projection — **Primary LoRA target** |
| 2e. Shaw Relative Key Table | `self_attn.distance_embedding` | `(73, 64)` | 4,672 | Clipped relative distance `(64 + 8 + 1 = 73)` (`nn.Embedding`) |
| 3. Conformer Conv Norm | `conv_module.layer_norm.{weight,bias}` | `(1024,)` | 2,048 | Pre-norm for Conv module |
| 3a. Pointwise Conv1 + GLU | `conv_module.pointwise_conv1` | `(2048, 1024, 1)` | 2,097,152 | Gated Linear Unit (`Conv1d`, kernel 1) |
| 3b. Depthwise Temporal Conv | `conv_module.depthwise_conv` | `(1024, 1, 31)` | 31,744 | Local acoustic motif (`31` frames @ 20 ms ≈ `620 ms` RF/layer) |
| 3c. Depthwise Norm | `conv_module.depthwise_layer_norm` | `(1024,)` | 2,048 | LayerNorm inside Conv block |
| 3d. Pointwise Conv2 | `conv_module.pointwise_conv2` | `(1024, 1024, 1)` | 1,048,576 | Output projection (`Conv1d`, kernel 1) |
| 4. Second Macaron FFN Norm | `ffn2_layer_norm.{weight,bias}` | `(1024,)` | 2,048 | Pre-norm for `ffn2` |
| 4a. FFN2 Up-Projection | `ffn2.intermediate_dense` | `(4096, 1024)` + `(4096,)` | 4,198,400 | `swish` expansion (`1024 → 4096`) — `nn.Linear` |
| 4b. FFN2 Down-Projection | `ffn2.output_dense` | `(1024, 4096)` + `(1024,)` | 4,195,328 | Projection (`4096 → 1024`) — `nn.Linear` |
| 5. Block Final Norm | `final_layer_norm.{weight,bias}` | `(1024,)` | 2,048 | Post-Conformer LayerNorm |
| **Total Per Layer** | **32 tensors** | — | **24,180,288** | **`× 24 = 580,326,912`** |

---

### 2.3 Complete Inventory of All 11 CTC Heads & Loss Weights (VERIFIED FACTS)

All 11 heads use CTC blank token `"[PAD]" = 0` (`pad_token_id = 0`), sit in parallel over `hidden_states` (`dim = 1024`) in `Wav2Vec2BertForMultilevelCTC.level_to_lm_head`, and sum to `1.000000` loss weight in `config.json`:

| # | Head Name (`level_to_lm_head.*`) | Vocab Size | Params (`W+b`) | `loss_weight` | Exact Token Vocabulary & IDs (`vocab.json`) | Tajweed / Phonetic Purpose |
|---:|---|---:|---:|---:|---|---|
| 1 | `phonemes` | **43** | **44,075** | **0.400000** | `[PAD]: 0` + **42 Arabic phoneme tokens** (consonants, vowels, madd `'ا'/'ۥ'/'ۦ'`, qalqalah `'ڇ'`, nasal concealed `'۾': 40`, `'ں': 39`, sakt `'ۜ'`, imala `'۪'`, shadda `'ؙ'`) | Primary character-level phonetic transcription & Tajweed realization |
| 2 | `shidda_or_rakhawa` | **4** | **4,100** | **0.060500** | `0: [PAD]`, `1: [شديد]` (`shadeed`), `2: [بين الشدة والرخاوة]` (`between`), `3: [رخو]` (`rikhw`) | Manner / airflow constriction — **DISCRIMINATES Izhar (`between`) vs. concealed Meem (`rikhw`)** |
| 3 | `tafkheem_or_taqeeq` | **4** | **4,100** | **0.060500** | `0: [PAD]`, `1: [مفخم]` (`mofakham`), `2: [مرقق]` (`moraqaq`), `3: [أدنى المفخم]` (`low_mofakham`) | Emphatic vs. light articulation (also separates `'ںںں'` heavy before `'ق'/'ط'` from labial `'م'/'۾'`) |
| 4 | `ghonna` | **3** | **3,075** | **0.059875** | `0: [PAD]`, `1: [مغن]` (`maghnoon`), `2: [لا غنة]` (`not_maghnoon`) | Nasal resonance (`[مغن]` for **ALL** `'م'`, `'۾۾۾'`, `'مممم'`, `'ںںں'`) |
| 5 | `hams_or_jahr` | 3 | 3,075 | 0.059875 | `0: [PAD]`, `1: [همس]`, `2: [جهر]` | Voicing vs. breathiness (`jahr` for Meem) |
| 6 | `itbaq` | 3 | 3,075 | 0.059875 | `0: [PAD]`, `1: [منفتح]`, `2: [مطبق]` | Tongue-palate adhesion (`monfateh` for Meem) |
| 7 | `safeer` | 3 | 3,075 | 0.059875 | `0: [PAD]`, `1: [صفير]`, `2: [لا صفير]` | Sibilance (`ص/ز/س`; `no_safeer` for Meem) |
| 8 | `qalqla` | 3 | 3,075 | 0.059875 | `0: [PAD]`, `1: [مقلقل]`, `2: [لا قلقلة]` | Echoing release (`قطبجد`; `not_moqalqal` for Meem) |
| 9 | `tikraar` | 3 | 3,075 | 0.059875 | `0: [PAD]`, `1: [مكرر]`, `2: [لا تكرار]` | Trilling (`ر`; `not_mokarar` for Meem) |
| 10 | `tafashie` | 3 | 3,075 | 0.059875 | `0: [PAD]`, `1: [متفشي]`, `2: [لا تفشي]` | Air spreading (`ش`; `not_motafashie` for Meem) |
| 11 | `istitala` | 3 | 3,075 | 0.059875 | `0: [PAD]`, `1: [مستطيل]`, `2: [لا إستطالة]` | Lateral elongation (`ض`; `not_mostateel` for Meem) |
| — | **Total (`level_to_lm_head`)** | — | **76,875** | **1.000000** | — | — |

#### Full `phonemes` Vocabulary (`vocab.json`, size = 43)
```text
0:[PAD]   1:ء   2:ب   3:ت   4:ث   5:ج   6:ح   7:خ   8:د   9:ذ  10:ر  11:ز  12:س  13:ش
14:ص    15:ض  16:ط  17:ظ  18:ع  19:غ  20:ف  21:ق  22:ك  23:ل  24:م  25:ن  26:ه  27:و
28:ي    29:ا  30:ۦ  31:ۥ  32:َ  33:ُ  34:ِ  35:۪  36:ـ  37:ٲ  38:ڇ  39:ں  40:۾  41:ۜ  42:ؙ
```
Note: Notice how `configuration_multi_level_ctc.py` docstring gave an illustrative `44`, whereas the actual pretrained `obadx/muaalem-model-v3_2` `config.json` and `vocab.json` have **`43`** phoneme tokens (`0..42`, `weight shape = (43, 1024)`).

### 2.4 Forward Loss & Decoding Mechanics (VERIFIED FACTS)

- **Multi-level CTC Forward (`modeling_multi_level_ctc.py:98-137`):**
  - `input_lengths = self._get_feat_extract_output_lengths(attention_mask.sum([-1])).to(torch.long)` computes exact downsampled frame counts after the stride-2 adapter.
  - Each level masks `-100` padding via `labels_mask = labels[level] >= 0`, casts `log_softmax` to **`torch.float32`** (safe under `bf16` mixed precision), disables cuDNN (`torch.backends.cudnn.flags(enabled=False)`), and accumulates `level_to_loss_weight[level] * F.ctc_loss(..., blank=0, reduction=self.config.ctc_loss_reduction, zero_infinity=self.config.ctc_zero_infinity)`.
  - **CRITICAL CONFIG TRAP (`config.json`):** `ctc_zero_infinity` is **`false`** in the saved `config.json`! Any short-audio / mismatched batch sample where `input_lengths < target_lengths + repeats` would produce `inf`/`NaN` gradients unless overridden to `ctc_zero_infinity = True` at training time.
  - Also in `config.json`: `layerdrop = 0.0`, `mask_time_prob = 0.0`, `mask_feature_prob = 0.0`, `final_dropout = 0.1`, `conformer_conv_dropout = 0.1`.
  - `Wav2Vec2BertForMultilevelCTC.supports_gradient_checkpointing` is **`True`**, and its MRO includes Hugging Face's `PeftAdapterMixin`.
- **Decoding & Upstream Latent Bug (`decode.py:468-544`, `inference.py:166-190`):**
  - `Muaalem.__call__` runs greedy CTC decode on `phonemes` first (`phonemes_level_greedy_decode`), groups phonemes into chunks via `chunck_phonemes` (one chunk = one Sifat slot), and calls `multilevel_greedy_decode`.
  - When a Sifat head emits fewer/different tokens than `len(chunked_phonemes)` and `len(pred_chunks) <= len(ref_chunks)`, `decode.py:525` has an upstream line (`new_probs = ref_aligned_ids[phonemes_mask]`) that stores integer token IDs into `.prob` (and omits gaps as `[PAD]`), observed on `18/20` Stage 3 prototype batches. We must preserve `decode.py` unmodified and ensure our evaluation scripts handle raw logits / CTC posterior probabilities alongside `MuaalemOutput`.

---

## 3. Phoneme & Sifat Representation of Meem + Baseline Discrimination Audit

### 3.1 How `quran_transcript` Represents Every Meem & Noon Nasal State (VERIFIED FACTS)

Executed directly with `quran_transcript.quran_phonetizer(..., remove_spaces=True)` and `chunck_phonemes(...)`:

| Rule / Realization | Uthmani Example | `meem_mokhfah` | Phonetized Target Token | Chunk Slot | `shidda_or_rakhawa` | `ghonna` | `hams_or_jahr` / `tafkheem` |
|---|---|---|---|---|---|---|---|
| **Izhar Shafawi** (`مْ + و/ف/ل/أ/...`) | `ٱلْحَمْدُ لِلَّهِ` | `ikhfaa` or `meem` | `'م'` (1× `id=24`) | `['م']` | **`between`** (`id=2`) | `maghnoon` (`id=1`) | `jahr` / `moraqaq` |
| **Canonical Ikhfa Shafawi** (`مْ + ب`) | `ذَٰلِكُم بَلَآءٌۭ` | **`ikhfaa`** (24 moshafs) | **`'۾۾۾'`** (3× `id=40`) | `['۾۾۾']` | **`rikhw`** (`id=3`) | `maghnoon` (`id=1`) | `jahr` / `moraqaq` |
| **Canonical Ikhfa Shafawi** (`مْ + ب`) | `أَنۢبِئْهُم بِأَسْمَآئِهِمْ` | `meem` (3 moshafs) | `'ممم'` (3× `id=24`) | `['ممم']` | `between` (`id=2`) | `maghnoon` (`id=1`) | `jahr` / `moraqaq` |
| **Iqlab** (`نۢ + ب`) | `مِنۢ بَعْدِ` | `ikhfaa` | `'۾۾۾'` (3× `id=40`) | `['۾۾۾']` | `rikhw` (`id=3`) | `maghnoon` (`id=1`) | `jahr` / `moraqaq` |
| **Idgham Shafawi** (`مْ + مّ`) | `لَهُم مَّغْفِرَةٌ` | either | `'ممممَ'` (or `'مممم'`) | `['ممممَ']` | `between` (`id=2`) | `maghnoon` (`id=1`) | `jahr` / `moraqaq` |
| **Mushaddad Meem** (`مّ`) | `ثُمَّ` | either | `'ممم'` (3× `id=24`) | `['ممم']` | `between` (`id=2`) | `maghnoon` (`id=1`) | `jahr` / `moraqaq` |
| **Noon Ikhfa Haqiqi** (`ن + ف/ق/...`) | `أَنفُسَهُمْ` / `مِن قَبْلُ` | either | `'ںںں'` (3× `id=39`) | `['ںںں']` | `rikhw` (`id=3`) | `maghnoon` (`id=1`) | `jahr` / varies (`moraqaq` or `mofakham`) |

**Key Structural Findings (`chunck_phonemes` verified):**
1. **`ghonna` cannot distinguish Izhar from concealed Meem:** `ghonna = maghnoon` (`1`) for Izhar `'م'`, concealed `'۾۾۾'`, geminated `'ممم'`, AND `'ںںں'`.
2. **Only 2 heads discriminate:** `phonemes` (`'م'` vs `'۾۾۾'`) and `shidda_or_rakhawa` (`between` vs `rikhw`). All other 9 Sifat heads on a light labial Meem remain identical (`maghnoon`, `jahr`, `moraqaq`, `monfateh`, `no_safeer`, `not_moqalqal`, `not_mokarar`, `not_motafashie`, `not_mostateel`).
3. **`chunck_phonemes` preserves 1-to-1 chunk correspondence:** Replacing standalone `'م'` with `'۾۾۾'` in `chunck_phonemes("عَلَيهِموَلا") -> ['عَ','لَ','ي','هِ','م','وَ','ل','ا']` yields `['عَ','لَ','ي','هِ','۾۾۾','وَ','ل','ا']` — exact length `8 == 8`, and standalone chunk `'م'` holds for **`4,000 / 4,000` (`100.0%`)** of Stage 4 samples!

### 3.2 Why Unmodified Muaalem Cannot Reliably Detect Inappropriate Concealment (VERIFIED FACTS Across All 4,000 Stage 4 Samples)

Even though Stage 4 exhibits strong genuine acoustic separation between Correct and Incorrect (`donor_meem_dur_ms`: median `169.69 ms` vs. `516.44 ms`; `meem_centroid_proc_hz`: `332.3 Hz` vs. `411.05 Hz`; `meem_band500_2000_proc`: `0.051` vs. `0.104`), auditing `stage4_samples.csv` (`4,000` rows) proves why unmodified `obadx/muaalem-model-v3_2` fails to output concealed `'۾۾۾'` on `91.2%` of Incorrect samples:

| Baseline Muaalem Output on Target Junction | Correct (`n = 2,000`) | Incorrect (`n = 2,000`) | Mechanism (Global Context Prior Conflict) |
|---|---:|---:|---|
| Explicit concealed labial **`'۾'` / `'۾۾۾'`** | **0** (`0.00%`) | **176** (`8.80%`) | Learned `'۾'` prior fires strongly ONLY before `'ب'` |
| Concealed Noon **`'ںںں'`** (`rikhw` + `maghnoon`) | **0** (`0.00%`) | **703** (`35.15%`) | Fires **`90.6%`** before `'ف'`, **`88.1%`** before `'ت'`, **`89.3%`** before `'ك'`, **`89.1%`** before `'ق'` (Ikhfa Haqiqi letters!) |
| Geminated/prolonged Meem **`'مم'` / `'ممم'`** (`between`) | **0** (`0.00%`) | **659** (`32.95%`) | Fires **`73.1%`** before `'أ'`, **`63.7%`** before `'ع'`, **`62.1%`** before `'ي'`, **`41.7%`** before `'و'` (non-Ikhfa-Haqiqi letters!) |
| Glide assimilation **`'وو'` / `'يي'`** | **0** (`0.00%`) | **172** (`8.60%`) | Absorbed into following `'و'`/`'ي'` |
| Plain Noon `'ن'` / Other divergent | **0** (`0.00%`) | **118** (`5.90%`) | Orthographic/contextual confusion |
| **Still heard Izhar `'م'`** (explicitly flagged in Stage 4) | **2,000** (`100.0%` target) | **172** (`8.60%`) *(`220` / `11.00%` total incl. 48 borderline)* | Context prior completely overrides acoustic nasal prolongation |
| `proc_p_meem_max` (mean / median) | `0.995` / `1.000` | `0.465` / `0.432` | Clear frame posterior drop, but wrong token winners |
| `proc_p_ikhfa_max` (mean / median / `>0.5`) | `0.000` / `0.000` / `0` | `0.095` / `0.011` / `131` | `'۾'` posterior suppressed by following non-`'ب'` attention |

### 3.3 End-to-End `explain.py` Compatibility Test (VERIFIED FACT)

Running `diff_match_patch` + `expalin_sifat(...)` directly from [explain.py](file:///D:/quran-muaalem/src/quran_muaalem/explain.py) on `عَلَيْهِمْ وَلَا` with expected reference `'عَلَيهِموَلَاا'` (`between`) and simulated fine-tuned prediction `'عَلَيهِ۾۾۾وَلَاا'` (`rikhw`):
- `diff_match_patch` cleanly localizes the exact error: `[(0, 'عَلَيهِ'), (-1, 'م'), (1, '۾۾۾'), (0, 'وَلَاا')]`.
- `expalin_sifat` returns all 8 chunks with **7 neighboring chunks marked `'exact'`** and **only the 5th chunk tagged `'insert'`** (`phonemes='۾۾۾'`, `shidda_or_rakhawa='rikhw'`, `ghonna='maghnoon'`), confirming downstream diagnostic reporting works out-of-the-box without altering Muaalem inference code.

---

## 4. Adapting the Dhal-Zay v4 Strategy: Code, Dependency & LoRA Audit

### 4.1 Audit of Existing Dhal-Zay Artifacts in `D:\quran-muaalem` (VERIFIED FACTS)

Inspecting all local git worktrees and branches (`codex/zay-dhal-research-bundle`, `feature/finetune-zain-thal`, `_worktree_noisehandle`, `_worktree_74195e6`):
- **Neither `feature/finetune-zain-thal` nor `codex/zay-dhal-research-bundle` contains a LoRA fine-tuning script.**
- `codex/zay-dhal-research-bundle` contains only the earlier rejected 2-output-row logit adapter ([train_zay_dhal_adapter.py](file:///D:/quran-muaalem/_worktree_noisehandle/scripts/train_zay_dhal_adapter.py) and `phoneme_pair_adapter.py`) plus its context-window investigation (`zay-dhal-context-window-experiment.md`, `zay-to-zay-adapter-evaluation.md`).
- **Implication:** While we adopt the conceptual Dhal-Zay **v4 LoRA recipe** (LoRA `r=16` across all 24 encoder layers, unfrozen CTC heads, original global attention, no forced local window, golden replay), **the actual LoRA training loop must be newly implemented** and verified against `Wav2Vec2BertForMultilevelCTC`.

### 4.2 Local Python & GPU Hardware Audit (VERIFIED FACTS)

| Python Interpreter | PyTorch | `transformers` | `peft` | `accelerate` | `bitsandbytes` | `datasets` | `quran_transcript` | Fit for LoRA Training? |
|---|---|---|---|---|---|---|---|---|
| System Python `3.13.5` (`C:\Users\OMAR\...\python.exe`) | **`2.11.0+cu128`** (CUDA) | `5.8.1` | **MISSING** | `1.13.0` | `0.50.2` | `4.8.5` | Installed | **Best base env** — only needs `peft` installed (wait until training approval) |
| `D:\quran-muaalem\.venv\Scripts\python.exe` | `2.8.0+cpu` (CPU only) | `4.55.2` | MISSING | MISSING | MISSING | MISSING | Installed | No CUDA — inference/tests only |
| `D:\quran-muaalem\.venv-noise\Scripts\python.exe` | `2.8.0+cu128` | `5.23.0` | MISSING | MISSING | MISSING | MISSING | Installed | Separate noise-frontend env — leave isolated |

- **GPU Hardware:** `NVIDIA GeForce RTX 3060 Laptop GPU`, **`6.00 GiB` (`6.44 GB`) VRAM**, Ampere Compute Capability `8.6`, **`bf16` natively supported (`True`)**.
- **Stage 4 Duration Profile (`4,000` samples):** `word_level` (`1.12–8.86 s`, mean `3.61 s`), `phrase_level` (`2.16–16.27 s`, mean `6.17 s`), `ayah_level` (`4.09–28.15 s`, mean `14.38 s`; `109` samples `> 20 s`, `27` samples `> 25 s`). Overall max = `28.15 s` (~`704` post-adapter frames, `~1,407` encoder frames at `20 ms`).

### 4.3 Global Attention Verification — Why No Local Window Must Be Forced (VERIFIED FACT + REASONING)

- **VERIFIED FACT:** `Wav2Vec2BertSelfAttention.forward` (`transformers` installed source inspected directly) contains zero local-window masking (`Contains 'window'/'sliding'/'local': False`). Attention spans the entire non-padded sequence using Shaw `relative_key` bias (`distance_embedding (73, 64)` clipping relative distances `[−64, +8]` without zeroing attention beyond that span).
- **VERIFIED FACT (from Dhal-Zay experiment):** Cropping context windows to `±200 ms` or `±50 ms` collapsed `obadx/muaalem-model-v3_2` CTC decoding to empty outputs (`P(ذ)=0.0021`), proving full utterance context is essential for Conformer+CTC acoustic alignment.
- **PROPOSED APPROACH:** Preserve global attention strictly unmodified and do **NOT** crop waveforms tightly around the Meem during training or inference. Instead, LoRA adapters on all 24 global `self_attn` blocks (plus the adapter `self_attn`) teach attention heads to preserve **acoustic fidelity** at the Meem frames rather than letting following-letter priors overwrite concealed nasal acoustics.

### 4.4 Exact LoRA `r=16` Target-Module Comparison & PEFT Integration Traps

Using exact `model.safetensors` dimensions (`hidden_size = 1024`, `intermediate_size = 4096`):

| Configuration Option (`r = 16`, `lora_alpha = 32`) | Target Linear Modules | LoRA Params/Layer | Adapter Block (`adapter.layers.0`) | Total LoRA Params | +11 Unfrozen CTC Heads (`76,875`) | Total Trainable (%) |
|---|---|---:|---:|---:|---:|---:|
| **A. Encoder-Only Attention** (`r"wav2vec2_bert\.encoder\.layers\.\d+\.self_attn\.(linear_q\|linear_k\|linear_v\|linear_out)"`) | `linear_q, linear_k, linear_v, linear_out` (24 layers) | `131,072` | Frozen (`0`) | `3,145,728` | `76,875` | **`3,222,603` (`0.532%`)** |
| **B. Recommended: All 24 Encoder + Adapter Attention** (`["linear_q", "linear_k", "linear_v", "linear_out"]`) | Same 4 modules across layers `0..23` + `adapter.layers.0.self_attn` (25 blocks) | `131,072` | `131,072` | **`3,276,800`** | `76,875` | **`3,353,675` (`0.554%`)** |
| **C. Escalation: Encoder QKV+O + FFN1/FFN2** (reserve for Run 2 if B underfits) | Add `intermediate_dense, output_dense` | `458,752` | Frozen or included | `11,010,048` *(+163,840 if adapter FFN)* | `76,875` | **`11,086,923` (`1.830%`)** |

**Critical PEFT & CTC Integration Rules (VERIFIED + PROPOSED):**
1. **PEFT Suffix-Matching Trap:** In `peft`, passing `target_modules=["linear_q", "linear_k", "linear_v", "linear_out"]` matches **25** `self_attn` blocks (all 24 encoder layers **plus** `wav2vec2_bert.adapter.layers.0.self_attn`), adding `131,072` LoRA parameters. Option B intentionally embraces adapting that 25th attention block because it sits immediately before all 11 CTC heads; if strictly 24 layers are ever desired for ablation, use regex Option A.
2. **`LoraConfig` TaskType Trap:** Do **NOT** pass `task_type=TaskType.CAUSAL_LM` or `SEQ_CLS` — `Wav2Vec2BertForMultilevelCTC.forward` takes `(input_features, attention_mask, labels: dict[str, Tensor])`, not `input_ids`. Pass `task_type=None` in base `LoraConfig` and test `peft` dict-`labels` forwarding on 1 synthetic batch before training.
3. **Unfreezing All 11 CTC Heads:** Keep `modules_to_save=["level_to_lm_head"]` (or unwrap `requires_grad_(True)` directly on `model.level_to_lm_head.parameters()`, since `76,875` params is only `0.3 MB`).
4. **Why QKV+O (`Option B`, `3.35M` params) beats full-FFN LoRA (`Option C`, `11.09M`) for Run 1:** We only have `1,095–1,370` Tier-A pairs (`~2,190–2,740` synthetic clips) + `~2,800` replay clips. Keeping FFN blocks and Conformer depthwise convs frozen preserves general Arabic phonetics and acoustic Sifat invariances while QKV+O recalibrates exactly where `shidda_or_rakhawa` (`between` vs `rikhw`) and `'م'` vs `'۾۾۾'` read contextual evidence.
5. **RTX 3060 (`6.00 GiB` VRAM) Memory Reality:**
   - Base `605.75M` weights in `bf16` = **`~1.21 GB`**; trainable `3.35M` weights in `fp32` master + `AdamW` moments + gradients = **`~0.05 GB`** (`~1.26 GB` static footprint).
   - Dynamic activations at `T=28.15 s` (`~1,408` encoder frames with `(B, 16, 1408, 1408)` global attention tensors!) will **OOM with `micro_batch_size > 1` on `6.00 GiB` without `gradient_checkpointing_enable()`** and may spike near `5.5–6.0 GiB` even at `B=1` for `25–28 s` Ayahs once CTC log-probs and WDDM Windows overhead are included.
   - **Recommended Mitigation:** Run with `bf16` + `gradient_checkpointing_enable()` + matched-pair `micro_batch_size = 2` (or gradient accumulation over `micro_batch_size = 1` per clip), bucketing sequences by duration and capping training clips to `<= 20.0 s` on local `6.00 GiB` RTX 3060 (covering **`3,891 / 4,000` (`97.3%`)** of Stage 4 without cropping), OR run uncropped up to `28.15 s` on a `>= 16–24 GB` GPU (`A10G` / `3090` / `4090` / `L4`) if the 2-sample RTX 3060 VRAM smoke test approaches OOM.
