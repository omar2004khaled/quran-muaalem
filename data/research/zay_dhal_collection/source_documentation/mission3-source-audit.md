# Mission 3: Deep Search for Usable Arabic ذ / ز Audio Data

**Audit date:** 2026-11-29  
**Scope:** Find, inspect, and lawfully collect usable audio and phone annotations. No training, model or checkpoint changes, commits, pushes, author contact, or gated-access bypass.

## Outcome

**Useful control data found, but no new verified ذ→ز substitution data.** The collection now contains 1,225 audio files. There are 10 source-labeled ذ→ز examples, all from the existing IqraEval `الذين` context; none has independent human acoustic adjudication. The added recordings contribute source-labeled isolated-letter controls and canonical phonetic examples, not verified mispronunciation events. The adapter/data threshold is not met.

## Collection totals

| Mission 3 category | Count | Interpretation |
|---|---:|---|
| A — independently verified ذ→ز | 0 | No target audio independently adjudicated by a qualified listener |
| B — source-labeled ذ→ز | 10 | Existing IqraEval labels; one word/context, not replay-adjudicated |
| C — source-labeled correct ذ controls | 290 | IqraEval + Mendeley `Benar`; source class only |
| D — source-labeled correct ز controls | 280 | IqraEval + Mendeley `Benar`; source class only |
| E — other useful phonetic examples | 3 | Arabic Speech Corpus transcript/TextGrid phone-centered clips |
| F — unverified candidates | 642 | 46 ASMDD word-level candidates + 596 Mendeley `Salah`; realized phone unknown |
| New files added | 1,149 | 1,146 Mendeley WAVs + 3 short Arabic Speech Corpus WAVs |
| Total manifest audio rows | 1,225 | All local paths exist; all raw WAV hashes are unique |

Mendeley supplies 37 source-defined CV grouping IDs in the selected target-letter set (not necessarily 37 independently confirmed people). Its 280 ذ and 270 ز `Benar` rows are useful class controls but actual acoustics have not been independently judged. The 300 ذ and 296 ز `Salah` rows say only that a source-defined articulation-property class is wrong; they do not say which phone was actually produced and are therefore not counted as ذ↔ز substitutions.

## Sources inspected

### Hijaiyah Letter Pronunciation Audio Dataset for Articulation Characteristic Classification

The [Mendeley record](https://data.mendeley.com/datasets/r5fy2dd98g/1) publishes CC BY 4.0 and describes 21,600 mono WAVs split into `Data_Benar` and `Data_Salah`. The item map identifies item 9 as ذ and item 11 as ز. I inspected the README, item-label CSV, recording metadata, source grouping/dedup code, and all 1,200 metadata rows for those two items across both classes. I extracted 1,146 unique target-item WAVs, validated the decoded-waveform MD5 against source metadata, preserved raw WAV bytes, and omitted 54 exact duplicate aliases. The source labels relate to articulation-property classification; there is no annotation that a `Salah` ذ sample was actually pronounced as ز (or vice versa). Accordingly, these errors remain unverified candidates.

### Arabic Speech Corpus (Nawar Halabi)

The [official corpus site](https://en.arabicspeechcorpus.com/) lists 1,813 main recordings and phone TextGrids/transcripts, with a CC BY 4.0 site license. The [corpus thesis](https://en.arabicspeechcorpus.com/Nawar%20Halabi%20PhD%20Thesis%20Revised.pdf) describes semi-automatic phonetic annotation and forced alignment followed by manual correction. A contradictory README inside the downloadable archive says it is free for research and commercial use needs owner agreement; I therefore treat it as noncommercial pending clarification. The archive is about 1.19 GB and was not downloaded wholesale. I used range reads to inspect archive metadata, all 1,813 main phonetic transcript lines, selected TextGrid intervals, and two source WAVs in memory. Buckwalter `*` denotes ذ and `z` denotes ز: I found 400 ذ tokens in 289 recordings and 456 ز tokens in 308 recordings; 99 recordings contain both. Three 160 ms-context phone-centered excerpts from `ARA NORM 0007.wav` were added (one ذ and two ز). These are canonical speaker examples with source phonetic labels, not error examples, and were not independently replay-adjudicated here.

### Access and exclusion findings

- **L2-KSU:** The authenticated HF account can see public metadata and README, but `annotations.csv` and audio return 403 (“not in the authorized list”). The card says CC-BY-NC-ND-4.0. Authorized dataset access and rights clarification are needed; no gate bypass was attempted.
- **IqraEval Test GT:** Actual test error labels remain gated and returned 403. Public test references identify expected `Reference_phn`, not realized audio phones.
- **Arabic Dataset for CAPT:** Its public prompt list contains neither ذ nor ز, and the repository has no explicit reuse license. No archive was copied.
- **Masader:** Reviewed as a discovery catalog; no additional accessible, licensed corpus with verified actual ذ↔ز substitution labels was established. Catalog entries are leads, not permission to reuse their underlying data.
- Other Quranic recitation corpora inspected provide canonical text/alignment or audio without target substitution labels; they cannot establish a learner's realized phone.

## Data integrity and readiness

The manifest had a duplicated trailing `sample_id` header from the append step. I repaired it: all 1,225 rows now have one populated primary sample ID and consistent 27-column records. All 1,225 referenced files exist and have unique raw-file SHA-256 hashes. New Mendeley raw WAV bytes were retained; corpus excerpts are documented as crops from the original source.

The dataset is **not ready for training or an adapter evaluation**: zero independently verified target substitutions, only one source-labeled target word/context (`الذين`), and no independent confirmation of the source labels against acoustic realization. The remaining 100-example independently verified target goal is unmet. Next useful work is authorized access to genuinely phone-labeled learner audio and expert adjudication across multiple words/speakers, with source labels retained separately.

## Source links

- [Mendeley Hijaiyah dataset](https://data.mendeley.com/datasets/r5fy2dd98g/1)
- [Arabic Speech Corpus](https://en.arabicspeechcorpus.com/)
- [Arabic Speech Corpus thesis](https://en.arabicspeechcorpus.com/Nawar%20Halabi%20PhD%20Thesis%20Revised.pdf)
- [L2-KSU Hugging Face card](https://huggingface.co/datasets/IWAN/L2-KSU-Dataset)
- [L2-KSU paper](https://link.springer.com/article/10.1007/s10791-024-09489-8)
- [IqraEval Test GT](https://huggingface.co/datasets/IqraEval/IqraEval_Test_GT)
- [Arabic Dataset for CAPT](https://github.com/bhalima/Arabic-Dataset-for-CAPT)
- [Masader catalog](https://arbml.github.io/masader/)
