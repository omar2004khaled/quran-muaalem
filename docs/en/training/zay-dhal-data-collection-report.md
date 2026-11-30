# ذ → ز Data Collection and Audit Report

**Audit date:** 2026-11-29  
**Scope:** public-source search, schema and annotation audit, eligible audio collection, duplicate checks, and license/access review. No model, checkpoint, training, inference, or evaluation code was changed.

## Result

The strongest public source is IqraEval Extra IS26. Re-alignment of all 1,330 available rows found **10 source-labeled ذ→ز events** in real human recordings. The 10 clips are unique by SHA-256 and have 10 different source ID prefixes. The schema has no explicit speaker field, so the prefix count is a speaker-group proxy, not a verified speaker identity count. All 10 events use the **same word/context: الذين**, in the prompt ٱلَّذ@زِينَ يُؤۡمِنُونَ بِٱلۡغَيۡبِ. No other target word or phonetic context was found.

The official IqraEval task documentation defines phoneme_mis as the actual realized phoneme sequence. The 2026 paper describes authentic human recordings elicited by asking native Arabic speakers to produce specified substitutions. It also reports manual review/refinement of high-error utterances by one participant, but does not say which rows were reviewed. **This audit did not replay and independently adjudicate the 10 clips.** Therefore, the precise result is **10 source-annotated target examples and 0 independently re-adjudicated by this audit**.

ASMDD adds **46 real human audio candidates** for two relevant words, but its expert annotations only mark each word as correct or wrong. They do not identify the actual phone. All 46 are therefore unverified review material and are excluded from the target total.

**Collection target gap:** at least 90 more source-labeled ذ→ز events are needed to reach the initial 100-example target. More importantly, all 10 current events are from one word/context; other words, phonetic contexts, and independent expert review are still required before a held-out generalization evaluation is possible.


## Mission 2 expansion update (2026-11-29)

**Delta: zero new recordings collected.** The full candidate/source search did not produce another legally accessible source with audio and human-labeled intended-versus-realized ذ→ز substitutions. The collection remains 76 manifest rows. There are still 10 source-labeled target examples, **zero independently human-verified target examples**, and 46 unverified ASMDD word-level candidates. The 10 source-labeled clips remain confined to one word/context, الذين, and ten provisional source-ID prefix groups. Thus the independently verified target is 100 short of the initial goal.

No qualified Arabic phonetic audio reviewer was available in this environment. The existing 10 IqraEval examples and 46 ASMDD recordings were not reclassified. No new audio was downloaded. In particular, canonical Quran text/audio and binary word-correctness labels are not sufficient grounds to label a realized phoneme.

New sources checked: Tadabur’s public card/schema and preview expose Quran transcripts, reciter IDs and automatic word timestamps, but no realized-phone/mispronunciation labels (CC BY-NC 4.0); SHAMS provides audio-grounded Levantine phonetic transcriptions but no canonical learner-error pairing, and its audio has source-specific terms; the Quran Recitation Alignment Benchmark supplies word-level alignment, not phone-error labels, and its CC BY 4.0 license does not cover audio; AQQD provides canonical Qira'at audio without detailed phonetic error annotation; EveryAyah phonemes contains professional canonical recitations, not learner errors. These are not added as verified target items.

Two promising human-error sources remain inaccessible: Arabic-CAPT reports expert phone-substitution annotations on non-native KSU-SD speech but gives no public dataset (the paper’s data availability is “Not applicable”; KSU-SD is controlled access), and a 2025 KFUPM study describes child learner recordings with phone-level error alignment but publishes no download or reuse terms. A separate 2023 Arabic mispronunciation study reports only binary correct/incorrect labels and no public data release. No contact or access request was made. See [Mission 2 source audit](../../../data/research/zay_dhal_collection/source_documentation/mission2-source-audit.md) for evidence and next steps.

The dataset is **not yet suitable to begin designing a meaningful fine-tuning experiment**: zero independently adjudicated errors, one target word/context, and no validated held-out speakers/words. First obtain rights-cleared phone-labeled audio or qualifiedly adjudicate suitable candidates, including independent speaker/word splits. No training or model changes were made.

## IqraEval Extra: full recount

All 1,330 rows and embedded audio payloads were parsed. I aligned each phoneme_ref sequence with phoneme_mis using token-level minimum-edit alignment; no Muaalem predictions were used as labels. In Buckwalter, * maps to ذ and z maps to ز. All 1,330 audio hashes are unique. The ten target audio files were retained byte-for-byte.

| Reference phone | Realized phone | Aligned token count | Interpretation |
|---|---|---:|---|
| ذ (*) | ز (z) | 10 | Target substitution |
| ذ (*) | ذ (*) | 543 | Correct ذ token controls |
| ذ (*) | ظ (Z) | 50 | Other substitution |
| ذ (*) | deleted | 10 | Deletion |
| ز (z) | ز (z) | 137 | Correct ز token controls |
| ز (z) | س (s) | 64 | Other substitution |
| ز (z) | ظ (Z) | 10 | Other substitution |
| ز (z) | ذ (*) | 0 | Reverse substitution not present |

These are **phoneme-token occurrence counts**, not recording counts. The reference sequences contain 613 ذ and 211 ز occurrences. The collected control subset contains 10 matching ذ tokens and 10 matching ز tokens from distinct ID prefixes. A control utterance may contain unrelated errors elsewhere. The source has no per-phone time boundaries, so manifest timestamps are blank.

The target symbol is unambiguous in the phoneme strings: the reference has ... a * ii ... and the actual sequence has ... a z ii .... The audio prompt text includes a placeholder character. The dataset’s ID format has numeric prefixes but no separate speaker column; treat the 10 prefixes only as provisional speaker groups.

## Other collected candidates: ASMDD

Mendeley’s public file API lists **2,936 files** (2,925 WAV and 11 MP3; 561,696,194 bytes). Source SHA-256 values show 2,294 unique audio contents, 641 duplicate groups, and 642 redundant aliases. I retained all 23 listed files for word 26, الذهاب (7 have the source _N wrong-word marker), and all 23 for word 95, الزواج (16 have that marker). These 46 selected files have no exact duplicates. The source folder IDs span 23 and 22 folder groups, respectively.

ASMDD’s expert labels indicate word-level correctness only. An _N error could be a vowel or any other sound, so none of these clips is verified as ذ→ز or a phoneme-specific control. The 46 files are preserved only as an unverified review queue. The Mendeley record lists CC0 1.0.

## Sources investigated

| Source | Recordings inspected / available | Verified ذ→ز | Speakers / contexts | License or access | Target-use assessment |
|---|---:|---:|---|---|---|
| IqraEval Extra IS26 | 1,330 rows parsed and all audio hashes checked | 10 source-labeled; 0 independently re-adjudicated here | 10 ID-prefix groups (inferred); 1 word/context | CC BY-NC 4.0; accessible in local HF session | Relevant for non-commercial research after expert review; not commercially usable without permission |
| ASMDD | 2,936 file entries inventoried; 46 target-word clips downloaded | 0; 46 unverified candidates | 23/22 folder groups across الذهاب/الزواج | CC0 1.0 | Need phone-level actual annotation before use as target data |
| IWAN L2-KSU | Card/schema inspected; card lists 4,094 WAV, 4,098 TextGrid, 818 annotated utterances | Unknown | Not available | CC BY-NC-ND 4.0; annotation download returned HTTP 403 | Potentially useful canon/ans labels; account needs owner authorization and ND use clarification |
| KSU L2AraSpeech | Official page inspected; 220 speakers, 60 annotated, 25 sentences and 61 minimal pairs | Unknown | 60-person annotated subset | Official download request form; not submitted | Potential source; need approval, schema and license review |
| QuranMB.v2 | Public card/schema metadata inspected; 1,642 audio IDs | 0 verified from public labels | Not established by public schema | CC BY-NC 4.0; public Parquet lacks labels | No public realized-phone labels; related gated GT access was 403 |
| IqraEval Test GT | Access check only; labels file returned 403 | Unknown | Unknown | Gated; account not authorized | Need owner-approved access |
| IqraEval train | Card/schema inspected; canonical references | 0 verified error events | Broad pool | CC BY-NC 4.0 | Reference-only labels, not actual error phones |
| IqraEval TTS | Dataset card inspected | Excluded | 7 synthetic TTS voices | CC BY-NC 4.0 | Synthetic; excluded |
| Quran Tajweed Benchmark | Card/license inspected; 3,910 public correct recordings, error recordings private | 0 public target errors | 22 reciters in public split per card | Quran-Lab NPL-1.2 | Mistake audio is private. License defines trained/fine-tuned models as derivatives and prohibits charging for the work or features it powers |
| obadx/qdat_bench | 159-row schema/card and sample inspected | 0 opportunities; its single ayah contains neither phone | 159 reciters reported | Apache-2.0 | Tajweed labels and phonetic transcript do not include target phones in this verse |
| obadx/qdat | Card/schema metadata inspected; 1,505 rows | 0 verifiable from schema | Not established | MIT | Tajweed metadata, no canonical/realized phone pair; audio not downloaded |
| Arabic-Dataset-for-CAPT | Repository and its 16 published prompts inspected | 0 target prompt items | 9 children | No explicit repository license file | Prompt list contains neither a ذ word nor a ز word |
| AraVoiceL2 | Papers inspected; no corpus files found in cited public sources | Unknown | 11 | Described as an in-house corpus | Character-level pronunciation-quality labels do not identify replacement phones |
| Arabic-CAPT-S / SpeechBlender / QVoice | Papers/project pages inspected | Excluded or not directly countable | Varies | Synthetic, blended or in-house material | Does not supply public, verified human ذ→ز examples |
| Arabic Learner Corpus v2 / LDC | Catalog and literature reviewed | Unknown | Not determined | Controlled access | No public actual-phone substitution labels found in sources consulted |

“Recordings inspected” distinguishes schema/metadata review and payload/hash parsing from listening. No audio in this audit was independently phonetically judged.

## Duplicate, speaker, and leakage checks

- IqraEval Extra: SHA-256 across every one of the 1,330 audio payloads found no duplicates.
- ASMDD: source-published hashes were checked across the full 2,936-file listing. The retained 46 target-word clips are unique; duplicate aliases in the full inventory were not counted as independent recordings.
- Speaker identity cannot be linked across datasets from the available anonymized IDs. No cross-source match is claimed.
- No user-provided recording was included. No automatic model output was used as ground truth.
- Future train/validation/test splits should group by verified speaker and word/context. The 10 target clips all share one prompt and are not a diverse held-out set.

## License and access notes

- IqraEval Extra and related releases use CC BY-NC 4.0: attribute the source and keep use non-commercial. Separate permission is needed for commercial use.
- ASMDD is listed as CC0 1.0. Raw files and original IDs were preserved; the manifest adds provenance and verification status.
- L2-KSU uses CC BY-NC-ND 4.0. The annotation file was not copied after a 403 response; clarify the ND restriction with the rights holder before making a derived training artifact.
- Quran Tajweed Benchmark uses NPL-1.2. Its license explicitly includes models trained/fine-tuned/aligned/evaluated on the work as derivatives and bars charging for the work or any feature it powers. No benchmark audio was copied.
- Arabic-Dataset-for-CAPT has no explicit license file in its public repository; it was not copied.
- Other unavailable or unlicensed data was not added.

## Remaining gap and next phase

At least 90 additional source-labeled target examples are needed to reach 100, and they must cover words beyond الذين and more phonetic environments. ASMDD’s 46 candidate clips could only count after a qualified annotator identifies the actual phone in each recording.

The most promising next source to request is L2AraSpeech: its official description includes a wide minimal-pair inventory and an expert-annotated subset. The official request form was not submitted. L2-KSU also looks promising because its schema distinguishes canonical and actual sequences, but this account is not authorized to download the annotations, and its ND license needs review. For IqraEval, the next step is independent expert review of the ten clips and checking a newer source revision if one is released.

Do not begin adapter training from this collection yet: target count and word/context diversity are insufficient for unseen-word evaluation, and independent acoustic adjudication remains outstanding.

## Files created

- data/research/zay_dhal_collection/annotations/manifest.csv — 76 rows: 30 source-labeled IqraEval items (10 target and 20 phone controls) plus 46 unverified ASMDD candidates.
- data/research/zay_dhal_collection/audio/ — 30 IqraEval WAV clips and 46 ASMDD clips, preserving source bytes.
- data/research/zay_dhal_collection/metadata/source_inventory.json — dataset revision, schema-level counts and duplicate audit.
- data/research/zay_dhal_collection/source_documentation/ — per-source notes and access/license audit.
- data/research/zay_dhal_collection/reports/summary.json — compact machine-readable totals.

## Original-source links

- IqraEval Extra IS26: https://huggingface.co/datasets/IqraEval/Iqra_Extra_IS26
- IQRA 2026 challenge paper and source-annotation description: https://arxiv.org/abs/2603.29087
- IqraEval task documentation: https://iqraeval-sharedtask-arabicnlp2025.static.hf.space/index.html
- ASMDD Mendeley Data record and CC0 license: https://data.mendeley.com/datasets/x54dg53rmr/1
- ASMDD paper describing expert word-level correct/wrong labels: https://arxiv.org/abs/2111.01136
- L2-KSU dataset card: https://huggingface.co/datasets/IWAN/L2-KSU-Dataset
- L2-KSU paper: https://link.springer.com/article/10.1007/s10791-024-09489-8
- KSU L2AraSpeech access page: https://cs2r.ksu.edu.sa/en/node/2864
- QuranMB.v2: https://huggingface.co/datasets/IqraEval/QuranMB.v2
- IqraEval Test GT access page: https://huggingface.co/datasets/IqraEval/IqraEval_Test_GT
- Quran Tajweed Benchmark and NPL license: https://huggingface.co/datasets/Quran-Lab/quran-tajweed-benchmark
- qdat_bench: https://huggingface.co/datasets/obadx/qdat_bench
- qdat: https://huggingface.co/datasets/obadx/qdat
- Arabic-Dataset-for-CAPT repository: https://github.com/bhalima/Arabic-Dataset-for-CAPT
- SpeechBlender paper: https://www.isca-archive.org/slate_2023/elkheir23_slate.html
- QVoice paper: https://www.isca-archive.org/interspeech_2023/elkheir23_interspeech.html

## Dataset version discrepancy

The IQRA 2026 paper reports 1,333 IqraEval Extra utterances, while the accessible Parquet revision inspected for this audit contains 1,330 rows. The recount and target count apply to the accessible 1,330-row revision; the three-row discrepancy is unresolved.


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
