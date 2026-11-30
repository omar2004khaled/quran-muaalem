# Mission 2 source audit (2026-11-29)

## Outcome

No new recordings were added. The currently available collection remains 76 rows: 10 source-labeled ذ→ز IqraEval examples (not independently adjudicated), 20 source-labeled IqraEval controls, and 46 ASMDD word-error candidates whose realized phone is unknown. Independently human-verified ذ→ز examples: **0**.

The attached mission requires human phonetic verification for target examples, prohibits guessing from the Quran text or binary word-level error labels, and says to leave audio unverified where listening/adjudication cannot be performed. This environment did not provide a qualified Arabic phonetic audio reviewer. No human-verification claims are made.

## Newly examined public sources

- **Tadabur** — HF card, schema and 300-row preview availability checked. Its rows contain canonical Quran text, reciter metadata and automatically produced word-level timestamps. The paper/project do not provide actual phone annotations or mispronunciation labels. License is CC BY-NC 4.0. No audio was downloaded or listened to; its large canonical-recitation pool is not evidence of learner errors. [Dataset](https://huggingface.co/datasets/FaisaI/tadabur), [project description](https://fherran.github.io/tadabur/).
- **SHAMS** — public card/schema and three sample metadata rows checked. It contains audio-grounded phonetic transcription of Levantine conversational speech, produced/reviewed against audio. These are dialect realizations, not intended-vs-realized learner error labels; treating dialectal forms as errors would be invalid. License is `other` with per-source terms. Casablanca rows are annotation-only in SHAMS and require access to the gated source for audio. No audio added. [Dataset](https://huggingface.co/datasets/shams-nlp/shams), [project and annotation overview](https://shams-nlp.github.io/).
- **Quran Recitation Alignment Benchmark** — public word-level reviewed alignment. Its card explicitly says audio is not covered by the CC BY 4.0 annotation license. It does not label phone substitutions and is also documented as an evaluation benchmark, so it was not collected. [Dataset card](https://huggingface.co/datasets/QUD-Technologies/quran-alignment-benchmark).
- **AQQD** — a public CC0 canonical Qira'at collection, but its paper describes absent detailed phonetic annotations/alignment; Quran text alone cannot establish realized learner phones. [Dataset record](https://doi.org/10.7910/DVN/A8GM5Y), [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13285623/).
- **EveryAyah phonemes** — a newly surfaced phoneme-aligned professional-recitation dataset. Canonical recitation labels can inform controls only after suitability and audio reuse terms are reviewed; they do not label mispronunciation events. [Dataset card](https://huggingface.co/datasets/hetchyy/everyayah-phonemes).
- **Arabic-CAPT** — the 2022 paper reports three native Arabic experts annotating non-native speech with canonical/substituted phone tuples and phoneme time boundaries. The authors say these recordings came from KSU-SD; the article’s Data Availability Statement is “Not applicable.” Thus the useful corpus is not publicly downloadable from the paper and no license for reuse is supplied. The related KSU Speech Database is controlled access through LDC; lawful acquisition and rights-holder permission for this derived annotation set are needed. [Paper](https://www.mdpi.com/2227-7390/10/15/2727), [KSU-SD catalog](https://catalog.ldc.upenn.edu/LDC2014S02).
- **Young Arabic Learner MDD (KFUPM, 2025)** — the institutional record describes continuous speech by Saudi children with phoneme-level error detection/alignment, but provides no data download or reuse license. It is a strong lead, not collected data. Access requires the corpus owners’ authorization and explicit reuse terms. [Institutional record](https://pure.kfupm.edu.sa/en/publications/mispronunciation-detection-and-diagnosis-for-young-arabic-learners-using-transfer-learning/), [DOI](https://doi.org/10.1109/ACCESS.2025.3616335).
- **Arabic Mispronunciation Recognition System (2023)** — its paper describes a separately collected dataset (7,800 correct training and 3,120 mixed correct/incorrect test utterances) but defines only binary pronunciation correctness, not which phone was substituted, and does not provide a public corpus download/license. It cannot establish ذ→ز examples. [Paper](https://www.mdpi.com/2078-2489/14/7/413).

## Counts and interpretation

| Measure | Before Mission 2 | After Mission 2 |
|---|---:|---:|
| New audio recordings added | — | 0 |
| Source-labeled ذ→ز examples | 10 | 10 |
| Independently human-verified ذ→ز examples | 0 | 0 |
| Unverified ASMDD candidates | 46 | 46 |
| Source-labeled ذ→ز target words/contexts | الذين only | الذين only |
| Manifest rows | 76 | 76 |

The 10 target ID prefixes are provisional recording-group proxies, not verified speaker identities. Therefore the evidence supports at most 10 provisional groups, one word/context, no independent verification, and **100** more independently verified substitutions required to reach the 100-example threshold. The separate 20 source-labeled controls are not independently human-adjudicated either. The 46 ASMDD candidates cover الذهاب and الزواج but only have expert word-level correct/wrong flags.

## Access blockers and next collection steps

1. Obtain owner-authorized access to IqraEval Test GT and IWAN/L2-KSU annotations (current authenticated requests returned 403); check license compatibility before any reuse.
2. Follow the official L2AraSpeech access procedure; it was not submitted.
3. For Arabic-CAPT, request authorized KSU-SD access through LDC and separate rights-holder confirmation that the phoneme-level derivative annotation can be reused for research/model adaptation.
4. Ask the KFUPM study authors/rights holder whether the young-learner speech and phone-level labels can be licensed for this research. No one was contacted and no request was submitted.
5. Arrange qualified Arabic phonetic adjudication for the existing 10 IqraEval clips and 46 ASMDD candidates; preserve source labels separately and record reviewer agreement.
6. Continue searching for genuine learner/Quran-recitation error corpora with real audio plus canonical and realized phone labels. Canonical recitations and dialect transcripts may be useful control material only after their purpose and audio rights are established.

No model, checkpoint, training, adapter, preprocessing, decoding, evaluation code, or unrelated functionality was changed. Existing collection audio, IDs, hashes, labels, and documentation were preserved; no commit or push was made.
