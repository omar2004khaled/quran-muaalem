# Audited source notes

Audit date: 2026-11-29. Read-only public metadata/search review except for the 76 audio files included under this directory. No gated form or access request was submitted.

## IqraEval family

- [IqraEval Extra IS26](https://huggingface.co/datasets/IqraEval/Iqra_Extra_IS26), [2026 challenge paper](https://arxiv.org/abs/2603.29087): accessible in the authenticated local Hugging Face environment. CC BY-NC 4.0. Available Parquet revision contains 1,330 rows with audio, sentence, phoneme_ref, phoneme_mis. Official task documentation calls phoneme_mis the actual realized phone sequence; paper calls the speech authentic and human elicited by requested substitutions. Paper reports one system manually reviewed/refined high-error utterances but does not provide per-row review flags. Ten source-labeled ذ→ز events were found, all in one prompt/context including الذين. 10 source ID prefixes are treated as possible speaker groups only; there is no speaker column. No per-phone timestamps. All 1,330 audio byte hashes are unique.
- [Iqra_train](https://huggingface.co/datasets/IqraEval/Iqra_train): CC BY-NC 4.0. Canonical/reference phonetic labels for human read speech; does not label actual errors. Not copied.
- [Iqra_TTS](https://huggingface.co/datasets/IqraEval/Iqra_TTS): CC BY-NC 4.0, synthetic TTS with generated canonical/error pronunciations. Excluded by the human-audio requirement.
- [QuranMB.v2](https://huggingface.co/datasets/IqraEval/QuranMB.v2): CC BY-NC 4.0; public Parquet exposes 1,642 audio IDs but no label columns. Challenge paper reports 1,643 utterances. Audio not downloaded.
- [IqraEval_Test_GT](https://huggingface.co/datasets/IqraEval/IqraEval_Test_GT): labels_test.csv access check returned HTTP 403, account not authorized. No workaround or request was attempted.
- [IqraEval leaderboard data](https://huggingface.co/datasets/IqraEval/leaderboard_data): score/submission tables, not human source audio with actual phones.

## Arabic learner datasets

- [L2-KSU](https://huggingface.co/datasets/IWAN/L2-KSU-Dataset): CC BY-NC-ND 4.0. README describes 4,094 WAV, 4,098 TextGrid and 818 annotated utterances; canon is canonical and ans is actual pronounced sequence. The annotations.csv download returned HTTP 403 (“account is not in authorized list”). No audio/labels were downloaded. Request access through Hugging Face if desired; clarify whether the ND license permits the intended model-training use with the rights holder before creating derivatives.
- [L2AraSpeech, King Saud University](https://cs2r.ksu.edu.sa/en/node/2864): official page describes 220 non-native speakers, 60 speakers selected for error annotation, 25 sentences and 61 minimal pairs. Its download link leads to a request form. Form not submitted. Needed: owner-granted access and license, then inspect the realized-phone annotations and count ذ/ز pairs.
- [Arabic-Dataset-for-CAPT](https://github.com/bhalima/Arabic-Dataset-for-CAPT): public repository says nine pupils, 16 correct/wrong non-artificial word/phrase prompts. Prompt list contains no target ذ word and no ز word. Repository has no explicit license file; archive not copied.
- AraVoiceL2, described in the [SpeechBlender paper](https://www.isca-archive.org/slate_2023/elkheir23_slate.html): 5.5 hours, 11 L2 speakers, 7,062 prompted recordings; in-house dataset, character-level 0/1/2 pronunciation quality in the cited description, no public corpus files found, and no actual replacement-phone labels documented there.
- Arabic-CAPT-S and SpeechBlender research includes synthetic or blended error speech; excluded because this mission requires human-recorded actual substitutions.
- QVoice's [paper](https://www.isca-archive.org/interspeech_2023/elkheir23_interspeech.html) describes character/word-level feedback and TTS-generated examples, not a public human ذ→ز corpus.
- Arabic Learner Corpus v2/LDC catalogs were found in literature; no open phone-level actual pronunciation sequence sufficient for this target was found in the sources consulted. Access is controlled; no registration or purchase was attempted.

## Quran recitation and other audio

- [Quran Tajweed Benchmark](https://huggingface.co/datasets/Quran-Lab/quran-tajweed-benchmark): dataset card lists 3,910 public correct recitations; recordings with errors are private. License is Quran-Lab NPL-1.2. Its license allows derivatives/local use under conditions, treats ML models trained/fine-tuned/aligned/evaluated using the work as derivatives, and prohibits charging for the work or any feature it powers. No benchmark audio was copied.
- [obadx/qdat_bench](https://huggingface.co/datasets/obadx/qdat_bench): Apache-2.0, 159 rows. Card says all examples are one ayah, قالوا لا علم لنا إنك أنت علام الغيوب, and schema has Tajweed measures, phonetic transcript, and letter traits. That ayah has no ذ or ز: zero target opportunities. Its Parquet/schema was inspected; audio was not listened to.
- [obadx/qdat](https://huggingface.co/datasets/obadx/qdat): MIT, 1,505 rows according to card; audio and Tajweed labels, no canonical-versus-realized phone pair in the card schema. Large audio was not downloaded.
- [obadx/muaalem-annotated-v3](https://huggingface.co/datasets/obadx/muaalem-annotated-v3): Quran audio/reference phonetic resource, not a documented source of independently labeled learner phone substitutions; multi-shard corpus not downloaded.
- [Arabic Speech Corpus](https://en.arabicspeechcorpus.com/): human speech with phonetic alignment, created for TTS; no mispronunciation labels, so it cannot establish ذ→ز.

## Search notes

Searches used English and Arabic terms for Arabic CAPT, phone-level mispronunciation, Quran recitation errors, Arabic learner speech, ذ إلى ز, إبدال الذال زاي, and نطق الذال زاي across Hugging Face, GitHub, arXiv, ISCA/ACL papers, university pages, and Mendeley. This records sources found and checked, not a claim that no private/unpublished source exists.
