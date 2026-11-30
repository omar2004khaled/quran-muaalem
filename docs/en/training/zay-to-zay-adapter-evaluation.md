# ذ → ز adapter evaluation

**Outcome: no adapter accepted or integrated.** The gated dataset became accessible through the user's authorized Hugging Face session. A candidate trained with an isolated two-row output adapter improved the three held-out public substitution clips but failed both supplied recordings, so it was rejected. The Muaalem v3.2 checkpoint and its shared encoder remain unchanged.

## Dataset access and annotation meaning

The local Hugging Face CLI is authenticated as `omarkhaled27`. The gated Parquet shard downloaded to the Hugging Face cache. Its schema is `id`, `audio` (16 kHz encoded audio), `sentence`, `phoneme_ref`, and `phoneme_mis`; the split contains 1,330 rows. The dataset is marked **CC-BY-NC-4.0**, so any later derived adapter use must be non-commercial and comply with attribution terms. See the [dataset page](https://huggingface.co/datasets/IqraEval/Iqra_Extra_IS26).

The IqraEval task description says this subset contains real human recordings and defines `phoneme_mis` as the actual realized phoneme sequence, while `phoneme_ref` is the canonical sequence. Thus the positive examples below are labeled by the spoken sequence rather than inferred from Quran text. The [task specification](https://huggingface.co/spaces/IqraEval/IqraEval_Interspeech_26) describes that annotation distinction. The inventory uses Buckwalter `*` for ذ and `z` for ز, as shown in the [IqraEval phonetizer](https://github.com/Iqra-Eval/MSA_phonetiser).

## Verified class counts

Counts below come from aligning the space-delimited `phoneme_ref` and `phoneme_mis` sequences across the 1,330 rows:

- ذ (`*`) reference occurrences: 613 total — 543 retained as ذ, 10 realized as ز (`z`), 50 as ظ (`Z`), and 10 deleted.
- ز (`z`) reference occurrences: 211 total — 137 retained as ز, 64 realized as س (`s`), and 10 as ظ (`Z`).
- No ز→ذ substitution was found.
- The 10 ذ→ز recordings are from 10 distinct four-digit ID prefixes (speaker grouping inferred from the repeated ID pattern), but all share one prompt: **الذين يؤمنون بالغيب**. They do not cover multiple error words.

## Before/after evidence

The original model decoded 9 of the 10 labeled ذ→ز recordings with ذ at that position; the remaining recording did not produce a usable pair-class token there. It decoded both user recordings as ذ.

A candidate was trained with only the ذ and ز output rows. It used six aligned public substitutions for training, held out three speakers, and used clean class examples from the training speakers. Results:

- Public held-out ذ→ز clips: **0/3** recognized as ز before; **3/3** after.
- User recording `الذي.ogg` (user-labeled correct ذ): **ذ before → ز after** (regression).
- User recording `الزي.ogg` (user-labeled ز substitution): **ذ before → ذ after** (not fixed).
- Non-pair output IDs were unchanged in the evaluated clips by the candidate's isolated logit transform.

The user recordings are different from the sole public error prompt, and the candidate fails their pair check. Therefore the available data does not establish generalization to unseen words. The rejected experimental weights remain at `artifacts/zay_dhal_adapter/adapter.pt` for audit only; they are not wired into inference and must not be treated as a fix. No shared model layers, preprocessing, decoding, alignment, evaluation rules, or Tajweed code were modified.

## Reproducible experiment

The related training/evaluation script is [train_zay_dhal_adapter.py](../../../scripts/train_zay_dhal_adapter.py). It downloads from the authorized Hugging Face session, trains only deltas for the two class rows, and writes artifacts under `artifacts/zay_dhal_adapter/`. The recorded candidate metrics are in [evaluation.json](../../../artifacts/zay_dhal_adapter/evaluation.json). The weights are experimental and failed the external pair check.

The focused isolation tests passed: `2 passed` for `tests/test_phoneme_pair_adapter.py` (with the worktree's `src` directory explicitly added to Python's import path).

To build a reliable adapter, the remaining data need is verified human ذ→ز audio across additional words and speakers, with a separate non-commercial-use grant compatible with CC-BY-NC-4.0. No synthetic or text-derived errors were counted as real examples.
