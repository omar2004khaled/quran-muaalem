# ذ/ز Context-Window Experiment — Muaalem v3.2

**Date:** 2026-11-30  
**Scope:** Inference-only investigation on the cached original `obadx/muaalem-model-v3_2` checkpoint. No training, checkpoint edits, inference-default changes, commits, or pushes.

## Findings

Muaalem does use surrounding-frame context internally. Its acoustic front end turns 16 kHz audio into 80-bin log-mel features (the checkpoint feature extractor stacks features at stride 2; the model input dimension is 160). The encoder downsamples the feature sequence, then runs 24 Wav2Vec2-BERT Conformer layers (16 heads, hidden size 1024). Each layer combines feed-forward blocks, full-sequence self-attention and a depthwise temporal convolution (kernel 31); the checkpoint also has an adapter with stride 2. It is not an RNN. Thus each phoneme frame can depend on context from other frames through self-attention and repeated convolutional layers.

There is **no existing switch to disable context**. The model's regular attention mask masks padding. `left_max_position_embeddings=64` and `right_max_position_embeddings=8` clip relative-position distances; they are not attention-window limits. The inference API accepts a whole waveform, not a target-time span. Cropping is possible as an experiment, but it changes the signal and sequence length; it does not turn off internal attention.

The phoneme CTC head produces frame logits, followed by softmax and greedy CTC decoding. The returned `Unit.probs` are confidence values for collapsed greedy tokens (averaged top-class frame probabilities), not separate classwise ذ and ز probabilities, and output phonemes have no timestamps. In inference, the reference transcript is used to align secondary sifat output; it does not rewrite the greedy phoneme sequence. For this audit, classwise frame posteriors were read from raw phoneme logits and averaged over a target interval located by a CTC forced alignment. These posterior values are diagnostic scores, not calibrated pronunciation probabilities.

## Recordings and method

Found `C:\Users\OMAR\Downloads\الذي.ogg` and `C:\Users\OMAR\Downloads\الزي.ogg`. Both are mono Opus/OGG at 48 kHz (1.70 s and 1.98 s); they were decoded and resampled to the API's required 16 kHz using the experiment script. The file for the requested correct **الزيتون** pronunciation was not found, so that control could not be run. The supplied labels below are the user's descriptions and have **not** been independently replay-adjudicated in this analysis.

The expected reference for both `الذي` recordings was `ٱلَّذِي`. To locate the target segment in the user-labeled `الزي.ogg`, the timing-only forced-alignment transcript was `ٱلَّزِي`; this selects the approximate position of the purportedly spoken ز without changing what the model predicts. Each posterior pair is mean frame softmax for the ذ and ز classes on the aligned target interval (one frame for the full recordings; the cropped conditions had one to three mapped frames). Whole-word predictions are greedy CTC output; cropped predictions are also reported as greedy output. Word alignment is assessed by edit-aligning that output to the expected `ٱلَّذِي` reference.

“Word only” could not be separated further: an energy-based silence trim found active signal from the start to the end of each file and removed no audio. So this is the original clip again, not an independently verified lexical segmentation. For the phone crops, the target interval was located on the full clip, then cropped with 200 ms or 50 ms of surrounding audio on each side. These local snippets are too short to yield a reliable whole-word CTC decode.

## Acoustic predictions

| Recording | Actual sound (user-labeled) | Full context | Word-only attempt (VAD trim) | Phone crop ±200 ms | Phone crop ±50 ms | Outcome |
|---|---|---|---|---|---|---|
| `الذي.ogg` | ذ (user says correct) | `ءَللَذِۦۦ`; target ذ; P(ذ)=0.9857, P(ز)=0.0042; reference edit distance 0 | Same clip/result; trim removed 0 s | Empty CTC decode; P(ذ)=0.0021, P(ز)=0.0015; no word alignment | Empty decode; P(ذ)=0.00086, P(ز)=0.00028; no word alignment | Correct full-clip output; local crops lost usable phoneme output |
| `الزي.ogg` | ز in place of expected ذ (user says error) | `ءَللَذِۦۦ`; target ذ; P(ذ)=0.9843, P(ز)=0.0028; reference edit distance 0 | Same clip/result; trim removed 0 s | Empty CTC decode; P(ذ)=0.0041, P(ز)=0.0033; no word alignment | Empty decode; P(ذ)=0.000026, P(ز)=0.000007; no word alignment | Full clip incorrectly produces the same ذ sequence as the correct sample; crops do not recover ز |
| correct `الزيتون` recording | ز (requested control) | Not run — no matching recording found | Not available | Not available | Not available | Cannot assess preservation on this word |

The full-clip result reproduces the reported failure: both recordings decode to the expected ذ-containing phoneme sequence. The pair posteriors on the timing-aligned target frame are also strongly ذ-favoring for both. The crop scores are much smaller because the snippets yield very few output frames and no greedy phoneme token; their argmax is not meaningful evidence of correct recognition.

## Runtime-only self-attention restriction

As a separate ablation, a temporary in-memory wrapper added a local mask to every discovered `Wav2Vec2BertSelfAttention` module. No model parameters were changed. The mask radius corresponded to approximately ±200 ms or ±50 ms at each layer's frame rate. This is only a per-layer attention restriction: conformer depthwise convolutions and repeated layer propagation still carry local context, so it is not a true no-context model.

| Recording | Mask per attention layer | Greedy output | Target pair score P(ذ)/P(ز) | Reference edit distance / target alignment | Interpretation |
|---|---:|---|---:|---|---|
| `الذي.ogg` | ±200 ms | `ءَممَيبِبِ` | 0.0576 / 0.0411 | 6; aligned token ب | Correct sequence damaged |
| `الزي.ogg` | ±200 ms | `ءَلَمبَسِ` | 0.0114 / 0.0394 | 6; aligned token س | Pair-score ranking flips to ز, but decoded word is badly damaged and the aligned target is س, not ز |
| `الذي.ogg` | ±50 ms | `لللمممللل` | 0.0212 / 0.0012 | 8; aligned token م | Correct sequence damaged |
| `الزي.ogg` | ±50 ms | `َملللءلم` | 0.0170 / 0.0018 | 7; aligned token ل | Still favors ذ; decoded word badly damaged |

The local mask demonstrates that attention context can affect logits, but restricting it does **not** produce a usable fix: ±200 ms only flips the wrong sample's isolated pair score while corrupting both full phoneme sequences; ±50 ms also corrupts both and does not flip the target score for `الزي.ogg`. A phoneme-level score flip without a valid decoded/aligned word is not a successful result.

## Interpretation and limits

This experiment does not establish that context caused the original ذ/ز confusion. The strong ذ output on both full recordings could reflect acoustic confusion, an expected-sequence bias learned by the acoustic model, the user-labeled clip content, or other sample-specific factors. Removing silence did nothing. Isolated phone crops lost CTC output and alignment. Restricting attention changed predictions but damaged all other phones in the short word and the correct example.

The current model has no supported context-window configuration. A proper model-level ablation would require a separately instantiated inference-only attention mask experiment plus explicit evaluation across correctly labeled examples and other phonemes; convolutional context would need separate treatment to claim context was disabled. The tiny snippets here cannot evaluate word-level Tajweed behavior.

**Conclusion:** Context influences the model computations, but these recordings do not show a reliable context-reduction improvement. Do not change the original model's inference behavior based on this result. The next useful test is to supply the missing `الزيتون` audio and independently verify the spoken phones and target intervals in all recordings, then compare raw logits and CTC alignment on those expert-labeled spans.

## Reproducibility and integrity

- Isolated runner: [`run_context_experiment.py`](../../../experiments/zay_dhal_context_experiment/run_context_experiment.py)
- Raw diagnostic output: [`results.json`](../../../experiments/zay_dhal_context_experiment/results.json)
- Checkpoint SHA-256 before and after inference: `6b6a2e85303d17ff0f3af5e1fc79ac83daecee409c756ddf27f0ced59393bb41` (unchanged)
- Runtime: CPU-only PyTorch 2.8.0 using Muaalem's default bfloat16 dtype; Transformers 4.55.2 (checkpoint config records 4.55.4); noise reduction disabled by its default environment setting.
- Experimental code patched attention methods only in memory and restored the original forwards after each call. It writes only `results.json` under the isolated experiment folder; user recordings and checkpoint were not overwritten.

## Code traced

- [`inference.py`](../../../src/quran_muaalem/inference.py): required sampling rate, preprocessing, feature extraction, raw model call, softmax/CTC decoding, and reference-dependent sifat alignment.
- [`modeling_multi_level_ctc.py`](../../../src/quran_muaalem/modeling/modeling_multi_level_ctc.py): Wav2Vec2-BERT encoder and independent linear CTC heads; forward exposes per-frame logits.
- [`decode.py`](../../../src/quran_muaalem/decode.py): greedy collapse and confidence values for collapsed top-class tokens.
- The installed Transformers Wav2Vec2-BERT implementation supplies the 24 Conformer blocks, self-attention mask application, and temporal convolution. The checkpoint config confirms 24 hidden layers, kernel 31, adapter stride 2, and relative-position distance clipping (64 left / 8 right).
