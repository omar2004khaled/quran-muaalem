# exp_f_ctc_only: Pure 11-CTC-Head Result (zero extra heads)

Model: unmodified `obadx/muaalem-model-v3_2` + 24+1 LoRA (r=16) + the original 11 CTC heads (3,353,675 trainable params).
Trained on `v2_pure_ctc_targets.jsonl` (same targets as HF `v2.0.0-pure-ctc`) + 6-bucket Golden Replay. Best checkpoint: epoch 2.5.

## Results (unseen reciters, 609 test clips)

| System | RealF1 | GhF1 | OvAcc | ErrDetF1 | FPR | Manual 5 |
|---|---:|---:|---:|---:|---:|---:|
| Pretrained v3.2 | 0.3863 | 0.3796 | 0.6289 | 0.6979 | 0.2129 | 0/5 |
| exp_d (+2 aux heads, + fusion) | 0.8166 | 0.7831 | 0.9278 | 0.9509 | 0.1032 | 5/5 |
| exp_f strict best-hypothesis decode | 0.6800 | 0.4902 | 0.8473 | 0.8979 | 0.3097 | 1/5 |
| exp_f + rk rule (rk_w >= 0.10, chosen on val only) | 0.6756 | 0.4902 | 0.8473 | 0.8988 | 0.3355 | **4/5** |
| exp_f + learned post-hoc decoder (fit on val only) | 0.7092 | 0.6956 | 0.8424 | 0.8914 | 0.2323 | 1/5 |

## Natural recitation (580 test clips)
- Natural PER 0.00139 (pretrained 0.00188).
- Clean Meem slots: Izhar 226/249, canonical Ikhfa 87/101, canonical Idgham **82/86** (exp_d's aux head scored 12/86 here; this problem disappears without the aux heads).

## 5 manual voices (held out, never used to fit anything)
Pass: idgham-h-ng, ikhfa-h-ng, izhar-h-g, izhar-h-ng. **Fail: idgham-h-g** (hiding + full ghunnah where Idgham is required).
For idgham-h-g the CTC heads give essentially no concealment evidence (rk_w ~ 0.0001, mk_w ~ 0.03-0.04); the exp_d span head caught it at 0.71.

## Honest conclusions
1. Pure 11-head fine-tuning works and does not damage natural recitation, but it is weaker than exp_d on synthetic metrics (OvAcc 0.847 vs 0.928, FPR 0.31 vs 0.10).
2. Pure 11 heads reach 4/5 manual; 5/5 so far needs the 2 extra heads. I did not tune anything on idgham-h-g, since that would be fitting to the test clip.
3. The learned decoder improves GhF1 on synthetic test but fails on real voices (1/5): it overfits synthetic acoustics. Do not use it.
4. Ghunnah length (insufficient vs full) is poorly separated by CTC token counts: 138/302 full_sustained were decoded as insufficient in the strict mode.
5. For the joint fine-tune, the HF dataset `v2.0.0-pure-ctc` is valid with standard Muaalem. Real recorded errors (like the 5 manual clips) would help more than more synthetic clips.

Artifacts: `adapters/exp_f_ctc_only/best_lora`, `checkpoints/exp_f_ctc_only/best_ctc_heads.pt`, `evaluation/exp_f_ctc_only_eval.json`, `evaluation/exp_f_decoder_eval.json`, `evaluation/exp_f_rk_rule_eval.json`.
