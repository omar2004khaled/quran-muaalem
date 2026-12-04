"""Phase 6: Resumable Stage 3 LoRA (r=16, 24 encoder layers + adapter attention) + 11 CTC Heads Trainer."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor

sys.path.insert(0, r"D:\quran-muaalem\src")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from quran_muaalem.modeling.multi_level_tokenizer import MultiLevelTokenizer
from dataset_utils import (
    ALL_11_LEVELS,
    CTCBatchCollator,
    build_epoch_step_plan,
    inject_stage3_lora_and_unfreeze_heads,
    load_muaalem_base_model,
    load_stage3_records,
)
from eval_utils import run_inference_on_records, summarize_natural_eval, summarize_synthetic_eval

ROOT = Path(r"E:\Muaalem_Tajweed_Dataset\stage3_training")
DEFAULT_CFG = ROOT / "configs" / "stage3_training_config.json"


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_cosine_warmup_scheduler(optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def load_wave_items(recs: list[dict], max_duration_sec: float | None = None) -> list[dict]:
    items = []
    for r in recs:
        if max_duration_sec is not None and float(r["duration"]) > max_duration_sec:
            continue
        w, sr = sf.read(r["audio_path"], dtype="float32")
        if w.ndim == 2:
            w = w.mean(axis=1)
        items.append({"wave": w, "level_token_ids": r["level_token_ids"], "meta": r})
    return items


def run_validation(
    model,
    fe,
    tokenizer,
    syn_val: list[dict],
    nat_val: list[dict],
    device: torch.device,
    dtype: torch.dtype,
    base_nat_ref: dict | None,
    cfg: dict,
) -> dict:
    id_to_shidda = tokenizer.sifat_to_en_vocab["shidda_or_rakhawa"]
    syn_out = run_inference_on_records(model, fe, tokenizer, syn_val, device=device, dtype=dtype, batch_size=4)
    syn_metrics = summarize_synthetic_eval(syn_out, id_to_shidda)
    syn_metrics.pop("rows", None)

    nat_out = run_inference_on_records(model, fe, tokenizer, nat_val, device=device, dtype=dtype, batch_size=4)
    nat_metrics = summarize_natural_eval(nat_out, tokenizer)
    nat_metrics.pop("clips", None)

    tr_cfg = cfg["training"]
    nat_per = nat_metrics["overall_per"]
    nat_izhar = (nat_metrics["buckets"].get("izhar_clean", {}).get("preservation_rate") or 0.0)
    nat_ikhfa = (nat_metrics["buckets"].get("canonical_ikhfa_shafawi", {}).get("preservation_rate") or 0.0)
    nat_noon = (nat_metrics["buckets"].get("noon_ikhfa_haqiqi", {}).get("preservation_rate") or 0.0)

    if base_nat_ref is None:
        base_nat_ref = {
            "per": nat_per,
            "izhar": nat_izhar,
            "ikhfa": nat_ikhfa,
            "noon": nat_noon,
        }

    per_delta = nat_per - base_nat_ref["per"]
    izhar_floor = min(float(tr_cfg["nat_val_izhar_min_acc"]), base_nat_ref["izhar"] - 0.025)
    ikhfa_floor = min(float(tr_cfg["nat_val_ikhfa_min_recall"]), base_nat_ref["ikhfa"] - 0.025)
    noon_floor = min(float(tr_cfg["nat_val_noon_min_acc"]), base_nat_ref["noon"] - 0.025)

    guardrail_ok = (
        per_delta <= float(tr_cfg["nat_val_per_max_regression"])
        and nat_izhar >= izhar_floor
        and nat_ikhfa >= ikhfa_floor
        and nat_noon >= noon_floor
    )

    # Selection metric: strict synthetic F1 + pair consistency minus soft penalty if natural guardrail slips
    val_score = 0.65 * syn_metrics["incorrect_strict_f1"] + 0.35 * syn_metrics["pair_strict_consistency"]
    if not guardrail_ok:
        penalty = (
            max(0.0, per_delta - float(tr_cfg["nat_val_per_max_regression"])) * 5.0
            + max(0.0, izhar_floor - nat_izhar) * 2.0
            + max(0.0, ikhfa_floor - nat_ikhfa) * 2.0
            + max(0.0, noon_floor - nat_noon) * 2.0
        )
        val_score -= penalty

    return {
        "val_score": round(float(val_score), 5),
        "guardrail_ok": bool(guardrail_ok),
        "nat_per_delta": round(float(per_delta), 5),
        "synthetic_val": syn_metrics,
        "natural_val": nat_metrics,
    }


def save_training_checkpoint(
    ckpt_dir: Path,
    model,
    optimizer,
    scheduler,
    state: dict,
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    torch.save(model.base_model.model.level_to_lm_head.state_dict(), ckpt_dir / "ctc_heads.pt")
    full_state = dict(state)
    full_state["optimizer"] = optimizer.state_dict()
    full_state["scheduler"] = scheduler.state_dict()
    full_state["py_rng"] = random.getstate()
    full_state["np_rng"] = np.random.get_state()
    full_state["torch_rng"] = torch.get_rng_state()
    full_state["cuda_rng"] = torch.cuda.get_rng_state_all()
    torch.save(full_state, ckpt_dir / "trainer_state.pt")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CFG)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    set_all_seeds(seed)

    assert torch.cuda.is_available(), "CUDA required for training."
    device = torch.device("cuda:0")
    dtype = torch.bfloat16

    paths = cfg["paths"]
    ckpt_root = Path(paths["checkpoints_dir"])
    adapters_root = Path(paths["adapters_dir"])
    logs_root = Path(paths["logs_dir"])
    for d in (ckpt_root, adapters_root, logs_root):
        d.mkdir(parents=True, exist_ok=True)

    history_path = logs_root / "training_history.jsonl"

    fe = AutoFeatureExtractor.from_pretrained(cfg["base_model_snapshot"])
    tokenizer = MultiLevelTokenizer(cfg["base_model_snapshot"])
    collator = CTCBatchCollator(fe)

    data = load_stage3_records(cfg)
    max_dur = float(cfg["training"]["max_train_duration_sec"])
    syn_pairs_step = int(cfg["training"]["synthetic_pairs_per_step"])
    rep_clips_step = int(cfg["training"]["replay_clips_per_step"])
    mbs = int(cfg["training"]["micro_batch_size"])
    max_epochs = int(cfg["training"]["max_epochs"])

    # Pre-count exact total optimizer steps across max_epochs using matched-pair blocks
    epoch_plans = [
        build_epoch_step_plan(
            data["syn_train"], data["rep_train"], syn_pairs_step, rep_clips_step, max_dur, ep, seed
        )
        for ep in range(max_epochs)
    ]
    steps_per_epoch = len(epoch_plans[0])
    total_steps = sum(len(pl) for pl in epoch_plans)
    warmup_steps = max(1, int(round(float(cfg["scheduler"]["warmup_ratio"]) * total_steps)))

    print(
        f"[Train Init] syn_train={len(data['syn_train'])}, rep_train={len(data['rep_train'])}, "
        f"syn_val={len(data['syn_val'])}, nat_val={len(data['nat_val'])}, "
        f"steps/epoch={steps_per_epoch}, total_steps={total_steps}, warmup={warmup_steps}, "
        f"mbs={mbs}, max_dur={max_dur}s",
        flush=True,
    )

    # Load model & inject LoRA + 11 unfrozen CTC heads
    base_model = load_muaalem_base_model(cfg, device=device)
    model = inject_stage3_lora_and_unfreeze_heads(base_model, cfg)

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and "level_to_lm_head" in n]
    assert set(map(id, lora_params)).isdisjoint(set(map(id, head_params)))
    print(
        f"[Train Init] Trainable params: LoRA={sum(p.numel() for p in lora_params):,}, "
        f"11 CTC Heads={sum(p.numel() for p in head_params):,}, "
        f"Total={sum(p.numel() for p in lora_params + head_params):,}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": float(cfg["optimizer"]["lr_lora"]), "weight_decay": float(cfg["optimizer"]["weight_decay"])},
            {"params": head_params, "lr": float(cfg["optimizer"]["lr_heads"]), "weight_decay": float(cfg["optimizer"]["weight_decay"])},
        ],
        betas=tuple(cfg["optimizer"]["betas"]),
        eps=float(cfg["optimizer"]["eps"]),
    )
    scheduler = make_cosine_warmup_scheduler(optimizer, warmup_steps=warmup_steps, total_steps=total_steps)

    start_epoch = 0
    step_in_epoch_resume = 0
    global_step = 0
    best_score = -1e9
    best_guardrail_score = -1e9
    base_nat_ref = None
    no_improve_evals = 0
    best_eval_record = None

    latest_ckpt = ckpt_root / "latest"
    if args.resume and (latest_ckpt / "trainer_state.pt").exists():
        print(f"[Resume] Loading checkpoint state from {latest_ckpt}...", flush=True)
        from peft import load_peft_weights, set_peft_model_state_dict
        adapter_sf = load_peft_weights(str(latest_ckpt), device=str(device))
        set_peft_model_state_dict(model, adapter_sf)
        ctc_st = torch.load(latest_ckpt / "ctc_heads.pt", map_location=device, weights_only=True)
        model.base_model.model.level_to_lm_head.load_state_dict(ctc_st, strict=True)
        tr_state = torch.load(latest_ckpt / "trainer_state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(tr_state["optimizer"])
        scheduler.load_state_dict(tr_state["scheduler"])
        start_epoch = int(tr_state["epoch"])
        step_in_epoch_resume = int(tr_state["step_in_epoch"])
        global_step = int(tr_state["global_step"])
        best_score = float(tr_state["best_score"])
        best_guardrail_score = float(tr_state["best_guardrail_score"])
        base_nat_ref = tr_state["base_nat_ref"]
        no_improve_evals = int(tr_state["no_improve_evals"])
        best_eval_record = tr_state["best_eval_record"]
        random.setstate(tr_state["py_rng"])
        np.random.set_state(tr_state["np_rng"])
        torch.set_rng_state(tr_state["torch_rng"])
        torch.cuda.set_rng_state_all(tr_state["cuda_rng"])
        print(f"[Resume] Restored epoch={start_epoch}, step_in_epoch={step_in_epoch_resume}, global_step={global_step}", flush=True)

    # Epoch 0 baseline validation
    if global_step == 0 and start_epoch == 0 and step_in_epoch_resume == 0:
        t0 = time.perf_counter()
        v0 = run_validation(model, fe, tokenizer, data["syn_val"], data["nat_val"], device, dtype, None, cfg)
        base_nat_ref = {
            "per": v0["natural_val"]["overall_per"],
            "izhar": v0["natural_val"]["buckets"].get("izhar_clean", {}).get("preservation_rate") or 0.0,
            "ikhfa": v0["natural_val"]["buckets"].get("canonical_ikhfa_shafawi", {}).get("preservation_rate") or 0.0,
            "noon": v0["natural_val"]["buckets"].get("noon_ikhfa_haqiqi", {}).get("preservation_rate") or 0.0,
        }
        v0["nat_per_delta"] = 0.0
        entry0 = {"event": "val", "epoch": 0.0, "global_step": 0, "elapsed_sec": round(time.perf_counter() - t0, 2), **v0}
        with open(history_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(entry0, ensure_ascii=False) + "\n")
        print(
            f"[Epoch 0.0 BASELINE] syn_val strict_F1={v0['synthetic_val']['incorrect_strict_f1']:.4f} "
            f"(rec={v0['synthetic_val']['incorrect_strict_recall']:.4f}, fpr={v0['synthetic_val']['correct_izhar_fpr']:.4f}, "
            f"broad_rec={v0['synthetic_val']['broad_detection']['recall']:.4f}), "
            f"nat_val PER={base_nat_ref['per']:.4f}, nat_izhar={base_nat_ref['izhar']}, "
            f"nat_ikhfa={base_nat_ref['ikhfa']}, nat_noon={base_nat_ref['noon']}",
            flush=True,
        )

    half_step = max(1, steps_per_epoch // 2)
    stop_early = False
    t_train_start = time.perf_counter()

    for ep in range(start_epoch, max_epochs):
        if stop_early:
            break
        plan = epoch_plans[ep]
        model.train()
        running_loss = 0.0
        running_syn_loss = 0.0
        running_rep_loss = 0.0
        running_n = 0

        s_start = step_in_epoch_resume if ep == start_epoch else 0
        step_in_epoch_resume = 0

        for step_idx in range(s_start, len(plan)):
            block_recs = plan[step_idx]
            # Sort inside optimizer block by duration so micro-batches pack efficiently if mbs > 1!
            block_recs_sorted = sorted(block_recs, key=lambda r: float(r["duration"]))
            total_clips_in_block = len(block_recs_sorted)

            optimizer.zero_grad(set_to_none=True)
            block_loss_sum = 0.0

            for mb_start in range(0, total_clips_in_block, mbs):
                sub_recs = block_recs_sorted[mb_start : mb_start + mbs]
                sub_items = load_wave_items(sub_recs, max_duration_sec=None)
                batch = collator(sub_items)
                inp = batch["input_features"].to(device=device, dtype=dtype)
                mask = batch["attention_mask"].to(device=device, dtype=torch.long)
                labels = {k: v.to(device=device) for k, v in batch["labels"].items()}

                out = model(input_features=inp, attention_mask=mask, labels=labels, return_dict=True)
                raw_loss = out.loss
                if not torch.isfinite(raw_loss):
                    raise RuntimeError(f"Non-finite training loss at epoch={ep} step={step_idx}: {raw_loss}")

                weight_frac = len(sub_recs) / float(total_clips_in_block)
                scaled_loss = raw_loss * weight_frac
                scaled_loss.backward()

                lv = float(raw_loss.item())
                block_loss_sum += lv * weight_frac
                if all(r["is_synthetic"] for r in sub_recs):
                    running_syn_loss += lv * len(sub_recs)
                elif all(not r["is_synthetic"] for r in sub_recs):
                    running_rep_loss += lv * len(sub_recs)

            gnorm = float(
                torch.nn.utils.clip_grad_norm_(lora_params + head_params, float(cfg["optimizer"]["grad_clip_norm"]))
            )
            optimizer.step()
            scheduler.step()
            global_step += 1
            running_loss += block_loss_sum
            running_n += 1

            if global_step % 15 == 0:
                print(
                    f"  [Ep {ep+1}/{max_epochs} Step {step_idx+1}/{len(plan)} (g={global_step})] "
                    f"loss={running_loss/running_n:.4f} grad={gnorm:.2f} "
                    f"lr_lora={optimizer.param_groups[0]['lr']:.2e} "
                    f"vram_alloc={torch.cuda.max_memory_allocated(device)/(1024**2):.0f}MiB",
                    flush=True,
                )

            is_half = bool(cfg["training"]["eval_every_half_epoch"]) and (step_idx + 1 == half_step)
            is_end = (step_idx + 1 == len(plan))
            if is_half or is_end:
                ep_float = round(ep + (step_idx + 1) / float(len(plan)), 2)
                t_v = time.perf_counter()
                v_res = run_validation(
                    model, fe, tokenizer, data["syn_val"], data["nat_val"], device, dtype, base_nat_ref, cfg
                )
                train_avg_loss = round(running_loss / max(1, running_n), 4)
                entry = {
                    "event": "val",
                    "epoch": ep_float,
                    "global_step": global_step,
                    "train_avg_loss": train_avg_loss,
                    "eval_sec": round(time.perf_counter() - t_v, 2),
                    **v_res,
                }
                with open(history_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")

                sv = v_res["synthetic_val"]
                nv = v_res["natural_val"]
                print(
                    f"[VAL Ep {ep_float:.2f}] loss={train_avg_loss:.4f} | "
                    f"strict_F1={sv['incorrect_strict_f1']:.4f} (rec={sv['incorrect_strict_recall']:.4f}, "
                    f"prec={sv['incorrect_strict_precision']:.4f}, fpr={sv['correct_izhar_fpr']:.4f}, "
                    f"pair_strict={sv['pair_strict_consistency']:.4f}, broad_rec={sv['broad_detection']['recall']:.4f}) | "
                    f"nat_PER={nv['overall_per']:.4f} (Δ={v_res['nat_per_delta']:+.4f}), "
                    f"nat_izhar={nv['buckets']['izhar_clean']['preservation_rate']}, "
                    f"nat_ikhfa={nv['buckets']['canonical_ikhfa_shafawi']['preservation_rate']}, "
                    f"nat_noon={nv['buckets']['noon_ikhfa_haqiqi']['preservation_rate']}, "
                    f"guardrail={v_res['guardrail_ok']}, score={v_res['val_score']:.4f}",
                    flush=True,
                )

                # Save epoch/half-epoch checkpoint & track best
                tag_dir = ckpt_root / f"epoch_{ep_float:.2f}"
                state_payload = {
                    "epoch": ep + (1 if is_end else 0),
                    "step_in_epoch": 0 if is_end else (step_idx + 1),
                    "global_step": global_step,
                    "best_score": best_score,
                    "best_guardrail_score": best_guardrail_score,
                    "base_nat_ref": base_nat_ref,
                    "no_improve_evals": no_improve_evals,
                    "best_eval_record": best_eval_record,
                }
                save_training_checkpoint(tag_dir, model, optimizer, scheduler, state_payload)

                improved = False
                sc = v_res["val_score"]
                if v_res["guardrail_ok"] and sc > best_guardrail_score + 1e-4:
                    best_guardrail_score = sc
                    best_score = max(best_score, sc)
                    improved = True
                elif best_guardrail_score < -1e8 and sc > best_score + 1e-4:
                    best_score = sc
                    improved = True

                if improved:
                    no_improve_evals = 0
                    best_eval_record = entry
                    best_dir = adapters_root / "best_lora"
                    best_dir.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(str(best_dir))
                    torch.save(model.base_model.model.level_to_lm_head.state_dict(), best_dir / "ctc_heads.pt")
                    (best_dir / "best_metrics.json").write_text(json.dumps(entry, indent=2, ensure_ascii=False), encoding="utf-8")
                    print(f"  >>> NEW BEST CHECKPOINT SAVED @ Epoch {ep_float:.2f} (score={sc:.4f}) <<<", flush=True)
                else:
                    no_improve_evals += 1
                    print(f"  [EarlyStop Monitor] no improvement evals = {no_improve_evals}/{cfg['training']['early_stopping_patience_evals']}", flush=True)

                state_payload["best_score"] = best_score
                state_payload["best_guardrail_score"] = best_guardrail_score
                state_payload["no_improve_evals"] = no_improve_evals
                state_payload["best_eval_record"] = best_eval_record
                save_training_checkpoint(latest_ckpt, model, optimizer, scheduler, state_payload)

                if no_improve_evals >= int(cfg["training"]["early_stopping_patience_evals"]):
                    print(f"[Early Stopping] Triggered at Epoch {ep_float:.2f}.", flush=True)
                    stop_early = True
                    break

                model.train()

    # Save final adapter
    final_dir = adapters_root / "final_lora"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    torch.save(model.base_model.model.level_to_lm_head.state_dict(), final_dir / "ctc_heads.pt")

    total_time = round(time.perf_counter() - t_train_start, 2)
    run_summary = {
        "completed": True,
        "stopped_early": stop_early,
        "total_training_sec": total_time,
        "global_step": global_step,
        "best_eval": best_eval_record,
        "best_adapter_dir": str(adapters_root / "best_lora"),
        "peak_vram_alloc_mib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1),
        "peak_vram_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 1),
    }
    (logs_root / "train_summary.json").write_text(json.dumps(run_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[TRAIN COMPLETE] elapsed={total_time:.1f}s, peak_vram={run_summary['peak_vram_alloc_mib']} MiB", flush=True)


if __name__ == "__main__":
    main()
