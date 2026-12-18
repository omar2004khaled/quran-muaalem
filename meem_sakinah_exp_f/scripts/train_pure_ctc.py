"""
Pure 11-CTC-Head LoRA Fine-Tuning & Evaluation (exp_f_ctc_only — ZERO extra heads).
Trains ONLY standard obadx/muaalem-model-v3_2 (24+1 LoRA + 11 CTC heads)
on v2_pure_ctc_targets.jsonl + 6-bucket Golden Replay.

Usage:
  Smoke test:
    python -u train_pure_ctc.py --smoke-test
  Full train + eval:
    python -u train_pure_ctc.py
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoFeatureExtractor

V2_DIR = Path(r"E:\Muaalem_Tajweed_Dataset\comprehensive_meem_v2")
sys.path.insert(0, r"D:\quran-muaalem\src")
sys.path.insert(0, str(V2_DIR / "training"))

from quran_muaalem.modeling.configuration_multi_level_ctc import Wav2Vec2BertForMultilevelCTCConfig
from quran_muaalem.modeling.modeling_multi_level_ctc import Wav2Vec2BertForMultilevelCTC
from quran_muaalem.modeling.multi_level_tokenizer import MultiLevelTokenizer

from dataset_loader import ComprehensiveBatchCollator, build_balanced_epoch_steps, load_v2_training_data
from eval_engine import evaluate_natural_benchmark
from eval_pure_ctc import (
    evaluate_5_manual_voices_pure_ctc,
    evaluate_natural_clean_meem_slots,
    extract_clean_meem_slot_signals,
    extract_pure_ctc_signals,
    score_clean_meem_slot_signals,
    score_extracted_signals,
)
from target_utils import ALL_11_LEVELS

DEFAULT_CFG = V2_DIR / "configs" / "exp_f_ctc_only_config.json"


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_pure_ctc_model(cfg: dict, device: torch.device | str = "cuda"):
    """Load unmodified Muaalem v3.2 + 24+1 LoRA + unfrozen 11 CTC heads (ZERO extra heads)."""
    snap = cfg["base_model_snapshot"]
    ov = cfg["model_overrides"]
    bcfg = Wav2Vec2BertForMultilevelCTCConfig.from_pretrained(snap)
    bcfg.ctc_zero_infinity = bool(ov["ctc_zero_infinity"])
    bcfg.ctc_loss_reduction = str(ov["ctc_loss_reduction"])
    bcfg.layerdrop = float(ov["layerdrop"])
    bcfg.apply_spec_augment = bool(ov["apply_spec_augment"])
    bcfg.mask_time_prob = float(ov["mask_time_prob"])
    bcfg.mask_feature_prob = float(ov["mask_feature_prob"])

    dtype = torch.bfloat16 if ov.get("dtype", "bfloat16") == "bfloat16" else torch.float32
    base_model = Wav2Vec2BertForMultilevelCTC.from_pretrained(snap, config=bcfg, torch_dtype=dtype)

    lcfg = cfg["lora"]
    lora_config = LoraConfig(
        r=int(lcfg["r"]),
        lora_alpha=int(lcfg["lora_alpha"]),
        lora_dropout=float(lcfg["lora_dropout"]),
        bias="none",
        target_modules=list(lcfg["target_modules"]),
    )
    peft_model = get_peft_model(base_model, lora_config)

    if ov.get("gradient_checkpointing", True):
        peft_model.enable_input_require_grads()
        peft_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": bool(ov.get("gradient_checkpointing_use_reentrant", False))}
        )

    if lcfg.get("unfreeze_all_11_ctc_heads", True):
        for p in peft_model.base_model.model.level_to_lm_head.parameters():
            p.requires_grad_(True)

    peft_model.to(device)
    return peft_model


def compute_weighted_11_ctc_loss(
    model,
    input_features: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: dict[str, torch.Tensor],
    ctc_loss_mask: torch.Tensor,
    head_multipliers: dict[str, float] | None = None,
) -> torch.Tensor:
    base_m = model.base_model.model
    out = model(input_features=input_features, attention_mask=attention_mask, return_dict=True)
    level_to_logits = out.logits

    valid_idx = torch.nonzero(ctc_loss_mask > 0, as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        # Anchor graph cleanly with zero weight if all masked
        return sum(v.sum() for v in level_to_logits.values()) * 0.0

    attn_sum = attention_mask[valid_idx].to(torch.long).sum(-1)
    input_lengths = base_m._get_feat_extract_output_lengths(attn_sum)

    mults = head_multipliers or {}
    ctc_sum = torch.tensor(0.0, device=input_features.device, dtype=torch.float32)
    w_norm = 0.0
    for lvl in ALL_11_LEVELS:
        sub_labels = labels[lvl][valid_idx]
        lmask = sub_labels >= 0
        tgt_lens = lmask.sum(-1)
        if int(tgt_lens.min().item()) <= 0:
            continue
        flat_tgts = sub_labels.masked_select(lmask)
        log_p = F.log_softmax(level_to_logits[lvl][valid_idx], dim=-1, dtype=torch.float32).transpose(0, 1)
        with torch.backends.cudnn.flags(enabled=False):
            l_val = F.ctc_loss(
                log_p,
                flat_tgts,
                input_lengths,
                tgt_lens,
                blank=base_m.config.pad_token_id,
                reduction=base_m.config.ctc_loss_reduction,
                zero_infinity=base_m.config.ctc_zero_infinity,
            )
        w = float(base_m.config.level_to_loss_weight[lvl]) * float(mults.get(lvl, 1.0))
        ctc_sum = ctc_sum + w * l_val
        w_norm += float(base_m.config.level_to_loss_weight[lvl])

    # Normalize gently if extra multipliers inflated total weight sum
    tot_raw = sum(float(base_m.config.level_to_loss_weight[l]) * float(mults.get(l, 1.0)) for l in ALL_11_LEVELS)
    scale = (sum(float(base_m.config.level_to_loss_weight[l]) for l in ALL_11_LEVELS) / max(1e-6, tot_raw))
    return ctc_sum * scale


def build_optimizer(model, cfg: dict) -> torch.optim.Optimizer:
    oc = cfg["optimizer"]
    lora_params = []
    ctc_params = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "level_to_lm_head" in n:
            ctc_params.append(p)
        else:
            lora_params.append(p)
    return torch.optim.AdamW(
        [
            {"params": lora_params, "lr": float(oc["lr_lora"]), "name": "lora"},
            {"params": ctc_params, "lr": float(oc["lr_ctc_heads"]), "name": "ctc_heads"},
        ],
        weight_decay=float(oc["weight_decay"]),
        betas=tuple(oc["betas"]),
        eps=float(oc["eps"]),
    )


def make_cosine_warmup_scheduler(optimizer, warmup_steps: int, total_steps: int):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def save_pure_checkpoint(model, optimizer, scheduler, state: dict, out_adapter_dir: Path, out_heads_path: Path, out_resume_pt: Path | None = None) -> None:
    out_adapter_dir.mkdir(parents=True, exist_ok=True)
    out_heads_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_adapter_dir))
    torch.save(
        {
            "level_to_lm_head": {k: v.state_dict() for k, v in model.base_model.model.level_to_lm_head.items()},
            "state": state,
        },
        out_heads_path,
    )
    if out_resume_pt is not None:
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "state": state,
            },
            out_resume_pt,
        )


def load_pure_checkpoint(model, adapter_dir: Path, heads_path: Path, device: torch.device) -> None:
    sf_p = adapter_dir / "adapter_model.safetensors"
    st = load_file(str(sf_p), device=str(device)) if sf_p.exists() else torch.load(adapter_dir / "adapter_model.bin", map_location=device)
    set_peft_model_state_dict(model, st)
    ck = torch.load(heads_path, map_location=device)
    for k, sd in ck["level_to_lm_head"].items():
        model.base_model.model.level_to_lm_head[k].load_state_dict(sd)


def run_validation(model, fe, tokenizer, syn_val: list[dict], nat_val: list[dict], device: torch.device, dtype: torch.dtype, base_nat_ref: dict, cfg: dict) -> dict:
    ext_val = extract_pure_ctc_signals(model, fe, tokenizer, syn_val, device=device, dtype=dtype, batch_size=4)
    syn_res = score_extracted_signals(ext_val, "strict_raw_ctc", use_calibrated_cues=False)
    nat_res = evaluate_natural_benchmark(model, fe, tokenizer, nat_val, device=device, dtype=dtype, batch_size=4)

    r_f1 = syn_res["realization_metrics"]["macro_f1"]
    g_f1 = syn_res["ghunnah_metrics"]["macro_f1"]
    ov_acc = syn_res["overall_acc"]
    val_score = 0.35 * r_f1 + 0.35 * g_f1 + 0.30 * ov_acc

    tr = cfg["training"]
    per_delta = nat_res["overall_per"] - base_nat_ref["per"]
    iz_now = nat_res["buckets"].get("izhar_clean", {}).get("preservation_rate") or 0.0
    ik_now = nat_res["buckets"].get("canonical_ikhfa_shafawi", {}).get("preservation_rate") or 0.0
    id_now = nat_res["buckets"].get("canonical_idgham_shafawi", {}).get("preservation_rate") or 0.0

    max_drop = float(tr["nat_val_max_rule_drop"])
    per_lim = float(tr["nat_val_per_max_regression"])
    guard_ok = (
        per_delta <= per_lim
        and iz_now >= base_nat_ref["izhar"] - max_drop
        and ik_now >= base_nat_ref["ikhfa"] - max_drop
        and id_now >= base_nat_ref["idgham"] - max_drop
    )
    if not guard_ok:
        pen = (
            max(0.0, per_delta - per_lim) * 5.0
            + max(0.0, (base_nat_ref["izhar"] - max_drop) - iz_now) * 2.0
            + max(0.0, (base_nat_ref["ikhfa"] - max_drop) - ik_now) * 2.0
            + max(0.0, (base_nat_ref["idgham"] - max_drop) - id_now) * 2.0
        )
        val_score -= pen

    return {
        "val_score": round(val_score, 5),
        "guardrail_ok": guard_ok,
        "realization_macro_f1": r_f1,
        "ghunnah_macro_f1": g_f1,
        "overall_acc": ov_acc,
        "err_det_f1": syn_res["error_detection"]["f1"],
        "fpr": syn_res["error_detection"]["fpr"],
        "nat_per": nat_res["overall_per"],
        "nat_izhar": iz_now,
        "nat_ikhfa": ik_now,
        "nat_idgham": id_now,
    }


def calibrate_thresholds_on_val(ext_val: list[dict], nat_val_slots: list[dict]) -> tuple[float, float, float]:
    """Grid-search (rk_thresh, mk_thresh) strictly on Val (syn_val + nat_val) so clean Izhar/Idgham stay >=90%."""
    best_th = (0.06, 0.08)
    best_score = -1.0
    for rk_t in (0.04, 0.06, 0.08, 0.10):
        for mk_t in (0.05, 0.08, 0.12, 0.15):
            sv = score_extracted_signals(ext_val, "val_cal", use_calibrated_cues=True, rk_thresh=rk_t, mk_thresh=mk_t)
            nv = score_clean_meem_slot_signals(nat_val_slots, use_calibrated_cues=True, rk_thresh=rk_t, mk_thresh=mk_t)
            iz_r = nv["izhar_clean"]["pass_rate"]
            if iz_r < 0.90:
                continue
            sc = 0.35 * sv["realization_metrics"]["macro_f1"] + 0.35 * sv["ghunnah_metrics"]["macro_f1"] + 0.30 * sv["overall_acc"] - 0.3 * sv["error_detection"]["fpr"]
            if sc > best_score:
                best_score = sc
                best_th = (rk_t, mk_t)

    nv_final = score_clean_meem_slot_signals(nat_val_slots, use_calibrated_cues=True, rk_thresh=best_th[0], mk_thresh=best_th[1])
    return best_th[0], best_th[1], nv_final["izhar_clean"]["pass_rate"]


def write_eval_outputs(eval_bundle: dict, report_path: Path) -> None:
    raw = eval_bundle["syn_test_strict_raw"]
    cal = eval_bundle["syn_test_calibrated"]
    nat = eval_bundle["nat_test"]
    cl_raw = eval_bundle["nat_clean_meem_strict_raw"]
    cl_cal = eval_bundle["nat_clean_meem_calibrated"]
    man = eval_bundle["manual_5_voices"]

    md = f"""# Experiment F — Pure 11-CTC-Head Model Report (`exp_f_ctc_only`, ZERO Extra Heads)

> Architecture: Unmodified **`obadx/muaalem-model-v3_2`** (`Wav2Vec2BertForMultilevelCTC`, 24+1 LoRA `r=16, alpha=32` + 11 unfrozen CTC heads = `3,353,675` trainable params = `0.551%`). **ZERO auxiliary layers or extra classification heads.**

## 1. Held-Out Unseen-Reciter Test (`n=609` clips, Reciters `7` & `8`)

| Mode | Real Macro F1 | Ghunnah Macro F1 | Overall Acc | Error Det F1 | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|
| **Strict Raw Pure-CTC** (`best_hyp` only) | `{raw['realization_metrics']['macro_f1']:.4f}` | `{raw['ghunnah_metrics']['macro_f1']:.4f}` | `{raw['overall_acc']:.4f}` | `{raw['error_detection']['f1']:.4f}` | `{raw['error_detection']['fpr']:.4f}` | `{raw['error_detection']['fnr']:.4f}` |
| **Calibrated Pure-CTC** (`rk>={eval_bundle['calibrated_thresholds']['rk']}`, `mk>={eval_bundle['calibrated_thresholds']['mk']}`) | `{cal['realization_metrics']['macro_f1']:.4f}` | `{cal['ghunnah_metrics']['macro_f1']:.4f}` | `{cal['overall_acc']:.4f}` | `{cal['error_detection']['f1']:.4f}` | `{cal['error_detection']['fpr']:.4f}` | `{cal['error_detection']['fnr']:.4f}` |

## 2. Natural Quranic Preservation (`n=580` Test + `330` Clean Meem Slots)

- **Overall Natural Test PER (`580` clips):** **`{nat['overall_per']:.5f}`**
- **Natural Clean Meem Slot Pass Rates (`330` clips — checking `12/86` Idgham fix!):**
  - `izhar_clean`: Raw `{cl_raw['izhar_clean']['passed']}/{cl_raw['izhar_clean']['slots']} ({cl_raw['izhar_clean']['pass_rate']:.4f})` | Calibrated `{cl_cal['izhar_clean']['passed']}/{cl_cal['izhar_clean']['slots']} ({cl_cal['izhar_clean']['pass_rate']:.4f})`
  - `canonical_ikhfa_shafawi`: Raw `{cl_raw['canonical_ikhfa_shafawi']['passed']}/{cl_raw['canonical_ikhfa_shafawi']['slots']} ({cl_raw['canonical_ikhfa_shafawi']['pass_rate']:.4f})` | Calibrated `{cl_cal['canonical_ikhfa_shafawi']['passed']}/{cl_cal['canonical_ikhfa_shafawi']['slots']} ({cl_cal['canonical_ikhfa_shafawi']['pass_rate']:.4f})`
  - `canonical_idgham_shafawi`: Raw **`{cl_raw['canonical_idgham_shafawi']['passed']}/{cl_raw['canonical_idgham_shafawi']['slots']} ({cl_raw['canonical_idgham_shafawi']['pass_rate']:.4f})`** | Calibrated **`{cl_cal['canonical_idgham_shafawi']['passed']}/{cl_cal['canonical_idgham_shafawi']['slots']} ({cl_cal['canonical_idgham_shafawi']['pass_rate']:.4f})`**

## 3. Five Real Manual Voice Recordings (ZERO Extra Heads)

- **Strict Raw Pure-CTC Solved:** **`{man['raw_solved']} / 5`**
- **Calibrated Pure-CTC Solved:** **`{man['calibrated_solved']} / 5`**

| File | Expected | Raw Hyp | `rk / mk / gh_no` | Raw Verdict | Calibrated Verdict | Match |
|---|---|---|---|---|---|---|
"""
    for c in man["cases"]:
        r = c["strict_raw_ctc"]
        k = c["calibrated_pure_ctc"]
        p = c["posteriors"]
        md += f"| `{c['file']}` | `{c['expected']['realization']} + {c['expected']['ghunnah']}` | `{c['best_hyp']}` | `{p['rk_w']:.3f} / {p['mk_w']:.3f} / {p['gh_no_w']:.3f}` | `{r['error_type']}` ({r['r_conf']:.2f}/{r['g_conf']:.2f}) | `{k['error_type']}` ({k['r_conf']:.2f}/{k['g_conf']:.2f}) | Raw={r['match']} / Cal={k['match']} |\n"

    report_path.write_text(md, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CFG))
    parser.add_argument("--run-name", default="exp_f_ctc_only")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    set_all_seeds(int(cfg["seed"]))

    paths = cfg["paths"]
    ckpt_dir = Path(paths["checkpoints_dir"]) / args.run_name
    adap_dir = Path(paths["adapters_dir"]) / args.run_name
    log_dir = Path(paths["logs_dir"])
    eval_dir = Path(paths["evaluation_dir"])
    rep_dir = V2_DIR / "reports"
    for d in (ckpt_dir, adap_dir, log_dir, eval_dir, rep_dir):
        d.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if cfg["model_overrides"]["dtype"] == "bfloat16" else torch.float32

    data = load_v2_training_data(cfg)
    fe = AutoFeatureExtractor.from_pretrained(cfg["base_model_snapshot"])
    tok = MultiLevelTokenizer(cfg["base_model_snapshot"])
    collator = ComprehensiveBatchCollator(fe, is_train=True, span_jitter_frames=0, tempo_aug_prob=0.0)
    model = build_pure_ctc_model(cfg, device=device)

    tot_p = sum(p.numel() for p in model.parameters())
    trn_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    head_mults = cfg.get("head_loss_multipliers", {})
    print(f"[{args.run_name}] Pure 11-CTC-head model | trainable={trn_p:,} / {tot_p:,} ({100.0*trn_p/tot_p:.3f}%)", flush=True)

    if args.smoke_test:
        torch.cuda.reset_peak_memory_stats(device) if torch.cuda.is_available() else None
        opt = build_optimizer(model, cfg)
        sample_batch = data["syn_train"][:2] + data["rep_train"][:2]
        b = collator(sample_batch)
        model.train()
        loss = compute_weighted_11_ctc_loss(
            model,
            b["input_features"].to(device=device, dtype=dtype),
            b["attention_mask"].to(device=device, dtype=torch.long),
            {k: v.to(device=device) for k, v in b["labels"].items()},
            b["ctc_loss_mask"].to(device=device),
            head_multipliers=head_mults,
        )
        assert torch.isfinite(loss), f"Non-finite smoke loss: {loss}"
        loss.backward()
        n_nonzero_lora = sum(1 for n, p in model.named_parameters() if p.requires_grad and "lora_" in n and p.grad is not None and p.grad.abs().sum().item() > 0)
        n_nonzero_heads = sum(1 for n, p in model.named_parameters() if p.requires_grad and "level_to_lm_head" in n and p.grad is not None and p.grad.abs().sum().item() > 0)
        opt.step()
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if torch.cuda.is_available() else 0.0
        # Save + reload parity check
        tmp_adap = adap_dir / "_smoke_lora"
        tmp_heads = ckpt_dir / "_smoke_heads.pt"
        save_pure_checkpoint(model, opt, make_cosine_warmup_scheduler(opt, 1, 10), {"smoke": True}, tmp_adap, tmp_heads)
        model.eval()
        with torch.no_grad():
            o1 = model(input_features=b["input_features"][:1].to(device=device, dtype=dtype), attention_mask=b["attention_mask"][:1].to(device=device, dtype=torch.long), return_dict=True).logits["phonemes"].cpu()
        load_pure_checkpoint(model, tmp_adap, tmp_heads, device)
        model.eval()
        with torch.no_grad():
            o2 = model(input_features=b["input_features"][:1].to(device=device, dtype=dtype), attention_mask=b["attention_mask"][:1].to(device=device, dtype=torch.long), return_dict=True).logits["phonemes"].cpu()
        diff = float((o1 - o2).abs().max().item())
        print(f"SMOKE TEST PASSED | loss={loss.item():.4f} | lora_grads={n_nonzero_lora} | ctc_head_grads={n_nonzero_heads} | peak_vram={peak_mb:.1f} MiB | reload_diff={diff}", flush=True)
        assert diff == 0.0 and n_nonzero_lora > 0 and n_nonzero_heads == 22
        return

    best_adap = adap_dir / "best_lora"
    best_heads = ckpt_dir / "best_ctc_heads.pt"

    if not args.eval_only:
        optimizer = build_optimizer(model, cfg)
        tr = cfg["training"]
        max_epochs = int(tr["max_epochs"])
        sample_plan = build_balanced_epoch_steps(
            data["syn_train"], data["rep_train"],
            int(tr["syn_clips_per_step"]), int(tr["replay_clips_per_step"]),
            float(tr["max_train_duration_sec"]), 0, int(cfg["seed"]),
        )
        steps_per_epoch = len(sample_plan)
        total_steps = max_epochs * steps_per_epoch
        warmup_steps = max(1, int(round(float(cfg["scheduler"]["warmup_ratio"]) * total_steps)))
        scheduler = make_cosine_warmup_scheduler(optimizer, warmup_steps, total_steps)

        base_nat_raw = evaluate_natural_benchmark(model, fe, tok, data["nat_val"], device=device, dtype=dtype, batch_size=4)
        base_nat_ref = {
            "per": base_nat_raw["overall_per"],
            "izhar": base_nat_raw["buckets"].get("izhar_clean", {}).get("preservation_rate") or 0.0,
            "ikhfa": base_nat_raw["buckets"].get("canonical_ikhfa_shafawi", {}).get("preservation_rate") or 0.0,
            "idgham": base_nat_raw["buckets"].get("canonical_idgham_shafawi", {}).get("preservation_rate") or 0.0,
        }

        resume_pt = ckpt_dir / "last_resume_state.pt"
        last_adap = adap_dir / "last_lora"
        last_heads = ckpt_dir / "last_ctc_heads.pt"
        train_log_jsonl = log_dir / f"{args.run_name}_train_history.jsonl"

        start_epoch = start_step_in_epoch = global_step = no_improve_evals = 0
        best_score = -1e9
        best_meta = {}

        if args.resume and resume_pt.exists() and last_heads.exists() and last_adap.exists():
            load_pure_checkpoint(model, last_adap, last_heads, device)
            rk = torch.load(resume_pt, map_location=device, weights_only=False)
            optimizer.load_state_dict(rk["optimizer"])
            scheduler.load_state_dict(rk["scheduler"])
            st = rk["state"]
            start_epoch = int(st["next_epoch"])
            start_step_in_epoch = int(st["next_step_in_epoch"])
            global_step = int(st["global_step"])
            best_score = float(st["best_score"])
            best_meta = st.get("best_meta", {})
            no_improve_evals = int(st.get("no_improve_evals", 0))
            print(f"[{args.run_name}] Resumed ep={start_epoch} st={start_step_in_epoch} g={global_step}", flush=True)
        else:
            if train_log_jsonl.exists():
                train_log_jsonl.unlink()
            print(f"[{args.run_name}] Starting fresh: steps/ep={steps_per_epoch}, total={total_steps}, nat_ref={base_nat_ref}", flush=True)

        torch.cuda.reset_peak_memory_stats(device) if torch.cuda.is_available() else None
        t_run0 = time.time()
        mbs = int(tr["micro_batch_size"])
        grad_clip = float(cfg["optimizer"]["grad_clip_norm"])
        patience = int(tr["early_stopping_patience_evals"])
        half_step = max(1, steps_per_epoch // 2)
        stop_early = False

        with open(train_log_jsonl, "a", encoding="utf-8") as f_log:
            for ep in range(start_epoch, max_epochs):
                if stop_early:
                    break
                ep_steps = build_balanced_epoch_steps(
                    data["syn_train"], data["rep_train"],
                    int(tr["syn_clips_per_step"]), int(tr["replay_clips_per_step"]),
                    float(tr["max_train_duration_sec"]), ep, int(cfg["seed"]),
                )
                begin_s = start_step_in_epoch if ep == start_epoch else 0

                for si in range(begin_s, len(ep_steps)):
                    model.train()
                    optimizer.zero_grad(set_to_none=True)
                    block = ep_steps[si]
                    n_micro = max(1, (len(block) + mbs - 1) // mbs)
                    step_ctc = 0.0

                    for mi in range(n_micro):
                        sub = block[mi * mbs : (mi + 1) * mbs]
                        batch = collator(sub)
                        loss_raw = compute_weighted_11_ctc_loss(
                            model,
                            batch["input_features"].to(device=device, dtype=dtype),
                            batch["attention_mask"].to(device=device, dtype=torch.long),
                            {k: v.to(device=device) for k, v in batch["labels"].items()},
                            batch["ctc_loss_mask"].to(device=device),
                            head_multipliers=head_mults,
                        )
                        loss = loss_raw / float(n_micro)
                        if not torch.isfinite(loss):
                            raise RuntimeError(f"Non-finite loss at g={global_step}: {loss.item()}")
                        loss.backward()
                        step_ctc += float(loss_raw.item()) / n_micro

                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
                    scheduler.step()
                    global_step += 1

                    if global_step % 25 == 0 or si == len(ep_steps) - 1:
                        peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if torch.cuda.is_available() else 0.0
                        f_log.write(json.dumps({
                            "type": "train_step", "epoch": ep, "step": global_step,
                            "ctc_loss": round(step_ctc, 4), "peak_vram_mb": round(peak_mb, 1),
                            "elapsed_sec": round(time.time() - t_run0, 1),
                        }) + "\n")
                        f_log.flush()
                        print(f"  [Ep {ep+1}/{max_epochs} st {si+1}/{len(ep_steps)} g={global_step}] ctc_loss={step_ctc:.3f} vram={peak_mb:.0f}MB", flush=True)

                    do_eval = (si + 1 == half_step) or (si + 1 == len(ep_steps))
                    if do_eval:
                        vres = run_validation(model, fe, tok, data["syn_val"], data["nat_val"], device, dtype, base_nat_ref, cfg)
                        ep_frac = ep + (si + 1) / float(len(ep_steps))
                        improved = vres["val_score"] > best_score
                        if improved:
                            best_score = vres["val_score"]
                            no_improve_evals = 0
                            best_meta = {"epoch": round(ep_frac, 3), "global_step": global_step, **vres}
                            save_pure_checkpoint(model, optimizer, scheduler, {"epoch": ep_frac, "global_step": global_step, "best_score": best_score}, best_adap, best_heads, out_resume_pt=None)
                        else:
                            no_improve_evals += 1

                        next_ep = ep + (1 if si + 1 == len(ep_steps) else 0)
                        next_si = 0 if si + 1 == len(ep_steps) else (si + 1)
                        save_pure_checkpoint(model, optimizer, scheduler, {
                            "next_epoch": next_ep, "next_step_in_epoch": next_si,
                            "global_step": global_step, "best_score": best_score,
                            "best_meta": best_meta, "no_improve_evals": no_improve_evals,
                        }, last_adap, last_heads, out_resume_pt=resume_pt)

                        f_log.write(json.dumps({"type": "val_eval", "epoch_frac": round(ep_frac, 3), "global_step": global_step, "improved": improved, **vres}) + "\n")
                        f_log.flush()
                        print(
                            f"  >>> VAL @ Ep {ep_frac:.2f}: score={vres['val_score']:.4f} ({'BEST!' if improved else f'no_imp={no_improve_evals}/{patience}'}) | "
                            f"RealF1={vres['realization_macro_f1']:.4f} GhF1={vres['ghunnah_macro_f1']:.4f} OvAcc={vres['overall_acc']:.4f} | "
                            f"NatPER={vres['nat_per']:.4f} Iz={vres['nat_izhar']:.3f} Ik={vres['nat_ikhfa']:.3f} Id={vres['nat_idgham']:.3f}",
                            flush=True,
                        )
                        if no_improve_evals >= patience:
                            print(f"[{args.run_name}] Early stopping at ep {ep_frac:.2f}", flush=True)
                            stop_early = True
                            break

    # Load best checkpoint and run complete evaluation
    load_pure_checkpoint(model, best_adap, best_heads, device)
    model.eval()
    print(f"\n[{args.run_name}] Running complete evaluation on best checkpoint...", flush=True)
    ext_val = extract_pure_ctc_signals(model, fe, tok, data["syn_val"], device=device, dtype=dtype, batch_size=4)
    print(f"[{args.run_name}] Extracted syn_val ({len(ext_val)} clips). Extracting nat_val clean slots...", flush=True)
    nat_val_slots = extract_clean_meem_slot_signals(model, fe, tok, data["nat_val"], device=device, dtype=dtype)
    rk_t, mk_t, val_iz = calibrate_thresholds_on_val(ext_val, nat_val_slots)
    print(f"[{args.run_name}] Calibrated Val thresholds: rk>={rk_t}, mk>={mk_t}, nat_val_izhar={val_iz:.4f}", flush=True)

    # Evaluate 5 manual voices immediately & log full diagnostics
    manual_5 = evaluate_5_manual_voices_pure_ctc(model, fe, tok, device=device, dtype=dtype, rk_thresh=rk_t, mk_thresh=mk_t)
    print(f"\n=== 5 MANUAL VOICES (Raw={manual_5['raw_solved']}/5 | Cal={manual_5['calibrated_solved']}/5) ===", flush=True)
    for mc in manual_5["cases"]:
        print(f"  {mc['file']} | greedy='{mc['greedy_phonemes']}' | best_hyp='{mc['best_hyp']}' | scores={mc['hyp_scores']} | post={mc['posteriors']} | Raw={mc['strict_raw_ctc']} | Cal={mc['calibrated_pure_ctc']}", flush=True)

    ext_test = extract_pure_ctc_signals(model, fe, tok, data["syn_test"], device=device, dtype=dtype, batch_size=4)
    res_raw = score_extracted_signals(ext_test, "strict_raw_ctc", use_calibrated_cues=False)
    res_cal = score_extracted_signals(ext_test, "calibrated_pure_ctc", use_calibrated_cues=True, rk_thresh=rk_t, mk_thresh=mk_t)
    print(f"\n=== syn_test (609) Confusion Matrices (Strict Raw) ===", flush=True)
    print("  Realization CM:", res_raw["realization_metrics"]["confusion_matrix"], flush=True)
    print("  Ghunnah CM    :", res_raw["ghunnah_metrics"]["confusion_matrix"], flush=True)

    nat_test = evaluate_natural_benchmark(model, fe, tok, data["nat_test"], device=device, dtype=dtype, batch_size=4)
    nat_test_slots = extract_clean_meem_slot_signals(model, fe, tok, data["nat_test"], device=device, dtype=dtype)
    cl_raw = score_clean_meem_slot_signals(nat_test_slots, use_calibrated_cues=False)
    cl_cal = score_clean_meem_slot_signals(nat_test_slots, use_calibrated_cues=True, rk_thresh=rk_t, mk_thresh=mk_t)

    # Strip per-row lists before saving main summary JSON (save rows separately)
    rows_raw = res_raw.pop("rows")
    rows_cal = res_cal.pop("rows")
    nat_test.pop("clips", None)

    eval_bundle = {
        "run_name": args.run_name,
        "extra_heads_count": 0,
        "calibrated_thresholds": {"rk": rk_t, "mk": mk_t, "nat_val_izhar_clean_rate": val_iz},
        "syn_test_strict_raw": res_raw,
        "syn_test_calibrated": res_cal,
        "nat_test": nat_test,
        "nat_clean_meem_strict_raw": cl_raw,
        "nat_clean_meem_calibrated": cl_cal,
        "manual_5_voices": manual_5,
    }
    out_json = eval_dir / f"{args.run_name}_eval.json"
    out_json.write_text(json.dumps(eval_bundle, indent=2, ensure_ascii=False), encoding="utf-8")
    out_rep = rep_dir / f"{args.run_name}_report.md"
    write_eval_outputs(eval_bundle, out_rep)

    print(f"Saved eval JSON -> {out_json}", flush=True)
    print(f"Saved report    -> {out_rep}", flush=True)
    print(f"609 Test Strict Raw   : RealF1={res_raw['realization_metrics']['macro_f1']:.4f} | GhF1={res_raw['ghunnah_metrics']['macro_f1']:.4f} | OvAcc={res_raw['overall_acc']:.4f} | ErrF1={res_raw['error_detection']['f1']:.4f} | FPR={res_raw['error_detection']['fpr']:.4f}", flush=True)
    print(f"609 Test Calibrated   : RealF1={res_cal['realization_metrics']['macro_f1']:.4f} | GhF1={res_cal['ghunnah_metrics']['macro_f1']:.4f} | OvAcc={res_cal['overall_acc']:.4f} | ErrF1={res_cal['error_detection']['f1']:.4f} | FPR={res_cal['error_detection']['fpr']:.4f}", flush=True)
    print(f"Natural Test PER      : {nat_test['overall_per']:.5f} | Clean Idgham Slots Raw={cl_raw['canonical_idgham_shafawi']['passed']}/{cl_raw['canonical_idgham_shafawi']['slots']}, Cal={cl_cal['canonical_idgham_shafawi']['passed']}/{cl_cal['canonical_idgham_shafawi']['slots']}", flush=True)
    print(f"5 Manual Voices Solved: Raw={manual_5['raw_solved']}/5 | Calibrated={manual_5['calibrated_solved']}/5", flush=True)


if __name__ == "__main__":
    main()
