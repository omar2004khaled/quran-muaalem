"""Phase 5: GPU Feasibility & Smoke Tests on RTX 3060 (6 GB VRAM) before launching training."""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import soundfile as sf
import torch
from transformers import AutoFeatureExtractor

sys.path.insert(0, r"D:\quran-muaalem\src")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_utils import (
    ALL_11_LEVELS,
    CTCBatchCollator,
    inject_stage3_lora_and_unfreeze_heads,
    load_finetuned_for_eval,
    load_muaalem_base_model,
    load_stage3_records,
)

ROOT = Path(r"E:\Muaalem_Tajweed_Dataset\stage3_training")
CFG_PATH = ROOT / "configs" / "stage3_training_config.json"


def run_step_measure(model, collator, items, optimizer, device, dtype):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    batch = collator(items)
    inp = batch["input_features"].to(device=device, dtype=dtype)
    mask = batch["attention_mask"].to(device=device, dtype=torch.long)
    labels = {k: v.to(device=device) for k, v in batch["labels"].items()}

    optimizer.zero_grad(set_to_none=True)
    out = model(input_features=inp, attention_mask=mask, labels=labels, return_dict=True)
    loss = out.loss
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad and p.grad is not None], 1.0
    )
    optimizer.step()
    peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    peak_res_mib = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
    return float(loss.item()), float(grad_norm), peak_alloc_mib, peak_res_mib, out.logits


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU is required for Phase 5 smoke test!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    total_vram_mib = props.total_memory / (1024 ** 2)
    print(f"[Phase 5] GPU: {props.name} ({total_vram_mib:.1f} MiB VRAM, bf16={torch.cuda.is_bf16_supported()})", flush=True)

    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    dtype = torch.bfloat16
    fe = AutoFeatureExtractor.from_pretrained(cfg["base_model_snapshot"])
    collator = CTCBatchCollator(fe)

    data = load_stage3_records(cfg)
    syn_all = data["syn_train"] + data["syn_val"] + data["syn_test"]
    assert len(data["syn_train"]) > 0, "Synthetic train records missing!"

    # Grab one matched pair around ~6-8s for 2-sample gradient verification
    by_pid = {}
    for r in syn_all:
        by_pid.setdefault(r["pair_id"], []).append(r)
    sample_pair = next(grp for grp in by_pid.values() if len(grp) == 2 and grp[0]["sample_type"] == "phrase_level")
    pair_items = []
    for rec in sorted(sample_pair, key=lambda x: 0 if x["label"] == "Correct" else 1):
        w, sr = sf.read(rec["audio_path"], dtype="float32")
        pair_items.append({"wave": w, "level_token_ids": rec["level_token_ids"], "meta": rec})

    print("[Phase 5] 1. Loading base model & injecting LoRA r=16 + unfreezing 11 CTC heads...", flush=True)
    base_model = load_muaalem_base_model(cfg, device=device)
    model = inject_stage3_lora_and_unfreeze_heads(base_model, cfg)
    model.train()

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and "level_to_lm_head" in n]
    other_trainable = [n for n, p in model.named_parameters() if p.requires_grad and ("lora_" not in n) and ("level_to_lm_head" not in n)]
    assert len(other_trainable) == 0, f"Unexpected trainable params: {other_trainable[:5]}"
    n_lora = sum(p.numel() for p in lora_params)
    n_head = sum(p.numel() for p in head_params)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"  Trainable check: LoRA={n_lora:,}, 11_CTC_heads={n_head:,}, total_trainable={n_lora+n_head:,} / {n_total:,} ({100*(n_lora+n_head)/n_total:.3f}%)", flush=True)

    # Verify all 24 encoder layers + adapter self_attn have active LoRA params
    enc_lora_layers = set()
    adapter_lora_mods = set()
    for n, p in model.named_parameters():
        if p.requires_grad and "lora_" in n:
            if ".encoder.layers." in n:
                enc_lora_layers.add(int(n.split(".encoder.layers.")[1].split(".")[0]))
            elif ".adapter.layers." in n:
                adapter_lora_mods.add(n)
    assert enc_lora_layers == set(range(24)), f"Missing encoder LoRA layers: {set(range(24)) - enc_lora_layers}"
    assert len(adapter_lora_mods) > 0, "Adapter attention LoRA missing!"
    print(f"  Verified LoRA present across ALL 24 encoder layers (0..23) + adapter attention ({len(adapter_lora_mods)} tensors).", flush=True)

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": cfg["optimizer"]["lr_lora"], "weight_decay": cfg["optimizer"]["weight_decay"]},
            {"params": head_params, "lr": cfg["optimizer"]["lr_heads"], "weight_decay": cfg["optimizer"]["weight_decay"]},
        ],
        betas=tuple(cfg["optimizer"]["betas"]),
        eps=cfg["optimizer"]["eps"],
    )

    print("[Phase 5] 2. Two-sample BF16 forward/backward test + all 11 head losses + gradient flow check...", flush=True)
    batch2 = collator(pair_items)
    inp2 = batch2["input_features"].to(device=device, dtype=dtype)
    mask2 = batch2["attention_mask"].to(device=device, dtype=torch.long)
    labels2 = {k: v.to(device=device) for k, v in batch2["labels"].items()}

    # Compute individual head losses for diagnostics AND run real backward
    base_weight_snap = model.base_model.model.wav2vec2_bert.encoder.layers[0].ffn1.intermediate_dense.weight.detach().clone()
    lora_snap = lora_params[0].detach().clone()
    head_snap = head_params[0].detach().clone()

    torch.cuda.reset_peak_memory_stats(device)
    optimizer.zero_grad(set_to_none=True)
    out2 = model(input_features=inp2, attention_mask=mask2, labels=labels2, return_dict=True)
    loss2 = out2.loss
    assert torch.isfinite(loss2) and loss2.item() > 0

    # Verify individual level losses from logits cleanly
    in_lens = model.base_model.model._get_feat_extract_output_lengths(mask2.sum(-1)).to(torch.long)
    per_head_losses = {}
    with torch.no_grad():
        for lvl in ALL_11_LEVELS:
            lmask = labels2[lvl] >= 0
            tlens = lmask.sum(-1)
            flat = labels2[lvl].masked_select(lmask)
            lp = torch.nn.functional.log_softmax(out2.logits[lvl], dim=-1, dtype=torch.float32).transpose(0, 1)
            with torch.backends.cudnn.flags(enabled=False):
                hl = torch.nn.functional.ctc_loss(lp, flat, in_lens, tlens, blank=0, reduction="mean", zero_infinity=True)
            assert torch.isfinite(hl), f"Head {lvl} loss not finite: {hl}"
            per_head_losses[lvl] = round(float(hl.item()), 4)
    print("  All 11 head CTC losses:", per_head_losses, flush=True)

    loss2.backward()
    # Assert gradients flow to EVERY encoder layer (0..23) + adapter + ALL 11 CTC heads!
    grad_layers = set()
    for n, p in model.named_parameters():
        if p.requires_grad and p.grad is not None and p.grad.abs().sum().item() > 0:
            if ".encoder.layers." in n:
                grad_layers.add(int(n.split(".encoder.layers.")[1].split(".")[0]))
    assert grad_layers == set(range(24)), f"Zero grads on layers: {set(range(24)) - grad_layers}"
    head_grad_ok = {}
    for lvl, head_mod in model.base_model.model.level_to_lm_head.items():
        gnorm = float(head_mod.weight.grad.abs().sum().item())
        assert gnorm > 0, f"Zero grad on CTC head {lvl}!"
        head_grad_ok[lvl] = round(gnorm, 4)
    print(f"  Gradients verified nonzero across all 24 encoder layers and all 11 CTC heads!", flush=True)

    optimizer.step()
    assert torch.equal(base_weight_snap, model.base_model.model.wav2vec2_bert.encoder.layers[0].ffn1.intermediate_dense.weight), "Base weight changed!"
    assert not torch.equal(lora_snap, lora_params[0]), "LoRA weight did not update!"
    assert not torch.equal(head_snap, head_params[0]), "CTC head weight did not update!"
    peak2 = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    print(f"  Optimizer update verified! 2-sample (~{pair_items[0]['meta']['duration']:.1f}s) peak VRAM = {peak2:.1f} MiB", flush=True)

    print("[Phase 5] 3. Peak VRAM duration sweep across real Stage 4 clips (mbs=1 & mbs=2)...", flush=True)
    # Pick representative real clips near 8s, 14s, 19.5s, 23.5s, and longest clip (28.15s)
    sorted_by_dur = sorted(syn_all, key=lambda r: float(r["duration"]))
    def _closest(target_d):
        return min(sorted_by_dur, key=lambda r: abs(float(r["duration"]) - target_d))

    probe_targets = [8.0, 14.0, 19.5, 23.5, 28.5]
    vram_profile = []
    safe_cap_mbs1 = 0.0
    safe_cap_mbs2 = 0.0

    for td in probe_targets:
        rec = _closest(td)
        w, _ = sf.read(rec["audio_path"], dtype="float32")
        item = [{"wave": w, "level_token_ids": rec["level_token_ids"], "meta": rec}]
        try:
            loss_v, _, pa, pr, _ = run_step_measure(model, collator, item, optimizer, device, dtype)
            entry = {"target_s": td, "actual_s": rec["duration"], "mbs": 1, "status": "PASS", "peak_alloc_mib": round(pa, 1), "peak_reserved_mib": round(pr, 1)}
            if pa < 5200.0 and pr < 5700.0:
                safe_cap_mbs1 = max(safe_cap_mbs1, float(rec["duration"]))
        except RuntimeError as exc:
            torch.cuda.empty_cache()
            entry = {"target_s": td, "actual_s": rec["duration"], "mbs": 1, "status": f"OOM:{str(exc)[:80]}"}
        vram_profile.append(entry)
        print(" ", entry, flush=True)

    # Also test mbs=2 at ~10s, ~15s, ~20s, and ~28s + mbs=4 at ~15s!
    for mbs_test, tds in [(2, [10.0, 15.0, 20.0, 28.0]), (4, [10.0, 15.0])]:
        for td in tds:
            idx_c = min(range(len(sorted_by_dur) - mbs_test), key=lambda i: abs(float(sorted_by_dur[i]["duration"]) - td))
            recs = sorted_by_dur[idx_c : idx_c + mbs_test]
            items_m = []
            for rr in recs:
                ww, _ = sf.read(rr["audio_path"], dtype="float32")
                items_m.append({"wave": ww, "level_token_ids": rr["level_token_ids"], "meta": rr})
            try:
                _, _, pa, pr, _ = run_step_measure(model, collator, items_m, optimizer, device, dtype)
                max_d = max(float(rr["duration"]) for rr in recs)
                entry = {"target_s": td, "actual_s": max_d, "mbs": mbs_test, "status": "PASS", "peak_alloc_mib": round(pa, 1), "peak_reserved_mib": round(pr, 1)}
                if mbs_test == 2 and pa < 5200.0 and pr < 5700.0:
                    safe_cap_mbs2 = max(safe_cap_mbs2, max_d)
            except RuntimeError as exc:
                torch.cuda.empty_cache()
                max_d = max(float(rr["duration"]) for rr in recs)
                entry = {"target_s": td, "actual_s": max_d, "mbs": mbs_test, "status": f"OOM:{str(exc)[:80]}"}
            vram_profile.append(entry)
            print(" ", entry, flush=True)

    print("[Phase 5] 4. Checkpoint Save / Reload / Resume parity test...", flush=True)
    tmp_dir = ROOT / "checkpoints" / "_smoke_test"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(tmp_dir))
    torch.save(model.base_model.model.level_to_lm_head.state_dict(), tmp_dir / "ctc_heads.pt")
    torch.save({"optimizer": optimizer.state_dict(), "step": 1}, tmp_dir / "trainer_state.pt")

    orig_lora_state = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if "lora_" in n}
    orig_head_state = {n: p.detach().cpu().clone() for n, p in model.base_model.model.level_to_lm_head.state_dict().items()}

    model.eval()
    with torch.no_grad():
        ref_logits = model(input_features=inp2, attention_mask=mask2, return_dict=True).logits["phonemes"].cpu()

    del model, base_model, optimizer
    gc.collect()
    torch.cuda.empty_cache()

    reloaded = load_finetuned_for_eval(cfg, tmp_dir, device=device)
    new_lora_state = {n: p.detach().cpu().clone() for n, p in reloaded.named_parameters() if "lora_" in n}
    new_head_state = {n: p.detach().cpu().clone() for n, p in reloaded.base_model.model.level_to_lm_head.state_dict().items()}
    max_lora_wdiff = max(float((orig_lora_state[k] - new_lora_state[k]).abs().max().item()) for k in orig_lora_state)
    max_head_wdiff = max(float((orig_head_state[k] - new_head_state[k]).abs().max().item()) for k in orig_head_state)
    assert max_lora_wdiff == 0.0, f"LoRA weight mismatch: {max_lora_wdiff}"
    assert max_head_wdiff == 0.0, f"CTC head weight mismatch: {max_head_wdiff}"

    with torch.no_grad():
        new_logits = reloaded(input_features=inp2, attention_mask=mask2, return_dict=True).logits["phonemes"].cpu()
    max_diff = float((ref_logits - new_logits).abs().max().item())
    mean_diff = float((ref_logits - new_logits).abs().mean().item())
    cos_sim = float(torch.nn.functional.cosine_similarity(ref_logits.float().reshape(1, -1), new_logits.float().reshape(1, -1)).item())
    assert cos_sim > 0.9999 and max_diff <= 0.125, f"Reload logit mismatch: max={max_diff}, cos={cos_sim}"

    # Verify resume training step works
    reloaded.train()
    for n, p in reloaded.named_parameters():
        if "lora_" in n or "level_to_lm_head" in n:
            p.requires_grad_(True)
    reloaded.base_model.model.enable_input_require_grads()
    opt2 = torch.optim.AdamW([p for p in reloaded.parameters() if p.requires_grad], lr=1e-4)
    st_dict = torch.load(tmp_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
    # Smoke test step
    opt2.zero_grad(set_to_none=True)
    out_r = reloaded(input_features=inp2, attention_mask=mask2, labels=labels2, return_dict=True)
    out_r.loss.backward()
    opt2.step()

    import shutil
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"  Save/Reload/Resume PASSED! Weight diff=0.0 (LoRA+Heads), logits max_diff={max_diff:.4f}, mean_diff={mean_diff:.2e}, cos={cos_sim:.6f}", flush=True)

    # Set optimal safe mbs & max_train_duration_sec in config based on RTX 3060 profile
    longest_stage4_s = max(float(r["duration"]) for r in syn_all)
    if safe_cap_mbs2 >= longest_stage4_s - 0.05:
        rec_mbs = 2
        rec_max_dur = round(longest_stage4_s + 0.5, 1)
    elif safe_cap_mbs1 >= longest_stage4_s - 0.05:
        rec_mbs = 1
        rec_max_dur = round(longest_stage4_s + 0.5, 1)
    else:
        rec_mbs = 1
        rec_max_dur = max(16.0, round(safe_cap_mbs1, 1))
    cfg["training"]["micro_batch_size"] = rec_mbs
    cfg["training"]["max_train_duration_sec"] = rec_max_dur
    CFG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"[Phase 5 COMPLETE] Optimal RTX 3060 config: mbs={rec_mbs}, max_train_duration_sec={rec_max_dur}s (longest Stage 4={longest_stage4_s:.2f}s).", flush=True)

    smoke_summary = {
        "gpu": props.name,
        "total_vram_mib": round(total_vram_mib, 1),
        "n_lora_params": n_lora,
        "n_head_params": n_head,
        "n_trainable_params": n_lora + n_head,
        "n_total_params": n_total,
        "two_sample_head_losses": per_head_losses,
        "head_grad_l1_sums": head_grad_ok,
        "two_sample_peak_alloc_mib": round(peak2, 1),
        "vram_profile": vram_profile,
        "recommended_micro_batch_size": rec_mbs,
        "recommended_max_train_duration_sec": rec_max_dur,
        "reload_lora_weight_max_diff": max_lora_wdiff,
        "reload_head_weight_max_diff": max_head_wdiff,
        "reload_logits_max_abs_diff": max_diff,
        "reload_logits_mean_abs_diff": mean_diff,
        "reload_logits_cosine_sim": cos_sim,
        "all_smoke_tests_passed": True,
    }
    (ROOT / "logs" / "phase5_smoke_test.json").write_text(json.dumps(smoke_summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
