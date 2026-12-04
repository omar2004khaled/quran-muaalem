"""Shared dataset loader, collator, matched-pair + golden-replay batch planner, and model helpers."""

from __future__ import annotations

import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoFeatureExtractor

sys.path.insert(0, r"D:\quran-muaalem\src")

from quran_muaalem.modeling.configuration_multi_level_ctc import Wav2Vec2BertForMultilevelCTCConfig
from quran_muaalem.modeling.modeling_multi_level_ctc import Wav2Vec2BertForMultilevelCTC
from quran_muaalem.modeling.multi_level_tokenizer import MultiLevelTokenizer


ALL_11_LEVELS = [
    "phonemes",
    "hams_or_jahr",
    "shidda_or_rakhawa",
    "tafkheem_or_taqeeq",
    "itbaq",
    "safeer",
    "qalqla",
    "tikraar",
    "tafashie",
    "istitala",
    "ghonna",
]


def load_stage3_records(cfg: dict) -> dict:
    """Load finalized synthetic splits + golden replay + natural val/eval records with 11-level token IDs."""
    paths = cfg["paths"]
    resolved_syn = {}
    with open(paths["resolved_targets_jsonl"], encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            resolved_syn[obj["sample_id"]] = obj

    syn_by_split: dict[str, list[dict]] = defaultdict(list)
    with open(paths["train_val_test_manifest"], encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            sid = row["sample_id"]
            tgt = resolved_syn[sid]
            rec = dict(row)
            rec["duration"] = float(row["duration"])
            rec["is_synthetic"] = True
            rec["level_token_ids"] = tgt["level_token_ids"]
            rec["target_sifat"] = tgt["target_sifat"]
            rec["target_chunk_idx"] = int(row["target_chunk_idx"])
            syn_by_split[row["stage3_split"]].append(rec)

    ext_test_rows = []
    if Path(paths["extended_test_manifest"]).exists():
        with open(paths["extended_test_manifest"], encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                tgt = resolved_syn[row["sample_id"]]
                rec = dict(row)
                rec["duration"] = float(row["duration"])
                rec["is_synthetic"] = True
                rec["level_token_ids"] = tgt["level_token_ids"]
                rec["target_sifat"] = tgt["target_sifat"]
                rec["target_chunk_idx"] = int(row["target_chunk_idx"])
                ext_test_rows.append(rec)

    resolved_rep = {}
    if Path(paths["replay_targets_jsonl"]).exists():
        with open(paths["replay_targets_jsonl"], encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                resolved_rep[obj["replay_id"]] = obj

    def _load_rep_csv(path_str: str) -> list[dict]:
        p = Path(path_str)
        if not p.exists():
            return []
        rows = []
        with open(p, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                tgt = resolved_rep[row["replay_id"]]
                rec = dict(row)
                rec["sample_id"] = row["replay_id"]
                rec["pair_id"] = row["replay_id"]
                rec["duration"] = float(row["duration"])
                rec["is_synthetic"] = False
                rec["level_token_ids"] = tgt["level_token_ids"]
                rec["target_sifat"] = tgt["target_sifat"]
                rec["uthmani_text"] = tgt["uthmani_text"]
                rows.append(rec)
        return rows

    return {
        "syn_train": syn_by_split["train"],
        "syn_val": syn_by_split["val"],
        "syn_test": syn_by_split["test"],
        "syn_ext_test": ext_test_rows,
        "rep_train": _load_rep_csv(paths["golden_replay_manifest"]),
        "nat_val": _load_rep_csv(paths["natural_val_manifest"]),
        "nat_eval": _load_rep_csv(paths["natural_eval_manifest"]),
    }


class MuaalemCTCItemDataset(Dataset):
    """Map index -> loaded waveform + 11-level targets."""

    def __init__(self, records: list[dict], max_duration_sec: float | None = None) -> None:
        if max_duration_sec is not None:
            self.records = [r for r in records if float(r["duration"]) <= max_duration_sec]
        else:
            self.records = list(records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        wave, sr = sf.read(rec["audio_path"], dtype="float32")
        if wave.ndim == 2:
            wave = wave.mean(axis=1)
        if sr != 16000:
            raise ValueError(f"Expected 16kHz audio, got {sr} for {rec['audio_path']}")
        return {
            "wave": wave,
            "level_token_ids": rec["level_token_ids"],
            "meta": rec,
        }


def build_epoch_step_plan(
    syn_train: list[dict],
    rep_train: list[dict],
    syn_pairs_per_step: int,
    rep_clips_per_step: int,
    max_duration_sec: float | None,
    epoch_idx: int,
    seed: int,
) -> list[list[dict]]:
    """Build exact optimizer-step blocks mixing complete matched pairs (50%) + Golden Replay (50%)."""
    rng = random.Random(seed + 1009 * epoch_idx)
    by_pair: dict[str, list[dict]] = defaultdict(list)
    for r in syn_train:
        by_pair[r["pair_id"]].append(r)

    complete_pairs = []
    dropped_long_pairs = 0
    for pid, grp in sorted(by_pair.items()):
        if len(grp) != 2:
            continue
        if max_duration_sec is not None and any(float(x["duration"]) > max_duration_sec for x in grp):
            dropped_long_pairs += 1
            continue
        # Order [Correct, Incorrect]
        grp_sorted = sorted(grp, key=lambda x: 0 if x["label"] == "Correct" else 1)
        complete_pairs.append(grp_sorted)

    rep_pool = [
        r for r in rep_train
        if max_duration_sec is None or float(r["duration"]) <= max_duration_sec
    ]
    rng.shuffle(complete_pairs)
    rng.shuffle(rep_pool)

    # Number of optimizer steps per epoch covers all synthetic pairs cleanly (last step wraps if needed)
    n_steps = max(1, (len(complete_pairs) + syn_pairs_per_step - 1) // syn_pairs_per_step)
    pair_stream = list(complete_pairs)
    while len(pair_stream) < n_steps * syn_pairs_per_step:
        extra = list(complete_pairs)
        rng.shuffle(extra)
        pair_stream.extend(extra)

    # Cycle replay deterministically starting at epoch offset so every single replay clip gets visited evenly
    rep_need = n_steps * rep_clips_per_step
    start_off = (epoch_idx * rep_need) % max(1, len(rep_pool))
    rep_rotated = rep_pool[start_off:] + rep_pool[:start_off]
    while len(rep_rotated) < rep_need:
        extra_r = list(rep_pool)
        rng.shuffle(extra_r)
        rep_rotated.extend(extra_r)

    steps: list[list[dict]] = []
    for st in range(n_steps):
        p_slice = pair_stream[st * syn_pairs_per_step : (st + 1) * syn_pairs_per_step]
        r_slice = rep_rotated[st * rep_clips_per_step : (st + 1) * rep_clips_per_step]
        block = [sample for pair in p_slice for sample in pair] + r_slice
        steps.append(block)
    return steps


class CTCBatchCollator:
    """Extract SeamlessM4T features and build -100-padded 11-level CTC label tensors."""

    def __init__(self, feature_extractor: AutoFeatureExtractor, levels: list[str] | None = None) -> None:
        self.fe = feature_extractor
        self.levels = levels or ALL_11_LEVELS

    def __call__(self, items: list[dict]) -> dict:
        waves = [it["wave"] for it in items]
        feats = self.fe(waves, sampling_rate=16000, return_tensors="pt", padding=True)
        labels: dict[str, torch.Tensor] = {}
        bsz = len(items)
        for lvl in self.levels:
            seqs = [it["level_token_ids"][lvl] for it in items]
            max_len = max(len(s) for s in seqs)
            pad_tensor = torch.full((bsz, max_len), -100, dtype=torch.long)
            for bi, s in enumerate(seqs):
                pad_tensor[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
            labels[lvl] = pad_tensor
        return {
            "input_features": feats["input_features"],
            "attention_mask": feats["attention_mask"].to(dtype=torch.long),
            "labels": labels,
            "meta": [it["meta"] for it in items],
        }


def load_muaalem_base_model(cfg: dict, device: torch.device | str = "cuda") -> Wav2Vec2BertForMultilevelCTC:
    """Load unmodified cached base checkpoint with training config overrides in bf16."""
    snap = cfg["base_model_snapshot"]
    ov = cfg["model_overrides"]
    config = Wav2Vec2BertForMultilevelCTCConfig.from_pretrained(snap)
    config.ctc_zero_infinity = bool(ov["ctc_zero_infinity"])
    config.ctc_loss_reduction = str(ov["ctc_loss_reduction"])
    config.layerdrop = float(ov["layerdrop"])
    config.apply_spec_augment = bool(ov["apply_spec_augment"])
    config.mask_time_prob = float(ov["mask_time_prob"])
    config.mask_feature_prob = float(ov["mask_feature_prob"])

    dtype = torch.bfloat16 if ov.get("dtype", "bfloat16") == "bfloat16" else torch.float32
    model = Wav2Vec2BertForMultilevelCTC.from_pretrained(snap, config=config, torch_dtype=dtype)
    model.to(device)
    return model


def inject_stage3_lora_and_unfreeze_heads(model: Wav2Vec2BertForMultilevelCTC, cfg: dict) -> PeftModel:
    """Inject r=16 LoRA on attention projections across all 24 encoder + adapter layers and unfreeze all 11 CTC heads."""
    lcfg = cfg["lora"]
    ov = cfg["model_overrides"]
    lora_config = LoraConfig(
        r=int(lcfg["r"]),
        lora_alpha=int(lcfg["lora_alpha"]),
        lora_dropout=float(lcfg["lora_dropout"]),
        bias=str(lcfg["bias"]),
        target_modules=list(lcfg["target_modules"]),
    )
    peft_model = get_peft_model(model, lora_config)

    # Explicitly unfreeze all 11 CTC linear heads directly (clean ModuleDict compatibility!)
    if lcfg.get("unfreeze_all_11_ctc_heads", True):
        lm_head = peft_model.base_model.model.level_to_lm_head
        for p in lm_head.parameters():
            p.requires_grad_(True)

    if ov.get("gradient_checkpointing", True):
        # Required when base embeddings/projections are frozen so checkpointed blocks retain grad graph!
        peft_model.base_model.model.enable_input_require_grads()
        peft_model.base_model.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": bool(ov.get("gradient_checkpointing_use_reentrant", False))}
        )
    return peft_model


def load_finetuned_for_eval(cfg: dict, adapter_dir: str | Path, device: torch.device | str = "cuda") -> PeftModel:
    """Load base checkpoint + saved LoRA adapter + saved 11 CTC heads cleanly for evaluation."""
    adapter_dir = Path(adapter_dir)
    base = load_muaalem_base_model(cfg, device=device)
    model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
    ctc_state = torch.load(adapter_dir / "ctc_heads.pt", map_location=device, weights_only=True)
    model.base_model.model.level_to_lm_head.load_state_dict(ctc_state, strict=True)
    model.eval()
    return model


def enable_input_require_grads_check(model: Wav2Vec2BertForMultilevelCTC) -> None:
    """Helper exposed for clarity; transformers PreTrainedModel provides enable_input_require_grads."""
    model.enable_input_require_grads()
