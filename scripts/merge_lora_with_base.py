"""Merge the Joint Ghunnah + Madd 24-layer LoRA adapter into obadx/muaalem-model-v3_2.

Supports:
  1. Merging this LoRA adapter (from Hugging Face Hub or a local folder) directly
     into ``obadx/muaalem-model-v3_2`` (from Hugging Face Hub or a local folder)
     to produce a standalone drop-in ``Wav2Vec2BertForMultilevelCTC`` directory.
  2. Optionally combining a second PEFT LoRA adapter trained on the same base
     model via weighted adapter merging (``linear``, ``ties``, ``dare_ties``,
     ``dare_linear``, ``magnitude_prune``) while properly preserving or
     weighted-averaging ``modules_to_save`` heads (such as ``level_to_lm_head.phonemes``).

Examples
--------
Merge directly from Hugging Face Hub:

    python scripts/merge_lora_with_base.py \
        --base-model obadx/muaalem-model-v3_2 \
        --adapter abdo666666666/quran-muaalem-joint-ghunnah-madd-lora \
        --output-dir ./merged_joint_ghunnah_madd_model \
        --verify

Merge using a local copy of the base model:

    python scripts/merge_lora_with_base.py \
        --base-model /path/to/local/muaalem-model-v3_2 \
        --adapter abdo666666666/quran-muaalem-joint-ghunnah-madd-lora \
        --output-dir ./merged_joint_ghunnah_madd_model \
        --verify
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys

# Avoid broken torchvision imports on some Windows/PyTorch setups
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
sys.modules.setdefault("torchvision", None)  # type: ignore[arg-type]

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch
from huggingface_hub import hf_hub_download
from peft import PeftModel
from peft.utils.other import ModulesToSaveWrapper

from quran_muaalem.modeling.modeling_multi_level_ctc import Wav2Vec2BertForMultilevelCTC

DEFAULT_BASE_MODEL = "obadx/muaalem-model-v3_2"
DEFAULT_ADAPTER = "abdo666666666/quran-muaalem-joint-ghunnah-madd-lora"

REQUIRED_HF_FILES = [
    "preprocessor_config.json",
    "tokenizer_config.json",
    "vocab.json",
]
OPTIONAL_HF_FILES = [
    "added_tokens.json",
    "special_tokens_map.json",
]

DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def _copy_base_auxiliary_files(base_model: str, out_dir: Path) -> None:
    """Copy tokenizer and feature-extractor config files from local dir or HF Hub."""
    local_base = Path(base_model)
    for fname in REQUIRED_HF_FILES:
        if local_base.is_dir():
            src = local_base / fname
            if not src.exists():
                raise FileNotFoundError(
                    f"Expected auxiliary file '{fname}' inside local base model dir: {local_base}"
                )
            shutil.copy2(src, out_dir / fname)
        else:
            src = hf_hub_download(repo_id=base_model, filename=fname)
            shutil.copy2(src, out_dir / fname)

    for fname in OPTIONAL_HF_FILES:
        if local_base.is_dir():
            src = local_base / fname
            if src.exists():
                shutil.copy2(src, out_dir / fname)
        else:
            try:
                src = hf_hub_download(repo_id=base_model, filename=fname)
                shutil.copy2(src, out_dir / fname)
            except Exception:
                pass


def _snapshot_sifat_heads(model: Wav2Vec2BertForMultilevelCTC) -> dict[str, torch.Tensor]:
    """Snapshot all non-phoneme (Tajweed Sifat) heads in float32 for integrity checking."""
    snap: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if name.startswith("level_to_lm_head.") and not name.startswith("level_to_lm_head.phonemes."):
            snap[name] = param.detach().float().cpu().clone()
    return snap


def _extract_modules_to_save_states(
    peft_model: PeftModel,
    adapter_names: list[str],
) -> dict[str, dict[str, dict[str, torch.Tensor]]]:
    """Capture trained ``modules_to_save`` state dicts before weighted adapter combination.

    Returns a mapping: ``{base_module_path: {adapter_name: state_dict}}``.
    """
    saved: dict[str, dict[str, dict[str, torch.Tensor]]] = {}
    prefix = "base_model.model."
    for mod_name, mod in peft_model.named_modules():
        if not isinstance(mod, ModulesToSaveWrapper):
            continue
        clean_name = mod_name[len(prefix) :] if mod_name.startswith(prefix) else mod_name
        per_adapter: dict[str, dict[str, torch.Tensor]] = {}
        for aname in adapter_names:
            if aname in mod.modules_to_save:
                per_adapter[aname] = {
                    k: v.detach().float().cpu().clone()
                    for k, v in mod.modules_to_save[aname].state_dict().items()
                }
        if per_adapter:
            saved[clean_name] = per_adapter
    return saved


def _restore_modules_to_save_after_merge(
    merged: Wav2Vec2BertForMultilevelCTC,
    saved_heads: dict[str, dict[str, dict[str, torch.Tensor]]],
    adapter_weights: dict[str, float],
) -> None:
    """Restore or weighted-average ``modules_to_save`` modules onto the merged base model."""
    for mod_path, per_adapter in saved_heads.items():
        target_mod = merged.get_submodule(mod_path)
        if len(per_adapter) == 1:
            only_name, sd = next(iter(per_adapter.items()))
            target_mod.load_state_dict(sd)
            print(f"[merge] Preserved modules_to_save '{mod_path}' from adapter '{only_name}'.", flush=True)
        else:
            total_w = sum(adapter_weights[a] for a in per_adapter)
            if total_w == 0:
                raise ValueError(f"Sum of adapter weights for '{mod_path}' cannot be zero.")
            blended: dict[str, torch.Tensor] = {}
            first_sd = next(iter(per_adapter.values()))
            for k in first_sd:
                acc = torch.zeros_like(first_sd[k], dtype=torch.float32)
                for aname, sd in per_adapter.items():
                    acc += (adapter_weights[aname] / total_w) * sd[k].float()
                blended[k] = acc.to(dtype=first_sd[k].dtype)
            target_mod.load_state_dict(blended)
            print(
                f"[merge] Weighted-averaged modules_to_save '{mod_path}' across {list(per_adapter.keys())}.",
                flush=True,
            )


def _verify_merged_model_fp32(
    merged_fp32: Wav2Vec2BertForMultilevelCTC,
    base_sifat_snap: dict[str, torch.Tensor],
    base_phoneme_weight: torch.Tensor,
    base_encoder_sample: torch.Tensor,
    expect_sifat_unchanged: bool = True,
) -> None:
    """Verify LoRA weights are fully folded in float32 before final dtype cast."""
    sd = merged_fp32.state_dict()
    lora_keys = [k for k in sd.keys() if "lora_" in k or "modules_to_save" in k]
    if lora_keys:
        raise RuntimeError(f"Unmerged PEFT keys still present: {lora_keys[:5]}")

    enc_diff = (
        sd["wav2vec2_bert.encoder.layers.0.self_attn.linear_q.weight"].detach().float().cpu()
        - base_encoder_sample
    ).abs().max().item()
    print(f"[verify] encoder.layers.0.self_attn.linear_q max abs delta vs base: {enc_diff:.6f}", flush=True)
    if enc_diff == 0.0:
        raise RuntimeError("Encoder LoRA weights did not change after merging!")

    phoneme_diff = (
        sd["level_to_lm_head.phonemes.weight"].detach().float().cpu() - base_phoneme_weight
    ).abs().max().item()
    print(f"[verify] level_to_lm_head.phonemes max abs delta vs base: {phoneme_diff:.6f}", flush=True)
    if phoneme_diff == 0.0:
        raise RuntimeError("Phoneme CTC head did not change after merging adapter!")

    max_sifat_diff = 0.0
    for name, base_tensor in base_sifat_snap.items():
        merged_tensor = sd[name].detach().float().cpu()
        diff = (merged_tensor - base_tensor).abs().max().item()
        max_sifat_diff = max(max_sifat_diff, diff)
    print(
        f"[verify] Checked {len(base_sifat_snap)} Sifat head tensors (fp32); "
        f"max abs diff vs base: {max_sifat_diff:.6e}",
        flush=True,
    )
    if expect_sifat_unchanged and max_sifat_diff > 1e-6:
        raise RuntimeError(
            f"Unexpected Sifat head drift ({max_sifat_diff:.6e}) after merging!"
        )
    print("[verify] PASSED: Clean standalone Wav2Vec2BertForMultilevelCTC weights.", flush=True)


def merge_lora_with_base(
    base_model_name_or_path: str,
    adapter_name_or_path: str,
    output_dir: Path,
    dtype_name: str = "bfloat16",
    second_adapter: str | None = None,
    weights: tuple[float, float] = (1.0, 1.0),
    combination_type: str = "linear",
    density: float = 0.7,
    verify: bool = False,
) -> Path:
    """Merge PEFT LoRA adapter(s) into base ``Wav2Vec2BertForMultilevelCTC`` and save."""
    if not (0.0 < density <= 1.0):
        raise ValueError(f"--density must be in (0.0, 1.0], got {density}")

    local_base = Path(base_model_name_or_path)
    if local_base.is_dir() and local_base.resolve() == output_dir.resolve():
        raise ValueError("--output-dir must be different from --base-model to avoid overwriting source files.")

    save_dtype = DTYPE_MAP[dtype_name]
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading base model in float32 for accurate merging: {base_model_name_or_path}", flush=True)
    # Use .to(dtype=torch.float32) rather than from_pretrained(..., dtype=...) for transformers 4.55.x compatibility
    base_model = Wav2Vec2BertForMultilevelCTC.from_pretrained(base_model_name_or_path).to(
        dtype=torch.float32
    )

    base_sifat_snap = _snapshot_sifat_heads(base_model) if verify else {}
    base_phoneme_weight = (
        base_model.state_dict()["level_to_lm_head.phonemes.weight"].detach().float().cpu().clone()
        if verify
        else torch.empty(0)
    )
    base_encoder_sample = (
        base_model.state_dict()["wav2vec2_bert.encoder.layers.0.self_attn.linear_q.weight"]
        .detach()
        .float()
        .cpu()
        .clone()
        if verify
        else torch.empty(0)
    )

    print(f"Loading primary LoRA adapter: {adapter_name_or_path}", flush=True)
    peft_model = PeftModel.from_pretrained(
        base_model,
        adapter_name_or_path,
        adapter_name="joint_ghunnah_madd",
    )

    saved_heads: dict[str, dict[str, dict[str, torch.Tensor]]] = {}
    adapter_weights = {"joint_ghunnah_madd": float(weights[0]), "second_adapter": float(weights[1])}
    second_touches_sifat = False

    if second_adapter:
        print(
            f"Loading second LoRA adapter ({second_adapter}) and combining via '{combination_type}' "
            f"(weights={list(weights)}, density={density})...",
            flush=True,
        )
        peft_model.load_adapter(second_adapter, adapter_name="second_adapter")
        # Snapshot modules_to_save before clearing them so PEFT add_weighted_adapter never drops or crashes on them
        saved_heads = _extract_modules_to_save_states(
            peft_model, ["joint_ghunnah_madd", "second_adapter"]
        )
        second_touches_sifat = any(
            k.startswith("level_to_lm_head.")
            and not k.startswith("level_to_lm_head.phonemes")
            and "second_adapter" in v
            for k, v in saved_heads.items()
        )
        for aname in ("joint_ghunnah_madd", "second_adapter"):
            peft_model.peft_config[aname].modules_to_save = None
        for mod_name, mod in list(peft_model.named_modules()):
            if isinstance(mod, ModulesToSaveWrapper):
                parent_path, _, child_name = mod_name.rpartition(".")
                parent = peft_model.get_submodule(parent_path) if parent_path else peft_model
                if isinstance(parent, torch.nn.ModuleDict):
                    parent[child_name] = mod.original_module
                else:
                    setattr(parent, child_name, mod.original_module)

        add_kwargs: dict = {
            "adapters": ["joint_ghunnah_madd", "second_adapter"],
            "weights": list(weights),
            "adapter_name": "combined",
            "combination_type": combination_type,
        }
        if combination_type in ("ties", "dare_ties", "dare_linear", "magnitude_prune"):
            add_kwargs["density"] = density
        peft_model.add_weighted_adapter(**add_kwargs)
        peft_model.set_adapter("combined")

    print("Merging LoRA weights + trained phoneme CTC head into base model...", flush=True)
    merged = peft_model.merge_and_unload()

    if saved_heads:
        _restore_modules_to_save_after_merge(merged, saved_heads, adapter_weights)

    if verify:
        _verify_merged_model_fp32(
            merged,
            base_sifat_snap,
            base_phoneme_weight,
            base_encoder_sample,
            expect_sifat_unchanged=not second_touches_sifat,
        )

    merged = merged.to(dtype=save_dtype)
    print(f"Saving standalone merged model ({dtype_name}) to: {output_dir}", flush=True)
    merged.save_pretrained(str(output_dir))
    _copy_base_auxiliary_files(base_model_name_or_path, output_dir)

    print(f"Done! Load directly with: Muaalem(model_name_or_path=r'{output_dir}')", flush=True)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge Joint Ghunnah + Madd 24-layer LoRA adapter into obadx/muaalem-model-v3_2."
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=DEFAULT_BASE_MODEL,
        help=f"Base model HF repo ID or local path (default: {DEFAULT_BASE_MODEL})",
    )
    parser.add_argument(
        "--adapter",
        type=str,
        default=DEFAULT_ADAPTER,
        help=f"LoRA adapter HF repo ID or local path (default: {DEFAULT_ADAPTER})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("merged_joint_ghunnah_madd_model"),
        help="Destination folder for the standalone merged model",
    )
    parser.add_argument(
        "--dtype",
        choices=list(DTYPE_MAP.keys()),
        default="bfloat16",
        help="Output weight dtype (default: bfloat16, matches obadx/muaalem-model-v3_2)",
    )
    parser.add_argument(
        "--second-adapter",
        type=str,
        default=None,
        help="Optional second PEFT LoRA adapter (HF repo ID or local path) to combine before merging",
    )
    parser.add_argument(
        "--weights",
        type=float,
        nargs=2,
        default=[1.0, 1.0],
        metavar=("W1", "W2"),
        help="Combination weights when --second-adapter is provided (default: 1.0 1.0)",
    )
    parser.add_argument(
        "--combination-type",
        type=str,
        default="linear",
        choices=["linear", "ties", "dare_ties", "dare_linear", "magnitude_prune"],
        help="PEFT weighted adapter combination method when --second-adapter is provided",
    )
    parser.add_argument(
        "--density",
        type=float,
        default=0.7,
        help="Pruning density in (0.0, 1.0] for ties/dare_ties/dare_linear/magnitude_prune (default: 0.7)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify merged weights in fp32 (no leftover LoRA keys, encoder & phoneme head updated, Sifat heads preserved)",
    )
    args = parser.parse_args()
    merge_lora_with_base(
        base_model_name_or_path=args.base_model,
        adapter_name_or_path=args.adapter,
        output_dir=args.output_dir,
        dtype_name=args.dtype,
        second_adapter=args.second_adapter,
        weights=(args.weights[0], args.weights[1]),
        combination_type=args.combination_type,
        density=args.density,
        verify=args.verify,
    )


if __name__ == "__main__":
    main()
