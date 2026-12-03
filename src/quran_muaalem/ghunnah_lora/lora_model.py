"""24-layer PEFT LoRA wrapper for Wav2Vec2BertForMultilevelCTC (no new head)."""

from __future__ import annotations

import logging
from pathlib import Path
import sys
from typing import Any

sys.modules.setdefault("torchvision", None)  # type: ignore[arg-type]

import torch
from peft import LoraConfig, PeftModel, get_peft_model

from ..modeling.modeling_multi_level_ctc import Wav2Vec2BertForMultilevelCTC

logger = logging.getLogger(__name__)

# Exact linear module suffixes across all 24 Conformer encoder layers
ENCODER_ATTN_MODULES = [
    "self_attn.linear_q",
    "self_attn.linear_k",
    "self_attn.linear_v",
    "self_attn.linear_out",
]
ENCODER_FFN_MODULES = [
    "ffn1.intermediate_dense",
    "ffn1.output_dense",
    "ffn2.intermediate_dense",
    "ffn2.output_dense",
]
ENCODER_LORA_TARGET_MODULES = ENCODER_ATTN_MODULES + ENCODER_FFN_MODULES

# Existing CTC phoneme output projection kept trainable alongside LoRA adapters
CTC_PHONEME_HEAD_MODULE = "level_to_lm_head.phonemes"


def _enable_feature_proj_grad_hook(model: torch.nn.Module) -> None:
    """Ensure gradients flow into checkpointed encoder layers when base weights are frozen."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    feat_proj = base.wav2vec2_bert.feature_projection

    def _make_outputs_require_grad(_module, _inp, out):
        if isinstance(out, tuple):
            for o in out:
                if torch.is_tensor(o) and o.is_floating_point():
                    o.requires_grad_(True)
        elif torch.is_tensor(out) and out.is_floating_point():
            out.requires_grad_(True)

    feat_proj.register_forward_hook(_make_outputs_require_grad)


def build_ghunnah_lora_model(
    base_model_name_or_path: str = "obadx/muaalem-model-v3_2",
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    include_ffn: bool = True,
    gradient_checkpointing: bool = True,
    base_dtype: torch.dtype = torch.bfloat16,
) -> tuple[PeftModel, dict[str, Any]]:
    """Load the existing CTC model and attach PEFT LoRA to all 24 encoder layers.

    Strict architectural constraints enforced:
      - No new classification or duration head is added.
      - All 24 encoder layers receive LoRA adapters.
      - Existing ``level_to_lm_head.phonemes`` stays trainable via ``modules_to_save``.
      - All base encoder weights and unused sifat heads remain frozen.
    """
    base_model = Wav2Vec2BertForMultilevelCTC.from_pretrained(
        base_model_name_or_path,
        dtype=base_dtype,
    )
    num_layers = len(base_model.wav2vec2_bert.encoder.layers)
    if num_layers != 24:
        raise ValueError(f"Expected 24 encoder layers, found {num_layers}")

    # Disable dropout/masking instability on short isolated_ghunnah clips while keeping LoRA dropout
    base_model.config.layerdrop = 0.0
    base_model.config.apply_spec_augment = False
    base_model.config.mask_time_prob = 0.0
    base_model.config.mask_feature_prob = 0.0

    if gradient_checkpointing:
        base_model.wav2vec2_bert.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    target_modules = (
        list(ENCODER_LORA_TARGET_MODULES) if include_ffn else list(ENCODER_ATTN_MODULES)
    )
    lora_cfg = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        target_modules=target_modules,
        modules_to_save=[CTC_PHONEME_HEAD_MODULE],
    )
    peft_model = get_peft_model(base_model, lora_cfg)

    # Keep frozen base weights in bf16/fp16 for 6 GB GPU safety; upcast trainable params to fp32
    lora_layers: set[int] = set()
    trainable_params = 0
    total_params = 0
    trainable_head_params = 0
    for name, param in peft_model.named_parameters():
        total_params += param.numel()
        if param.requires_grad:
            param.data = param.data.float()
            trainable_params += param.numel()
            if "lora_" in name:
                parts = name.split(".")
                if "layers" in parts:
                    lora_layers.add(int(parts[parts.index("layers") + 1]))
            elif "level_to_lm_head.phonemes" in name:
                trainable_head_params += param.numel()
            else:
                raise RuntimeError(f"Unexpected trainable parameter outside LoRA/CTC head: {name}")

    if len(lora_layers) != 24:
        raise RuntimeError(
            f"Expected LoRA on all 24 encoder layers, got {len(lora_layers)}: {sorted(lora_layers)}"
        )
    if trainable_head_params == 0:
        raise RuntimeError("CTC phoneme output head (level_to_lm_head.phonemes) is not trainable!")

    if gradient_checkpointing:
        _enable_feature_proj_grad_hook(peft_model)

    info = {
        "base_model": base_model_name_or_path,
        "num_encoder_layers_with_lora": len(lora_layers),
        "lora_layers": sorted(lora_layers),
        "target_modules": target_modules,
        "modules_to_save": [CTC_PHONEME_HEAD_MODULE],
        "r": r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "trainable_params": trainable_params,
        "trainable_ctc_head_params": trainable_head_params,
        "total_params": total_params,
        "trainable_pct": round(100.0 * trainable_params / max(1, total_params), 4),
    }
    logger.info(
        "Built 24-layer LoRA model: %d/%d trainable params (%.2f%%), CTC head=%d params",
        trainable_params,
        total_params,
        info["trainable_pct"],
        trainable_head_params,
    )
    return peft_model, info


def load_ghunnah_lora_model(
    adapter_dir: str | Path,
    base_model_name_or_path: str = "obadx/muaalem-model-v3_2",
    dtype: torch.dtype = torch.bfloat16,
) -> PeftModel:
    """Reload a saved 24-layer LoRA + CTC phoneme head adapter checkpoint."""
    base_model = Wav2Vec2BertForMultilevelCTC.from_pretrained(
        base_model_name_or_path,
        dtype=dtype,
    )
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    return peft_model
