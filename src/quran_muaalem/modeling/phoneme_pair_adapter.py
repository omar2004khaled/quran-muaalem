"""Reversible, two-class logit adapter for ذ and ز."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


def phoneme_rows_fingerprint(head: nn.Linear, phone_ids: list[int]) -> str:
    """Fingerprint the two base rows in a dtype-stable representation."""
    rows = torch.cat(
        [head.weight.detach()[phone_ids], head.bias.detach()[phone_ids, None]], dim=1
    )
    stable = rows.to(device="cpu", dtype=torch.bfloat16).to(torch.float32).contiguous()
    return hashlib.sha256(stable.numpy().tobytes()).hexdigest()


class ZayDhalOutputAdapter:
    """Apply deltas to only the ذ/ز head rows, preserving other-class scores.

    The pair's combined probability mass is held constant. Adaptation is gated
    to frames whose original winner is ذ or ز, and is skipped if the adjusted
    pair would displace a non-pair class. Thus every non-pair frame probability
    and winner stays unchanged.
    """

    def __init__(
        self,
        phone_ids: list[int],
        delta_weight: torch.Tensor,
        delta_bias: torch.Tensor,
    ) -> None:
        if len(phone_ids) != 2 or phone_ids[0] == phone_ids[1]:
            raise ValueError("The adapter must contain exactly two distinct classes")
        if delta_weight.ndim != 2 or delta_weight.shape[0] != 2:
            raise ValueError("delta_weight must have shape (2, hidden_size)")
        if delta_bias.shape != (2,):
            raise ValueError("delta_bias must have shape (2,)")
        self.phone_ids = [int(x) for x in phone_ids]
        self.delta_weight = delta_weight.detach().to(dtype=torch.float32)
        self.delta_bias = delta_bias.detach().to(dtype=torch.float32)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        model_id: str,
        head: nn.Linear,
        phone_ids: list[int],
    ) -> "ZayDhalOutputAdapter":
        payload: dict[str, Any] = torch.load(
            path, map_location="cpu", weights_only=True
        )
        if payload.get("base_model_id") != model_id:
            raise ValueError(
                f"Adapter is for {payload.get('base_model_id')!r}, not {model_id!r}"
            )
        if payload.get("phone_ids") != [int(x) for x in phone_ids]:
            raise ValueError("Adapter phoneme ids do not match the model vocabulary")
        expected = payload.get("base_rows_fingerprint")
        actual = phoneme_rows_fingerprint(head, phone_ids)
        if not expected or expected != actual:
            raise ValueError("Adapter base output rows do not match this checkpoint")
        return cls(phone_ids, payload["delta_weight"], payload["delta_bias"])

    def apply(
        self,
        logits: torch.Tensor,
        hidden: torch.Tensor,
        base_weight: torch.Tensor,
        base_bias: torch.Tensor,
    ) -> torch.Tensor:
        ids = self.phone_ids
        pair = logits.float().index_select(-1, torch.tensor(ids, device=logits.device))
        weight = base_weight.detach().float().index_select(
            0, torch.tensor(ids, device=base_weight.device)
        ).to(device=hidden.device)
        bias = base_bias.detach().float().index_select(
            0, torch.tensor(ids, device=base_bias.device)
        ).to(device=hidden.device)
        delta_w = self.delta_weight.to(device=hidden.device)
        delta_b = self.delta_bias.to(device=hidden.device)
        adapted = F.linear(hidden.float(), weight + delta_w, bias + delta_b)

        # Redistribute probability only within the pair, preserving its total
        # mass relative to every other phoneme class.
        pair_lse = torch.logsumexp(pair.to(device=hidden.device), dim=-1, keepdim=True)
        adapted = adapted - torch.logsumexp(adapted, dim=-1, keepdim=True) + pair_lse

        pair_mask = torch.zeros(logits.shape[-1], dtype=torch.bool, device=logits.device)
        pair_mask[ids] = True
        base_winner = logits.argmax(dim=-1)
        nonpair_max = logits.float().masked_fill(pair_mask, -torch.inf).max(dim=-1).values
        safe = pair_mask[base_winner] & (adapted.max(dim=-1).values >= nonpair_max)

        out = logits.clone()
        pair_index = torch.tensor(ids, device=logits.device)
        out_pair = torch.where(safe.unsqueeze(-1), adapted, pair)
        out.index_copy_(-1, pair_index, out_pair.to(dtype=logits.dtype))
        return out

    def attach(self, model: nn.Module) -> Any:
        """Install a forward hook on the phoneme linear head and return its handle."""
        head = model.level_to_lm_head["phonemes"]

        def apply_pair(_module: nn.Module, inputs: tuple, output: torch.Tensor):
            return self.apply(output, inputs[0], head.weight, head.bias)

        return head.register_forward_hook(apply_pair)
