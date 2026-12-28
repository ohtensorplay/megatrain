# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""LoRA optimizer variants: rsLoRA scaling helpers and LoRA+ dual learning rates."""

from __future__ import annotations

import math
from typing import Any

import tensorplay as tp

from .base import LoraConfig, LoRAError, LoRAState


def rslora_scaling(config: LoraConfig) -> float:
    """``alpha / sqrt(r)`` scaling used by rsLoRA (PEFT / ROLL ``use_rslora``)."""
    return config.lora_alpha / math.sqrt(config.r)


def lora_plus_optimizer(
    state: LoRAState,
    *,
    lr: float,
    ratio: float,
    weight_decay: float = 0.0,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    fused: bool = False,
) -> Any:
    """AdamW with LoRA+'s two rates: A at ``lr``, B at ``ratio * lr``.

    Mirrors Megatron-Bridge's ``get_lora_plus_config_overrides``: only the
    ``linear_out`` (B) factors get the multiplier; the base stays frozen.
    """
    if ratio <= 0:
        raise LoRAError("lora_plus_ratio must be positive")
    a_params = [layer.lora_A for layer in state.layers.values()]
    for layer in state.layers.values():
        if hasattr(layer, "magnitude"):
            a_params.append(layer.magnitude)
    b_params = [layer.lora_B for layer in state.layers.values()]
    for moe in getattr(state, "packed_moes", {}).values():
        moe_a, moe_b = moe.packed_adapter_param_groups()
        a_params.extend(moe_a)
        b_params.extend(moe_b)

    # Partition parameter groups by device when spanning multiple GPUs (e.g. 2-GPU
    # layer-split) so fused multi-tensor AdamW stays strictly single-device per group.
    all_devs = {str(p.device) for p in (*a_params, *b_params)}
    if len(all_devs) > 1:
        by_dev_a: dict[str, list[Any]] = {}
        by_dev_b: dict[str, list[Any]] = {}
        for p in a_params:
            by_dev_a.setdefault(str(p.device), []).append(p)
        for p in b_params:
            by_dev_b.setdefault(str(p.device), []).append(p)
        param_groups: list[dict[str, Any]] = []
        for dev_key in sorted(by_dev_a):
            param_groups.append({"params": by_dev_a[dev_key], "lr": lr})
        for dev_key in sorted(by_dev_b):
            param_groups.append({"params": by_dev_b[dev_key], "lr": lr * ratio})
        all_cuda = all(p.device.type == "cuda" for p in (*a_params, *b_params))
        eff_fused = bool(fused and all_cuda)
    else:
        param_groups = [
            {"params": a_params, "lr": lr},
            {"params": b_params, "lr": lr * ratio},
        ]
        eff_fused = fused

    return tp.optim.AdamW(
        param_groups,
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
        fused=eff_fused,
    )


__all__ = ["lora_plus_optimizer", "rslora_scaling"]
