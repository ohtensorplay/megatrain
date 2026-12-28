# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Frozen pre-quantized linear bases (FP8 block-wise & packed W4A16 Int4) for LoRA.

Lets ``megaTrain`` attach trainable LoRA/DoRA adapters directly on top of
pre-quantized checkpoints (FP8 ``weight_scale_inv`` or AWQ/compressed-tensors
packed int4 ``qweight``/``scales``/``qzeros``) without expanding the full base
model into bf16/fp32 first. Pure TensorPlay with optional CUDA fused kernel
dispatch when ``megainfer.kernels`` is present.
"""

from __future__ import annotations

from typing import Any

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from megainfer.contracts.quant import dequantize_fp8_blockwise

from .base import LoraConfig, LoRAError, LoRAState, inject_lora


class FrozenFP8Linear(nn.Module):
    """Frozen block-wise FP8 linear layer compatible with ``LoRALinear`` / ``DoRALinear``."""

    def __init__(
        self,
        fp8_weight: tp.Tensor,
        weight_scale_inv: tp.Tensor,
        *,
        block_size: tuple[int, int] = (128, 128),
        compute_dtype: Any = tp.bfloat16,
        bias: tp.Tensor | None = None,
    ) -> None:
        super().__init__()
        if fp8_weight.ndim != 2:
            raise LoRAError("FrozenFP8Linear expects a 2-D weight")
        self.out_features = int(fp8_weight.shape[0])
        self.in_features = int(fp8_weight.shape[1])
        self.block_size = block_size
        self.compute_dtype = compute_dtype
        self.register_buffer("fp8_weight", fp8_weight.detach().contiguous())
        self.register_buffer("weight_scale_inv", weight_scale_inv.detach().contiguous())
        if bias is not None:
            self.register_buffer("fp8_bias", bias.detach().to(compute_dtype).contiguous())

    @property
    def weight(self) -> tp.Tensor:
        return dequantize_fp8_blockwise(
            self.fp8_weight,
            self.weight_scale_inv,
            block_size=self.block_size,
            dtype=self.compute_dtype,
        )

    @property
    def bias(self) -> tp.Tensor | None:
        return getattr(self, "fp8_bias", None)

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        w = dequantize_fp8_blockwise(
            self.fp8_weight,
            self.weight_scale_inv,
            block_size=self.block_size,
            dtype=x.dtype,
        ).to(x.device)
        b = getattr(self, "fp8_bias", None)
        return F.linear(x, w, b)


class FrozenInt4Linear(nn.Module):
    """Frozen packed W4A16 (AWQ / compressed-tensors / GPTQ) linear base for LoRA.

    Stores ``qweight`` as int32 with 8 nibbles packed per int32 along
    ``in_features`` (``[out_features, in_features // 8]``), plus per-group
    ``scales`` (``[out_features, num_groups]``) and optional integer ``zeros``
    (default symmetric zero-point ``8``).
    """

    def __init__(
        self,
        qweight: tp.Tensor,
        scales: tp.Tensor,
        *,
        zeros: tp.Tensor | None = None,
        group_size: int = 128,
        compute_dtype: Any = tp.bfloat16,
        bias: tp.Tensor | None = None,
    ) -> None:
        super().__init__()
        if qweight.ndim != 2:
            raise LoRAError("FrozenInt4Linear expects 2-D packed qweight")
        self.out_features = int(qweight.shape[0])
        self.in_features = int(qweight.shape[1]) * 8
        if self.in_features % group_size != 0:
            raise LoRAError(
                f"in_features {self.in_features} not divisible by group_size {group_size}"
            )
        self.group_size = int(group_size)
        self.compute_dtype = compute_dtype
        self.register_buffer("qweight", qweight.detach().to(tp.int32).contiguous())
        self.register_buffer("scales", scales.detach().to(tp.float32).contiguous())
        if zeros is not None:
            self.register_buffer("zeros", zeros.detach().to(tp.float32).contiguous())
        if bias is not None:
            self.register_buffer("int4_bias", bias.detach().to(compute_dtype).contiguous())

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        group_size: int = 128,
        compute_dtype: Any = tp.bfloat16,
    ) -> FrozenInt4Linear:
        """Symmetric per-group W4A16 quantization of an existing ``nn.Linear``."""

        w = linear.weight.detach().to(tp.float32)
        out_f, in_f = int(w.shape[0]), int(w.shape[1])
        if in_f % group_size != 0:
            raise LoRAError(f"in_features {in_f} not divisible by group_size {group_size}")
        n_groups = in_f // group_size
        grouped = w.reshape(out_f, n_groups, group_size)
        absmax = grouped.abs().amax(dim=2).clamp(min=1.0e-8)
        scales = absmax / 7.0
        q = (grouped / scales.unsqueeze(-1)).round().clamp(-8, 7).to(tp.int32) + 8
        q_flat = q.reshape(out_f, in_f // 8, 8)
        shifts = tp.arange(0, 32, 4, dtype=tp.int32, device=w.device).reshape(1, 1, 8)
        packed = ((q_flat & 0xF) << shifts).sum(dim=-1).to(tp.int32)
        return cls(
            packed,
            scales,
            group_size=group_size,
            compute_dtype=compute_dtype,
            bias=linear.bias,
        )

    def dequantize(self, *, dtype: Any | None = None) -> tp.Tensor:
        shifts = tp.arange(0, 32, 4, dtype=tp.int32, device=self.qweight.device).reshape(1, 1, 8)
        unpacked = ((self.qweight.unsqueeze(-1) >> shifts) & 0xF).to(tp.float32)
        flat = unpacked.reshape(
            self.out_features, self.in_features // self.group_size, self.group_size
        )
        zeros = getattr(self, "zeros", None)
        zp = zeros.unsqueeze(-1) if zeros is not None else 8.0
        dense = ((flat - zp) * self.scales.unsqueeze(-1)).reshape(
            self.out_features, self.in_features
        )
        return dense.to(dtype or self.compute_dtype)

    @property
    def weight(self) -> tp.Tensor:
        return self.dequantize(dtype=self.compute_dtype)

    @property
    def bias(self) -> tp.Tensor | None:
        return getattr(self, "int4_bias", None)

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        w = self.dequantize(dtype=x.dtype).to(x.device)
        b = getattr(self, "int4_bias", None)
        return F.linear(x, w, b)


def quantize_linears_w4a16(
    model: nn.Module,
    target_modules: tuple[str, ...],
    *,
    group_size: int = 128,
    compute_dtype: Any = tp.bfloat16,
) -> int:
    """Replace matching ``nn.Linear`` modules with frozen ``FrozenInt4Linear``."""

    targets = set(target_modules)
    replaced = 0
    for name, module in list(model.named_modules()):
        if name.rsplit(".", 1)[-1] not in targets:
            continue
        if not isinstance(module, nn.Linear):
            continue
        parent: Any = model
        parts = name.split(".")
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(
            parent,
            parts[-1],
            FrozenInt4Linear.from_linear(
                module, group_size=group_size, compute_dtype=compute_dtype
            ),
        )
        replaced += 1
    return replaced


def inject_quant_lora(
    model: nn.Module,
    config: LoraConfig | None = None,
    *,
    quantize_missing_w4a16: bool = False,
    group_size: int = 128,
    compute_dtype: Any = tp.bfloat16,
) -> LoRAState:
    """Inject LoRA on top of existing frozen quantized bases (or W4A16-quantize first)."""

    config = config or LoraConfig()
    if quantize_missing_w4a16:
        quantize_linears_w4a16(
            model,
            config.target_modules,
            group_size=group_size,
            compute_dtype=compute_dtype,
        )
    return inject_lora(model, config)


__all__ = [
    "FrozenFP8Linear",
    "FrozenInt4Linear",
    "inject_quant_lora",
    "quantize_linears_w4a16",
]
