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
import tensorplay.functional as tpF
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from megainfer.contracts.quant import dequantize_fp8_blockwise

from .base import LoraConfig, LoRAError, LoRAState, inject_lora

_NATIVE_INT4_GROUP_SIZES = frozenset((32, 64, 128, 256))
_NATIVE_INT4_DTYPES = frozenset((tp.float32, tp.float16, tp.bfloat16))


def _is_tracing_or_compiling(value: Any = None) -> bool:
    compiler = getattr(tp, "compiler", None)
    if compiler is not None and (compiler.is_compiling() or compiler.is_exporting()):
        return True
    if value is not None:
        try:
            from tensorplay.graph.proxy import Proxy

            if isinstance(value, Proxy):
                return True
        except Exception:
            pass
    return False


def _unpack_int32_nibbles(qweight: tp.Tensor, out_features: int, in_features: int) -> tp.Tensor:
    """Unpack ``[N, K // 8]`` int32 little-endian nibbles into ``[N, K]`` int32 codes."""
    packed_u8 = qweight.contiguous().view(tp.uint8)
    low = packed_u8.bitwise_and(0x0F)
    high = packed_u8.bitwise_right_shift(4)
    return (
        tp.stack((low, high), dim=-1).reshape(out_features, in_features).to(tp.int32).contiguous()
    )


class _FrozenInt4MatmulFn(tp.autograd.Function):
    """Native fused W4A16 forward with differentiable input gradient for LoRA training."""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: tp.Tensor,
        packed: tp.Tensor,
        scale_zero: tp.Tensor,
        group_size: int,
        module: Any,
    ) -> tp.Tensor:
        ctx.module = module
        if x_2d.device.type == "cuda":
            return tpF._weight_int4pack_mm(x_2d, packed, group_size, scale_zero)
        return tpF._weight_int4pack_mm_for_cpu(x_2d, packed, group_size, scale_zero)

    @staticmethod
    def backward(ctx: Any, grad_output: tp.Tensor) -> tuple[Any, ...]:
        weight = ctx.module.dequantize(dtype=grad_output.dtype)
        if weight.device != grad_output.device:
            weight = weight.to(grad_output.device)
        grad_x = tp.matmul(grad_output, weight)
        return grad_x, None, None, None, None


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
        self._native_int4_cache: tuple[str, Any, tuple[int, ...], tp.Tensor, tp.Tensor] | None = (
            None
        )
        self._refresh_native_int4_cache(self.qweight.device, self.compute_dtype)

    def _native_int4_supported(self, device: Any, dtype: Any) -> bool:
        dev_type = getattr(device, "type", str(device))
        if self.group_size not in _NATIVE_INT4_GROUP_SIZES:
            return False
        if dtype not in _NATIVE_INT4_DTYPES:
            return False
        if dev_type == "cuda":
            return (self.out_features % 8) == 0 and (self.in_features % 32) == 0
        if dev_type == "cpu":
            return (self.out_features % 16) == 0 and (self.in_features % 2) == 0
        return False

    @staticmethod
    def _safe_version(tensor: tp.Tensor | None) -> int:
        if tensor is None:
            return -1
        try:
            return int(tensor._version)
        except RuntimeError:
            return -2

    def _buffer_signature(self) -> tuple[int, ...]:
        zeros = getattr(self, "zeros", None)
        return (
            id(self.qweight),
            self._safe_version(self.qweight),
            id(self.scales),
            self._safe_version(self.scales),
            id(zeros) if zeros is not None else 0,
            self._safe_version(zeros),
        )

    def _refresh_native_int4_cache(
        self, device: Any, dtype: Any
    ) -> tuple[tp.Tensor, tp.Tensor] | None:
        if not self._native_int4_supported(device, dtype):
            return None
        if _is_tracing_or_compiling(self.qweight):
            return None
        dev_key = str(device)
        sig = self._buffer_signature()
        cached = self._native_int4_cache
        if cached is not None and cached[0] == dev_key and cached[1] == dtype and cached[2] == sig:
            return cached[3], cached[4]
        with tp.no_grad():
            qw = self.qweight if self.qweight.device == device else self.qweight.to(device)
            codes = _unpack_int32_nibbles(qw, self.out_features, self.in_features)
            dev_type = getattr(device, "type", str(device))
            if dev_type == "cuda":
                packed = tp._C._convert_weight_to_int4pack(codes, 2)
            else:
                packed = tp._C._convert_weight_to_int4pack_for_cpu(codes, 2)
            scales_f32 = (
                self.scales
                if self.scales.device == device and self.scales.dtype == tp.float32
                else self.scales.to(device=device, dtype=tp.float32)
            )
            zeros = getattr(self, "zeros", None)
            if zeros is not None:
                zeros_f32 = (
                    zeros
                    if zeros.device == device and zeros.dtype == tp.float32
                    else zeros.to(device=device, dtype=tp.float32)
                )
                zero_t = ((8.0 - zeros_f32) * scales_f32).to(dtype).t().contiguous()
            else:
                zero_t = tp.zeros(
                    (self.in_features // self.group_size, self.out_features),
                    dtype=dtype,
                    device=device,
                )
            scale_t = scales_f32.to(dtype).t().contiguous()
            scale_zero = tp.stack((scale_t, zero_t), dim=-1).contiguous()
        self._native_int4_cache = (dev_key, dtype, sig, packed, scale_zero)
        return packed, scale_zero

    def _apply(self, fn: Any, recurse: bool = True) -> FrozenInt4Linear:
        self._native_int4_cache = None
        result = super()._apply(fn, recurse=recurse)
        if not _is_tracing_or_compiling(self.qweight):
            self._refresh_native_int4_cache(self.qweight.device, self.compute_dtype)
        return result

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
        b = getattr(self, "int4_bias", None)
        if self._native_int4_supported(x.device, x.dtype):
            dev_key = str(x.device)
            sig = self._buffer_signature()
            cached = self._native_int4_cache
            pair: tuple[tp.Tensor, tp.Tensor] | None = None
            if (
                cached is not None
                and cached[0] == dev_key
                and cached[1] == x.dtype
                and cached[2] == sig
            ):
                pair = (cached[3], cached[4])
            elif not _is_tracing_or_compiling(x):
                pair = self._refresh_native_int4_cache(x.device, x.dtype)

            if pair is not None:
                packed, scale_zero = pair
                orig_ndim = x.ndim
                if orig_ndim == 1:
                    x_2d = x.unsqueeze(0)
                elif orig_ndim == 2:
                    x_2d = x
                else:
                    x_2d = x.reshape(-1, self.in_features)
                if not x_2d.is_contiguous():
                    x_2d = x_2d.contiguous()

                if tp.is_grad_enabled() and x.requires_grad:
                    out = _FrozenInt4MatmulFn.apply(x_2d, packed, scale_zero, self.group_size, self)
                elif x_2d.device.type == "cuda":
                    out = tpF._weight_int4pack_mm(x_2d, packed, self.group_size, scale_zero)
                else:
                    out = tpF._weight_int4pack_mm_for_cpu(x_2d, packed, self.group_size, scale_zero)

                if orig_ndim == 1:
                    out = out.squeeze(0)
                elif orig_ndim > 2:
                    out = out.reshape(*x.shape[:-1], self.out_features)
                if b is not None:
                    b_eff = (
                        b
                        if b.dtype == out.dtype and b.device == out.device
                        else b.to(device=out.device, dtype=out.dtype)
                    )
                    out = out + b_eff
                return out

        w = self.dequantize(dtype=x.dtype)
        if w.device != x.device:
            w = w.to(x.device)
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
