# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Blockwise FP8 training (1x128 activation tiles, 128x128 weight blocks).

Dispatches quantized block GEMMs through Layer 0 ``tensorplay.ops.mega.fp8_mm``:
* On Ada/Hopper/Blackwell (SM89+), ``fp8_mm`` lowers to native FP8 tensor cores.
* On Ampere (SM86, e.g. RTX 3090) and CPU, ``fp8_mm`` executes the exact
  blockwise FP8 quantization/dequantization math in float32 accumulation so
  dynamic scaling, quantization noise, autograd backward, and convergence are
  verified faithfully on local hardware.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import tensorplay as tp
import tensorplay.nn as nn
from tensorplay.autograd.function import Function
from tensorplay.ops.mega import fp8_mm

_FP8_E4M3_MAX = 448.0
_FP8_E5M2_MAX = 57344.0
_SCALE_EPS = 1e-12


@dataclass(frozen=True, slots=True)
class FP8Config:
    """Configuration for blockwise FP8 linear & MoE training."""

    enabled: bool = True
    block_size: int = 128
    weight_block_size: int = 128
    format: str = "e4m3fn"
    grad_format: str = "e5m2"
    use_fast_accum: bool = False
    quantize_backward: bool = True

    def __post_init__(self) -> None:
        if self.block_size < 16 or self.weight_block_size < 16:
            raise ValueError("FP8 block sizes must be >= 16")
        if self.format not in ("e4m3fn", "e5m2"):
            raise ValueError(f"unsupported FP8 format: {self.format!r}")
        if self.grad_format not in ("e4m3fn", "e5m2"):
            raise ValueError(f"unsupported FP8 grad_format: {self.grad_format!r}")


def _resolve_fp8_dtype_and_max(fmt: str) -> tuple[Any, float]:
    if fmt == "e4m3fn":
        dtype = getattr(tp, "float8_e4m3fn", None)
        return dtype, _FP8_E4M3_MAX
    dtype = getattr(tp, "float8_e5m2", None)
    return dtype, _FP8_E5M2_MAX


def hardware_fp8_supported(device: Any = None) -> bool:
    """Return True when the active CUDA device natively accelerates FP8 MMA (SM89+)."""
    if not tp.cuda.is_available():
        return False
    dev = tp.device(device) if device is not None else tp.device("cuda", tp.cuda.current_device())
    if dev.type != "cuda":
        return False
    try:
        major, minor = tp.cuda.get_device_capability(dev.index or 0)
    except Exception:
        return False
    return (int(major), int(minor)) >= (8, 9)


def _pad_last_dim(x: tp.Tensor, multiple: int) -> tuple[tp.Tensor, int]:
    orig = int(x.shape[-1])
    rem = orig % multiple
    if rem == 0:
        return x, orig
    pad_len = multiple - rem
    pad_shape = (*x.shape[:-1], pad_len)
    zeros = tp.zeros(pad_shape, device=x.device, dtype=x.dtype)
    return tp.cat((x, zeros), dim=-1), orig


def _pad_2d(w: tp.Tensor, block_m: int, block_n: int) -> tuple[tp.Tensor, int, int]:
    orig_m, orig_n = int(w.shape[0]), int(w.shape[1])
    w_pad, _ = _pad_last_dim(w, block_n)
    rem_m = orig_m % block_m
    if rem_m != 0:
        pad_m = block_m - rem_m
        zeros = tp.zeros((pad_m, int(w_pad.shape[1])), device=w.device, dtype=w.dtype)
        w_pad = tp.cat((w_pad, zeros), dim=0)
    return w_pad, orig_m, orig_n


def _cast_to_fp8(x_scaled: tp.Tensor, fp8_dtype: Any, fp8_max: float) -> tp.Tensor:
    clamped = x_scaled.clamp(min=-fp8_max, max=fp8_max)
    if fp8_dtype is not None:
        return clamped.to(fp8_dtype)
    return clamped.to(tp.float32)


def quantize_fp8_tilewise(
    x: tp.Tensor,
    *,
    block_size: int = 128,
    fmt: str = "e4m3fn",
) -> tuple[tp.Tensor, tp.Tensor, int]:
    """Quantize a 2D activation tensor ``[M, K]`` with ``1 x block_size`` dynamic scales.

    Returns ``(x_q [M, K_pad], scales [M, num_k_blocks] float32, orig_k)``.
    """
    if x.dim() != 2:
        raise ValueError(f"quantize_fp8_tilewise expects 2D tensor, got {tuple(x.shape)}")
    fp8_dtype, fp8_max = _resolve_fp8_dtype_and_max(fmt)
    x_pad, orig_k = _pad_last_dim(x.float(), block_size)
    m_dim, k_pad = int(x_pad.shape[0]), int(x_pad.shape[1])
    num_blocks = k_pad // block_size
    blocked = x_pad.reshape(m_dim, num_blocks, block_size)
    amax = blocked.abs().amax(dim=-1).clamp(min=_SCALE_EPS)
    scales = amax / fp8_max
    scaled = blocked / scales.unsqueeze(-1)
    q = _cast_to_fp8(scaled.reshape(m_dim, k_pad), fp8_dtype, fp8_max)
    return q, scales, orig_k


def quantize_fp8_blockwise(
    w: tp.Tensor,
    *,
    block_size: int = 128,
    fmt: str = "e4m3fn",
) -> tuple[tp.Tensor, tp.Tensor, int, int]:
    """Quantize a 2D weight tensor ``[N, K]`` with ``block_size x block_size`` dynamic scales.

    Returns ``(w_q [N_pad, K_pad], scales [num_n_blocks, num_k_blocks] float32, orig_n, orig_k)``.
    """
    if w.dim() != 2:
        raise ValueError(f"quantize_fp8_blockwise expects 2D tensor, got {tuple(w.shape)}")
    fp8_dtype, fp8_max = _resolve_fp8_dtype_and_max(fmt)
    w_pad, orig_n, orig_k = _pad_2d(w.float(), block_size, block_size)
    n_pad, k_pad = int(w_pad.shape[0]), int(w_pad.shape[1])
    nb = n_pad // block_size
    kb = k_pad // block_size
    blocked = w_pad.reshape(nb, block_size, kb, block_size).permute(0, 2, 1, 3)
    amax = blocked.abs().amax(dim=(-2, -1)).clamp(min=_SCALE_EPS)
    scales = amax / fp8_max
    scaled = blocked / scales.unsqueeze(-1).unsqueeze(-1)
    q = _cast_to_fp8(
        scaled.permute(0, 2, 1, 3).reshape(n_pad, k_pad),
        fp8_dtype,
        fp8_max,
    )
    return q, scales, orig_n, orig_k


def _blockwise_fp8_gemm_2d(
    a: tp.Tensor,
    b_nk: tp.Tensor,
    *,
    block_size: int = 128,
    weight_block_size: int = 128,
    a_fmt: str = "e4m3fn",
    b_fmt: str = "e4m3fn",
    out_dtype: Any = None,
    use_fast_accum: bool = False,
) -> tp.Tensor:
    """Compute ``a @ b_nk.T`` via tiled Layer 0 ``tensorplay.ops.mega.fp8_mm``."""
    target_dtype = out_dtype if out_dtype is not None else a.dtype
    k_blk = min(block_size, weight_block_size)
    n_blk = weight_block_size

    a_q, a_scales, _ = quantize_fp8_tilewise(a, block_size=k_blk, fmt=a_fmt)
    b_q, b_scales, orig_n, _ = quantize_fp8_blockwise(b_nk, block_size=k_blk, fmt=b_fmt)
    if n_blk != k_blk:
        # Weight rows use k_blk tiling above so K tiles align 1:1 with activation tiles.
        n_blk = k_blk

    m_dim = int(a_q.shape[0])
    n_pad = int(b_q.shape[0])
    num_k = int(a_scales.shape[1])
    num_n = int(b_scales.shape[0])

    out_chunks: list[tp.Tensor] = []
    for ni in range(num_n):
        n0 = ni * n_blk
        n1 = min(n0 + n_blk, n_pad)
        acc = tp.zeros((m_dim, n1 - n0), device=a.device, dtype=tp.float32)
        for ki in range(num_k):
            k0 = ki * k_blk
            k1 = k0 + k_blk
            a_tile = a_q[:, k0:k1].contiguous()
            b_tile_t = b_q[n0:n1, k0:k1].t().contiguous()
            sa = a_scales[:, ki : ki + 1].contiguous()
            sb = b_scales[ni : ni + 1, ki : ki + 1].contiguous()
            acc = acc + fp8_mm(
                a_tile,
                b_tile_t,
                sa,
                sb,
                out_dtype=tp.float32,
                use_fast_accum=use_fast_accum,
            )
        out_chunks.append(acc)
    out = out_chunks[0] if len(out_chunks) == 1 else tp.cat(out_chunks, dim=1)
    return out[:, :orig_n].to(target_dtype)


class _BlockwiseFP8LinearFn(Function):
    """Differentiable blockwise FP8 linear operation backed by ``ops.mega.fp8_mm``."""

    @staticmethod
    def forward(
        ctx: Any,
        x: tp.Tensor,
        weight: tp.Tensor,
        bias: tp.Tensor | None,
        config: FP8Config,
    ) -> tp.Tensor:
        ctx.save_for_backward(x, weight)
        ctx.has_bias = bias is not None
        ctx.config = config
        orig_shape = x.shape
        x_2d = x.reshape(-1, int(orig_shape[-1]))
        out_2d = _blockwise_fp8_gemm_2d(
            x_2d,
            weight,
            block_size=config.block_size,
            weight_block_size=config.weight_block_size,
            a_fmt=config.format,
            b_fmt=config.format,
            out_dtype=x.dtype,
            use_fast_accum=config.use_fast_accum,
        )
        if bias is not None:
            out_2d = out_2d + bias.to(out_2d.dtype)
        return out_2d.reshape(*orig_shape[:-1], int(weight.shape[0]))

    @staticmethod
    def backward(ctx: Any, grad_output: tp.Tensor):
        x, weight = ctx.saved_tensors
        config: FP8Config = ctx.config
        orig_shape = x.shape
        in_features = int(orig_shape[-1])
        out_features = int(weight.shape[0])
        g_2d = grad_output.reshape(-1, out_features)
        x_2d = x.reshape(-1, in_features)

        grad_x = None
        grad_w = None
        grad_b = None

        if ctx.needs_input_grad[0]:
            if config.quantize_backward:
                gx_2d = _blockwise_fp8_gemm_2d(
                    g_2d,
                    weight.t().contiguous(),
                    block_size=config.block_size,
                    weight_block_size=config.weight_block_size,
                    a_fmt=config.grad_format,
                    b_fmt=config.format,
                    out_dtype=x.dtype,
                    use_fast_accum=config.use_fast_accum,
                )
            else:
                gx_2d = (g_2d.float() @ weight.float()).to(x.dtype)
            grad_x = gx_2d.reshape(orig_shape)

        if ctx.needs_input_grad[1]:
            if config.quantize_backward:
                gw = _blockwise_fp8_gemm_2d(
                    g_2d.t().contiguous(),
                    x_2d.t().contiguous(),
                    block_size=config.block_size,
                    weight_block_size=config.weight_block_size,
                    a_fmt=config.grad_format,
                    b_fmt=config.format,
                    out_dtype=weight.dtype,
                    use_fast_accum=config.use_fast_accum,
                )
            else:
                gw = (g_2d.float().t() @ x_2d.float()).to(weight.dtype)
            grad_w = gw

        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_b = g_2d.float().sum(dim=0).to(grad_output.dtype)

        return grad_x, grad_w, grad_b, None


def blockwise_fp8_linear(
    x: tp.Tensor,
    weight: tp.Tensor,
    bias: tp.Tensor | None = None,
    *,
    config: FP8Config | None = None,
) -> tp.Tensor:
    """Apply a differentiable blockwise FP8 linear projection."""
    cfg = config or FP8Config()
    if not cfg.enabled:
        out = x @ weight.t()
        return out + bias if bias is not None else out
    return _BlockwiseFP8LinearFn.apply(x, weight, bias, cfg)


class FP8Linear(nn.Module):
    """Drop-in ``nn.Linear`` replacement using blockwise FP8 forward/backward."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        config: FP8Config | None = None,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.fp8_config = config or FP8Config()
        w = tp.empty((self.out_features, self.in_features), device=device, dtype=dtype)
        with tp.no_grad():
            bound = 1.0 / math.sqrt(self.in_features)
            w.uniform_(-bound, bound)
        self.weight = nn.Parameter(w)
        if bias:
            b = tp.zeros((self.out_features,), device=device, dtype=dtype)
            self.bias: nn.Parameter | None = nn.Parameter(b)
        else:
            self.bias = None

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        config: FP8Config | None = None,
    ) -> FP8Linear:
        mod = cls(
            int(linear.weight.shape[1]),
            int(linear.weight.shape[0]),
            bias=linear.bias is not None,
            config=config,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )
        with tp.no_grad():
            mod.weight.copy_(linear.weight.detach())
            if linear.bias is not None and mod.bias is not None:
                mod.bias.copy_(linear.bias.detach())
        mod.weight.requires_grad_(linear.weight.requires_grad)
        if mod.bias is not None and linear.bias is not None:
            mod.bias.requires_grad_(linear.bias.requires_grad)
        return mod

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        return blockwise_fp8_linear(x, self.weight, self.bias, config=self.fp8_config)


def convert_linear_to_fp8(
    module: nn.Module,
    *,
    config: FP8Config | None = None,
    skip_names: Iterable[str] = ("gate", "lm_head", "head"),
) -> int:
    """Recursively replace eligible ``nn.Linear`` layers with :class:`FP8Linear`.

    Returns the number of converted layers. Router gates and output heads are
    kept in high precision by default.
    """
    cfg = config or FP8Config()
    skipped = set(skip_names)
    converted = 0

    def _visit(parent: nn.Module, prefix: str) -> None:
        nonlocal converted
        for child_name, child in list(parent._modules.items()):
            if child is None:
                continue
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if child_name in skipped or full_name in skipped:
                continue
            if type(child) is nn.Linear:
                parent._modules[child_name] = FP8Linear.from_linear(child, config=cfg)
                converted += 1
            else:
                _visit(child, full_name)

    _visit(module, "")
    return converted


__all__ = [
    "FP8Config",
    "FP8Linear",
    "blockwise_fp8_linear",
    "convert_linear_to_fp8",
    "hardware_fp8_supported",
    "quantize_fp8_blockwise",
    "quantize_fp8_tilewise",
]
