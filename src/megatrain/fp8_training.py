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

_HW_FP8_CACHE: dict[int, bool] = {}
_FP8_MM_BLOCKWISE_CACHE: dict[str, bool] = {}
_TRITON_FP8_KERNELS: dict[str, Any] | None = None
_TRITON_FP8_FAILED = False


def _get_triton_fp8_kernels() -> dict[str, Any] | None:
    """Lazily compile fused CUDA Triton kernels for blockwise FP8 quantization."""
    global _TRITON_FP8_KERNELS, _TRITON_FP8_FAILED
    if _TRITON_FP8_KERNELS is not None:
        return _TRITON_FP8_KERNELS
    if _TRITON_FP8_FAILED:
        return None
    try:
        import contextlib

        import triton
        import triton.language as tl
    except Exception:
        _TRITON_FP8_FAILED = True
        return None

    # Bind Triton CUDA driver to TensorPlay's active CUDA stream.
    dev_name = ""
    with contextlib.suppress(Exception):
        dev_name = str(tp.cuda.get_device_name(tp.cuda.current_device())).lower()
    if not any(k in dev_name for k in ("mars", "metax", "mx", "c500", "c550")):
        with contextlib.suppress(Exception):
            from triton.backends.nvidia.driver import CudaDriver

            triton.runtime.driver.set_active(CudaDriver())
    drv = triton.runtime.driver.active
    drv.get_current_device = lambda: tp.cuda.current_device()
    drv.get_current_stream = lambda dev: tp.cuda.current_stream(dev).cuda_stream

    from triton.language.extra.cuda import libdevice

    @triton.jit
    def _f32_to_fp8_u8(val, IS_E5M2: tl.constexpr):
        """Bit-exact OCP E4M3FN / E5M2 rounding to uint8 (runs on SM80+ without SM89 PTX)."""
        bits = val.to(tl.uint32, bitcast=True)
        sign = (bits >> 24) & 0x80
        abs_bits = bits & 0x7FFFFFFF
        exp = (abs_bits >> 23).to(tl.int32)
        mant = abs_bits & 0x7FFFFF
        if IS_E5M2:
            lsb = (mant >> 21) & 1
            rounded = (((exp - 112).to(tl.uint32)) << 23) + mant + 0xFFFFF + lsb
            norm_code = tl.minimum(rounded >> 21, 123)
            sub_code = libdevice.rint(tl.abs(val) * 65536.0).to(tl.uint32)
            code = tl.where(exp >= 113, norm_code, sub_code)
        else:
            lsb = (mant >> 20) & 1
            rounded = (((exp - 120).to(tl.uint32)) << 23) + mant + 0x7FFFF + lsb
            norm_code = tl.minimum(rounded >> 20, 126)
            sub_code = libdevice.rint(tl.abs(val) * 512.0).to(tl.uint32)
            code = tl.where(exp >= 121, norm_code, sub_code)
        return (sign | code).to(tl.uint8)

    @triton.jit
    def _fp8_u8_to_f32(u8, IS_E5M2: tl.constexpr):
        """Bit-exact OCP E4M3FN / E5M2 uint8 decode to float32 (runs on SM80+)."""
        u32 = u8.to(tl.uint32)
        sign_f32 = (u32 & 0x80) << 24
        code = u32 & 0x7F
        if IS_E5M2:
            exp_e = code >> 2
            mant_e = code & 0x3
            norm_bits = sign_f32 | ((exp_e + 112) << 23) | (mant_e << 21)
            norm_val = norm_bits.to(tl.float32, bitcast=True)
            sub_mag = mant_e.to(tl.float32) * (1.0 / 65536.0)
            sub_val = tl.where(sign_f32 != 0, -sub_mag, sub_mag)
            return tl.where(exp_e == 0, sub_val, norm_val)
        else:
            exp_e = code >> 3
            mant_e = code & 0x7
            norm_bits = sign_f32 | ((exp_e + 120) << 23) | (mant_e << 20)
            norm_val = norm_bits.to(tl.float32, bitcast=True)
            sub_mag = mant_e.to(tl.float32) * (1.0 / 512.0)
            sub_val = tl.where(sign_f32 != 0, -sub_mag, sub_mag)
            return tl.where(exp_e == 0, sub_val, norm_val)

    @triton.jit
    def _quant_tilewise_kernel(
        X_ptr,
        Q_ptr,
        S_ptr,
        M,
        K_orig,
        stride_xm,
        stride_xk,
        stride_qm,
        stride_qk,
        stride_sm,
        stride_sk,
        FP8_MAX: tl.constexpr,
        IS_E5M2: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_m = offs_m < M
        mask_k = offs_k < K_orig
        x = tl.load(
            X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-12)
        scale = amax / FP8_MAX
        q = _f32_to_fp8_u8(tl.clamp(x / scale[:, None], -FP8_MAX, FP8_MAX), IS_E5M2)
        tl.store(
            Q_ptr + offs_m[:, None] * stride_qm + offs_k[None, :] * stride_qk,
            q,
            mask=mask_m[:, None],
        )
        tl.store(
            S_ptr + offs_m * stride_sm + pid_k * stride_sk,
            scale,
            mask=mask_m,
        )

    @triton.jit
    def _quant_dequant_tilewise_kernel(
        X_ptr,
        Y_ptr,
        M,
        K,
        stride_xm,
        stride_xk,
        stride_ym,
        stride_yk,
        FP8_MAX: tl.constexpr,
        IS_E5M2: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_m = offs_m < M
        mask_k = offs_k < K
        mask = mask_m[:, None] & mask_k[None, :]
        x = tl.load(
            X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-12)
        scale = amax / FP8_MAX
        q_u8 = _f32_to_fp8_u8(tl.clamp(x / scale[:, None], -FP8_MAX, FP8_MAX), IS_E5M2)
        y = (_fp8_u8_to_f32(q_u8, IS_E5M2) * scale[:, None]).to(Y_ptr.dtype.element_ty)
        tl.store(
            Y_ptr + offs_m[:, None] * stride_ym + offs_k[None, :] * stride_yk,
            y,
            mask=mask,
        )

    @triton.jit
    def _quant_blockwise_small_kernel(
        W_ptr,
        Q_ptr,
        S_ptr,
        N_orig,
        K_orig,
        stride_wn,
        stride_wk,
        stride_qn,
        stride_qk,
        stride_sn,
        stride_sk,
        FP8_MAX: tl.constexpr,
        IS_E5M2: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_n = pid_n * BLOCK + tl.arange(0, BLOCK)
        offs_k = pid_k * BLOCK + tl.arange(0, BLOCK)
        mask_n = offs_n < N_orig
        mask_k = offs_k < K_orig
        w = tl.load(
            W_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(w)), 1e-12)
        scale = amax / FP8_MAX
        q = _f32_to_fp8_u8(tl.clamp(w / scale, -FP8_MAX, FP8_MAX), IS_E5M2)
        tl.store(Q_ptr + offs_n[:, None] * stride_qn + offs_k[None, :] * stride_qk, q)
        tl.store(S_ptr + pid_n * stride_sn + pid_k * stride_sk, scale)

    @triton.jit
    def _quant_blockwise_large_kernel(
        W_ptr,
        Q_ptr,
        S_ptr,
        N_orig,
        K_orig,
        stride_wn,
        stride_wk,
        stride_qn,
        stride_qk,
        stride_sn,
        stride_sk,
        FP8_MAX: tl.constexpr,
        IS_E5M2: tl.constexpr,
        BLOCK: tl.constexpr,
        SUB_M: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_k = pid_k * BLOCK + tl.arange(0, BLOCK)
        mask_k = offs_k < K_orig
        amax = tl.full((), 1e-12, dtype=tl.float32)
        for sub in tl.static_range(0, BLOCK, SUB_M):
            offs_n = pid_n * BLOCK + sub + tl.arange(0, SUB_M)
            mask_n = offs_n < N_orig
            w = tl.load(
                W_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(w)))
        scale = amax / FP8_MAX
        tl.store(S_ptr + pid_n * stride_sn + pid_k * stride_sk, scale)
        inv_scale = 1.0 / scale
        for sub in tl.static_range(0, BLOCK, SUB_M):
            offs_n = pid_n * BLOCK + sub + tl.arange(0, SUB_M)
            mask_n = offs_n < N_orig
            w = tl.load(
                W_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            q = _f32_to_fp8_u8(tl.clamp(w * inv_scale, -FP8_MAX, FP8_MAX), IS_E5M2)
            tl.store(Q_ptr + offs_n[:, None] * stride_qn + offs_k[None, :] * stride_qk, q)

    @triton.jit
    def _quant_dequant_blockwise_3d_kernel(
        W_ptr,
        Y_ptr,
        N,
        K,
        stride_we,
        stride_wn,
        stride_wk,
        stride_ye,
        stride_yn,
        stride_yk,
        FP8_MAX: tl.constexpr,
        IS_E5M2: tl.constexpr,
        BLOCK: tl.constexpr,
        SUB_M: tl.constexpr,
    ):
        pid_e = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)
        w_base = W_ptr + pid_e * stride_we
        y_base = Y_ptr + pid_e * stride_ye
        offs_k = pid_k * BLOCK + tl.arange(0, BLOCK)
        mask_k = offs_k < K
        if BLOCK <= 64:
            offs_n = pid_n * BLOCK + tl.arange(0, BLOCK)
            mask_n = offs_n < N
            mask = mask_n[:, None] & mask_k[None, :]
            w = tl.load(
                w_base + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            scale = tl.maximum(tl.max(tl.abs(w)), 1e-12) / FP8_MAX
            q_u8 = _f32_to_fp8_u8(tl.clamp(w / scale, -FP8_MAX, FP8_MAX), IS_E5M2)
            y = (_fp8_u8_to_f32(q_u8, IS_E5M2) * scale).to(Y_ptr.dtype.element_ty)
            tl.store(
                y_base + offs_n[:, None] * stride_yn + offs_k[None, :] * stride_yk,
                y,
                mask=mask,
            )
        else:
            amax = tl.full((), 1e-12, dtype=tl.float32)
            for sub in tl.static_range(0, BLOCK, SUB_M):
                offs_n = pid_n * BLOCK + sub + tl.arange(0, SUB_M)
                mask_n = offs_n < N
                w = tl.load(
                    w_base + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                    mask=mask_n[:, None] & mask_k[None, :],
                    other=0.0,
                ).to(tl.float32)
                amax = tl.maximum(amax, tl.max(tl.abs(w)))
            scale = amax / FP8_MAX
            inv_scale = 1.0 / scale
            for sub in tl.static_range(0, BLOCK, SUB_M):
                offs_n = pid_n * BLOCK + sub + tl.arange(0, SUB_M)
                mask_n = offs_n < N
                mask = mask_n[:, None] & mask_k[None, :]
                w = tl.load(
                    w_base + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                q_u8 = _f32_to_fp8_u8(tl.clamp(w * inv_scale, -FP8_MAX, FP8_MAX), IS_E5M2)
                y = (_fp8_u8_to_f32(q_u8, IS_E5M2) * scale).to(Y_ptr.dtype.element_ty)
                tl.store(
                    y_base + offs_n[:, None] * stride_yn + offs_k[None, :] * stride_yk,
                    y,
                    mask=mask,
                )

    _TRITON_FP8_KERNELS = {
        "triton": triton,
        "quant_tilewise": _quant_tilewise_kernel,
        "quant_dequant_tilewise": _quant_dequant_tilewise_kernel,
        "quant_blockwise_small": _quant_blockwise_small_kernel,
        "quant_blockwise_large": _quant_blockwise_large_kernel,
        "quant_dequant_blockwise_3d": _quant_dequant_blockwise_3d_kernel,
    }
    return _TRITON_FP8_KERNELS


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
    idx = 0 if dev.index is None else int(dev.index)
    cached = _HW_FP8_CACHE.get(idx)
    if cached is not None:
        return cached
    try:
        major, minor = tp.cuda.get_device_capability(idx)
        supported = (int(major), int(minor)) >= (8, 9)
    except Exception:
        supported = False
    _HW_FP8_CACHE[idx] = supported
    return supported


def _fp8_mm_supports_blockwise(device: Any, dtype: Any) -> bool:
    """Probe once per device whether Layer 0 ``ops.mega.fp8_mm`` accepts 2-D blockwise scales."""
    key = f"{device}|{dtype}"
    cached = _FP8_MM_BLOCKWISE_CACHE.get(key)
    if cached is not None:
        return cached
    fp8_dt = getattr(tp, "float8_e4m3fn", None)
    if fp8_dt is None:
        _FP8_MM_BLOCKWISE_CACHE[key] = False
        return False
    try:
        a = tp.zeros((16, 128), device=device, dtype=tp.float32).to(fp8_dt)
        b = tp.zeros((128, 128), device=device, dtype=tp.float32).to(fp8_dt).t()
        sa = tp.ones((16, 2), device=device, dtype=tp.float32)
        sb = tp.ones((2, 2), device=device, dtype=tp.float32)
        out = fp8_mm(a, b, sa, sb, out_dtype=dtype)
        ok = tuple(out.shape) == (16, 128)
    except Exception:
        ok = False
    _FP8_MM_BLOCKWISE_CACHE[key] = ok
    return ok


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
    m_dim, orig_k = int(x.shape[0]), int(x.shape[1])
    if x.device.type == "cuda" and fp8_dtype is not None and block_size in (16, 32, 64, 128, 256):
        kernels = _get_triton_fp8_kernels()
        if kernels is not None:
            num_blocks = (orig_k + block_size - 1) // block_size
            k_pad = num_blocks * block_size
            q_u8 = tp.empty((m_dim, k_pad), device=x.device, dtype=tp.uint8)
            scales = tp.empty((m_dim, num_blocks), device=x.device, dtype=tp.float32)
            bm = 16 if m_dim >= 16 else max(1, 1 << (m_dim - 1).bit_length())
            triton = kernels["triton"]
            kernels["quant_tilewise"][(triton.cdiv(m_dim, bm), num_blocks)](
                x,
                q_u8,
                scales,
                m_dim,
                orig_k,
                x.stride(0),
                x.stride(1),
                q_u8.stride(0),
                q_u8.stride(1),
                scales.stride(0),
                scales.stride(1),
                FP8_MAX=fp8_max,
                IS_E5M2=(fmt == "e5m2"),
                BLOCK_M=bm,
                BLOCK_K=block_size,
                num_warps=4,
            )
            return q_u8.view(fp8_dtype), scales, orig_k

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
    orig_n, orig_k = int(w.shape[0]), int(w.shape[1])
    if w.device.type == "cuda" and fp8_dtype is not None and block_size in (16, 32, 64, 128, 256):
        kernels = _get_triton_fp8_kernels()
        if kernels is not None:
            nb = (orig_n + block_size - 1) // block_size
            kb = (orig_k + block_size - 1) // block_size
            n_pad, k_pad = nb * block_size, kb * block_size
            q_u8 = tp.empty((n_pad, k_pad), device=w.device, dtype=tp.uint8)
            scales = tp.empty((nb, kb), device=w.device, dtype=tp.float32)
            if block_size <= 64:
                kernels["quant_blockwise_small"][(nb, kb)](
                    w,
                    q_u8,
                    scales,
                    orig_n,
                    orig_k,
                    w.stride(0),
                    w.stride(1),
                    q_u8.stride(0),
                    q_u8.stride(1),
                    scales.stride(0),
                    scales.stride(1),
                    FP8_MAX=fp8_max,
                    IS_E5M2=(fmt == "e5m2"),
                    BLOCK=block_size,
                    num_warps=4,
                )
            else:
                kernels["quant_blockwise_large"][(nb, kb)](
                    w,
                    q_u8,
                    scales,
                    orig_n,
                    orig_k,
                    w.stride(0),
                    w.stride(1),
                    q_u8.stride(0),
                    q_u8.stride(1),
                    scales.stride(0),
                    scales.stride(1),
                    FP8_MAX=fp8_max,
                    IS_E5M2=(fmt == "e5m2"),
                    BLOCK=block_size,
                    SUB_M=32,
                    num_warps=4,
                )
            return q_u8.view(fp8_dtype), scales, orig_n, orig_k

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


def quantize_dequantize_fp8_tilewise(
    x: tp.Tensor,
    *,
    block_size: int = 128,
    fmt: str = "e4m3fn",
    out_dtype: Any = None,
) -> tp.Tensor:
    """Fused ``1 x block_size`` FP8 quantize+dequantize preserving ``x.shape``."""
    target_dtype = out_dtype if out_dtype is not None else x.dtype
    fp8_dtype, fp8_max = _resolve_fp8_dtype_and_max(fmt)
    m_dim, orig_k = int(x.shape[0]), int(x.shape[1])
    if x.device.type == "cuda" and fp8_dtype is not None and block_size in (16, 32, 64, 128, 256):
        kernels = _get_triton_fp8_kernels()
        if kernels is not None:
            num_blocks = (orig_k + block_size - 1) // block_size
            y = tp.empty((m_dim, orig_k), device=x.device, dtype=target_dtype)
            bm = 16 if m_dim >= 16 else max(1, 1 << (m_dim - 1).bit_length())
            triton = kernels["triton"]
            kernels["quant_dequant_tilewise"][(triton.cdiv(m_dim, bm), num_blocks)](
                x,
                y,
                m_dim,
                orig_k,
                x.stride(0),
                x.stride(1),
                y.stride(0),
                y.stride(1),
                FP8_MAX=fp8_max,
                IS_E5M2=(fmt == "e5m2"),
                BLOCK_M=bm,
                BLOCK_K=block_size,
                num_warps=4,
            )
            return y
    q, scales, _ = quantize_fp8_tilewise(x, block_size=block_size, fmt=fmt)
    num_k = int(scales.shape[1])
    dq = (q.float().reshape(m_dim, num_k, block_size) * scales.unsqueeze(-1)).reshape(m_dim, -1)[
        :, :orig_k
    ]
    return dq if target_dtype == tp.float32 else dq.to(target_dtype)


def quantize_dequantize_fp8_blockwise_nd(
    w: tp.Tensor,
    *,
    block_size: int = 128,
    fmt: str = "e4m3fn",
    out_dtype: Any = None,
) -> tp.Tensor:
    """Fused block_size x block_size FP8 quant+dequant on 2D [N, K] or 3D [E, N, K]."""
    target_dtype = out_dtype if out_dtype is not None else w.dtype
    fp8_dtype, fp8_max = _resolve_fp8_dtype_and_max(fmt)
    is_2d = w.dim() == 2
    w3 = w.unsqueeze(0) if is_2d else w
    e_dim, orig_n, orig_k = int(w3.shape[0]), int(w3.shape[1]), int(w3.shape[2])
    if w3.device.type == "cuda" and fp8_dtype is not None and block_size in (16, 32, 64, 128, 256):
        kernels = _get_triton_fp8_kernels()
        if kernels is not None:
            nb = (orig_n + block_size - 1) // block_size
            kb = (orig_k + block_size - 1) // block_size
            y3 = tp.empty((e_dim, orig_n, orig_k), device=w3.device, dtype=target_dtype)
            kernels["quant_dequant_blockwise_3d"][(e_dim, nb, kb)](
                w3,
                y3,
                orig_n,
                orig_k,
                w3.stride(0),
                w3.stride(1),
                w3.stride(2),
                y3.stride(0),
                y3.stride(1),
                y3.stride(2),
                FP8_MAX=fp8_max,
                IS_E5M2=(fmt == "e5m2"),
                BLOCK=block_size,
                SUB_M=32,
                num_warps=4,
            )
            return y3.squeeze(0) if is_2d else y3
    if is_2d:
        q, scales, _, _ = quantize_fp8_blockwise(w, block_size=block_size, fmt=fmt)
        nb, kb = int(scales.shape[0]), int(scales.shape[1])
        dq = (
            (
                q.float().reshape(nb, block_size, kb, block_size).permute(0, 2, 1, 3)
                * scales.unsqueeze(-1).unsqueeze(-1)
            )
            .permute(0, 2, 1, 3)
            .reshape(nb * block_size, kb * block_size)[:orig_n, :orig_k]
        )
        return dq if target_dtype == tp.float32 else dq.to(target_dtype)
    slices = [
        quantize_dequantize_fp8_blockwise_nd(
            w3[idx], block_size=block_size, fmt=fmt, out_dtype=target_dtype
        )
        for idx in range(e_dim)
    ]
    return tp.stack(slices, dim=0)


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
    """Compute a @ b_nk.T via single-call ops.mega.fp8_mm or fused blockwise fallback."""
    target_dtype = out_dtype if out_dtype is not None else a.dtype
    k_blk = min(block_size, weight_block_size)

    if _fp8_mm_supports_blockwise(a.device, target_dtype):
        a_q, a_scales, _ = quantize_fp8_tilewise(a, block_size=k_blk, fmt=a_fmt)
        b_q, b_scales, orig_n, _ = quantize_fp8_blockwise(b_nk, block_size=k_blk, fmt=b_fmt)
        out = fp8_mm(
            a_q,
            b_q.t(),
            a_scales,
            b_scales.t().contiguous(),
            out_dtype=target_dtype,
            use_fast_accum=use_fast_accum,
        )
        return out[:, :orig_n] if orig_n != int(out.shape[1]) else out

    # Fast single-GEMM fallback when Layer 0 fp8_mm only accepts scalar/per-tensor scales:
    # fused blockwise quantize+dequantize in compute dtype followed by one GEMM.
    compute_dtype = (
        target_dtype
        if (a.device.type == "cuda" and target_dtype in (tp.bfloat16, tp.float16))
        else tp.float32
    )
    a_dq = quantize_dequantize_fp8_tilewise(a, block_size=k_blk, fmt=a_fmt, out_dtype=compute_dtype)
    b_dq = quantize_dequantize_fp8_blockwise_nd(
        b_nk, block_size=k_blk, fmt=b_fmt, out_dtype=compute_dtype
    )
    out = tp.matmul(a_dq, b_dq.t())
    return out if out.dtype == target_dtype else out.to(target_dtype)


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
                    weight.t(),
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
                    g_2d.t(),
                    x_2d.t(),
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
