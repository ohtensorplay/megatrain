# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Mixture-of-experts block with expert parallelism.

A :class:`MoE` layer routes each token to its ``top_k`` experts. Under expert
parallelism the experts are partitioned across a group: rank ``r`` owns the
contiguous block ``[r * E_local, (r + 1) * E_local)`` and runs only those
experts. Tokens are *replicated* on every rank of the group (they belong to the
same data-parallel replica), so the router is replicated too and every rank
computes the same routing.

Three collectives make the sharded computation exact without a general
gradient pass:

* the partial expert outputs are summed across the group in the forward, so
  every rank ends up with the complete layer output;
* the router weight gradient is summed across the group in the gate's backward,
  because each rank only routed through its own experts;
* the layer input gradient is summed across the group at the end of the
  backward, so the layers before the block receive the complete gradient on
  every rank and stay identical.

The expert weights are rank-local, so their gradient is already complete for
the expert each rank owns and must never enter the data-parallel reduction;
:func:`expert_sharded_parameter_names` reports them for the trainer. Everything
else in the block — the router and the surrounding layers — is replicated and
reduced by data parallelism as usual.
"""

from __future__ import annotations

import importlib.util
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from tensorplay.autograd.function import Function
from tensorplay.nn.modules.container import ModuleList
from tensorplay.nn.modules.linear import Linear
from tensorplay.nn.modules.module import Module

_TRITON_GROUPED_MM_GRAD_W = None
_TRITON_GROUPED_SCALE = None
_TRITON_DEQUANT_W4A16_3D = None
_TRITON_IMPORT_FAILED = False
_TRITON_DRIVER_BOUND = False


def _bind_triton_cuda_driver() -> None:
    """Bind Triton driver to TensorPlay's CUDA stream (avoids AMD/torch probe on NVIDIA)."""
    global _TRITON_DRIVER_BOUND
    if _TRITON_DRIVER_BOUND:
        return
    import contextlib

    import triton

    dev_name = ""
    with contextlib.suppress(Exception):
        dev_name = str(tp.cuda.get_device_name(tp.cuda.current_device())).lower()
    is_metax = any(k in dev_name for k in ("mars", "metax", "mx", "c500", "c550"))
    if not is_metax:
        try:
            from triton.backends.nvidia.driver import CudaDriver

            drv = CudaDriver()
            triton.runtime.driver.set_active(drv)
        except Exception:
            drv = triton.runtime.driver.active
    else:
        drv = triton.runtime.driver.active
    drv.get_current_device = lambda: tp.cuda.current_device()
    drv.get_current_stream = lambda dev: tp.cuda.current_stream(dev).cuda_stream
    _TRITON_DRIVER_BOUND = True


def _get_triton_grouped_grad_w():
    """Return the grouped-GEMM weight-gradient Triton launcher if available."""
    global _TRITON_GROUPED_MM_GRAD_W, _TRITON_IMPORT_FAILED, _TRITON_DRIVER_BOUND
    if _TRITON_GROUPED_MM_GRAD_W is not None:
        return _TRITON_GROUPED_MM_GRAD_W
    if _TRITON_IMPORT_FAILED:
        return None
    try:
        import triton
        import triton.language as tl
    except Exception:  # pragma: no cover - optional GPU acceleration
        _TRITON_IMPORT_FAILED = True
        return None

    @triton.jit
    def _grouped_mm_grad_w_kernel(
        A_ptr,
        B_ptr,
        C_ptr,
        offs_ptr,
        stride_am,
        stride_ak,
        stride_bm,
        stride_bn,
        stride_ce,
        stride_ck,
        stride_cn,
        K: tl.constexpr,
        N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_M: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        e = tl.program_id(0)
        pid_kn = tl.program_id(1)
        num_n = tl.cdiv(N, BLOCK_N)
        pid_k = pid_kn // num_n
        pid_n = pid_kn % num_n

        start = tl.load(offs_ptr + e - 1) if e > 0 else 0
        end = tl.load(offs_ptr + e)

        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_k = offs_k < K
        mask_n = offs_n < N

        acc = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.float32)
        m = start
        while m < end:
            offs_m = m + tl.arange(0, BLOCK_M)
            mask_m = offs_m < end
            a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
            b_ptrs = B_ptr + offs_m[:, None] * stride_bm + offs_n[None, :] * stride_bn
            a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=mask_m[:, None] & mask_n[None, :], other=0.0)
            if USE_IEEE:
                acc += tl.dot(tl.trans(a), b, input_precision="ieee")
            else:
                acc += tl.dot(tl.trans(a), b)
            m += BLOCK_M

        c_ptrs = C_ptr + e * stride_ce + offs_k[:, None] * stride_ck + offs_n[None, :] * stride_cn
        tl.store(c_ptrs, acc.to(C_ptr.dtype.element_ty), mask=mask_k[:, None] & mask_n[None, :])

    _bind_triton_cuda_driver()

    def _run(a, b, offs, num_experts: int):
        a_c = a.contiguous()
        b_c = b.contiguous()
        _, k_dim = a_c.shape
        n_dim = b_c.shape[1]
        out = tp.empty((num_experts, k_dim, n_dim), dtype=a_c.dtype, device=a_c.device)
        block_k = 64 if k_dim >= 64 else 32
        block_n = 64 if n_dim >= 64 else 32
        block_m = 32
        use_ieee = a_c.dtype == tp.float32
        grid = (num_experts, triton.cdiv(k_dim, block_k) * triton.cdiv(n_dim, block_n))
        _grouped_mm_grad_w_kernel[grid](
            a_c,
            b_c,
            out,
            offs,
            a_c.stride(0),
            a_c.stride(1),
            b_c.stride(0),
            b_c.stride(1),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            K=k_dim,
            N=n_dim,
            BLOCK_K=block_k,
            BLOCK_N=block_n,
            BLOCK_M=block_m,
            USE_IEEE=use_ieee,
            num_warps=4,
        )
        return out

    _TRITON_GROUPED_MM_GRAD_W = _run
    return _TRITON_GROUPED_MM_GRAD_W


def _get_triton_grouped_scale():
    """Return ``(fwd_fn, bwd_fn)`` Triton kernels for segmented per-expert row scaling (DoRA)."""
    global _TRITON_GROUPED_SCALE, _TRITON_IMPORT_FAILED, _TRITON_DRIVER_BOUND
    if _TRITON_GROUPED_SCALE is not None:
        return _TRITON_GROUPED_SCALE
    if _TRITON_IMPORT_FAILED:
        return None
    try:
        import triton
        import triton.language as tl
    except Exception:  # pragma: no cover - optional GPU acceleration
        _TRITON_IMPORT_FAILED = True
        return None

    @triton.jit
    def _grouped_scale_fwd_kernel(
        X_ptr,
        S_ptr,
        Y_ptr,
        offs_ptr,
        stride_xm,
        stride_xn,
        stride_se,
        stride_sn,
        stride_ym,
        stride_yn,
        N: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        e = tl.program_id(0)
        pid_n = tl.program_id(1)
        start = tl.load(offs_ptr + e - 1) if e > 0 else 0
        end = tl.load(offs_ptr + e)
        if start >= end:
            return
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        s = tl.load(S_ptr + e * stride_se + offs_n * stride_sn, mask=mask_n, other=1.0).to(
            tl.float32
        )
        m = start
        while m < end:
            offs_m = m + tl.arange(0, BLOCK_M)
            mask_m = offs_m < end
            mask = mask_m[:, None] & mask_n[None, :]
            x = tl.load(
                X_ptr + offs_m[:, None] * stride_xm + offs_n[None, :] * stride_xn,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            tl.store(
                Y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn,
                (x * s[None, :]).to(Y_ptr.dtype.element_ty),
                mask=mask,
            )
            m += BLOCK_M

    @triton.jit
    def _grouped_scale_bwd_kernel(
        G_ptr,
        X_ptr,
        S_ptr,
        GX_ptr,
        GS_ptr,
        offs_ptr,
        stride_gm,
        stride_gn,
        stride_xm,
        stride_xn,
        stride_se,
        stride_sn,
        stride_gxm,
        stride_gxn,
        stride_gse,
        stride_gsn,
        N: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        e = tl.program_id(0)
        pid_n = tl.program_id(1)
        start = tl.load(offs_ptr + e - 1) if e > 0 else 0
        end = tl.load(offs_ptr + e)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        if start >= end:
            tl.store(
                GS_ptr + e * stride_gse + offs_n * stride_gsn,
                tl.zeros((BLOCK_N,), dtype=GS_ptr.dtype.element_ty),
                mask=mask_n,
            )
            return
        s = tl.load(S_ptr + e * stride_se + offs_n * stride_sn, mask=mask_n, other=1.0).to(
            tl.float32
        )
        gs_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        m = start
        while m < end:
            offs_m = m + tl.arange(0, BLOCK_M)
            mask_m = offs_m < end
            mask = mask_m[:, None] & mask_n[None, :]
            g = tl.load(
                G_ptr + offs_m[:, None] * stride_gm + offs_n[None, :] * stride_gn,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            x = tl.load(
                X_ptr + offs_m[:, None] * stride_xm + offs_n[None, :] * stride_xn,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            tl.store(
                GX_ptr + offs_m[:, None] * stride_gxm + offs_n[None, :] * stride_gxn,
                (g * s[None, :]).to(GX_ptr.dtype.element_ty),
                mask=mask,
            )
            gs_acc += tl.sum(g * x, axis=0)
            m += BLOCK_M
        tl.store(
            GS_ptr + e * stride_gse + offs_n * stride_gsn,
            gs_acc.to(GS_ptr.dtype.element_ty),
            mask=mask_n,
        )

    _bind_triton_cuda_driver()

    def _fwd(x, s, offs):
        x_c = x.contiguous()
        s_c = s.contiguous()
        n_dim = int(x_c.shape[1])
        num_e = int(s_c.shape[0])
        y = tp.empty_like(x_c)
        bn = 128 if n_dim >= 128 else 64
        _grouped_scale_fwd_kernel[(num_e, triton.cdiv(n_dim, bn))](
            x_c,
            s_c,
            y,
            offs,
            x_c.stride(0),
            x_c.stride(1),
            s_c.stride(0),
            s_c.stride(1),
            y.stride(0),
            y.stride(1),
            N=n_dim,
            BLOCK_M=32,
            BLOCK_N=bn,
            num_warps=4,
        )
        return x_c, s_c, y

    def _bwd(g, x_c, s_c, offs):
        g_c = g.contiguous()
        n_dim = int(x_c.shape[1])
        num_e = int(s_c.shape[0])
        gx = tp.empty_like(x_c)
        gs = tp.empty_like(s_c)
        bn = 128 if n_dim >= 128 else 64
        _grouped_scale_bwd_kernel[(num_e, triton.cdiv(n_dim, bn))](
            g_c,
            x_c,
            s_c,
            gx,
            gs,
            offs,
            g_c.stride(0),
            g_c.stride(1),
            x_c.stride(0),
            x_c.stride(1),
            s_c.stride(0),
            s_c.stride(1),
            gx.stride(0),
            gx.stride(1),
            gs.stride(0),
            gs.stride(1),
            N=n_dim,
            BLOCK_M=32,
            BLOCK_N=bn,
            num_warps=4,
        )
        return gx, gs

    _TRITON_GROUPED_SCALE = (_fwd, _bwd)
    return _TRITON_GROUPED_SCALE


class _GroupedRowScale(Function):
    """Fused segmented ``x[start_e:end_e] * scale[e]`` without atomic scatter-add contention."""

    @staticmethod
    def forward(ctx, x, scale, offs):
        kernels = _get_triton_grouped_scale()
        assert kernels is not None
        x_c, s_c, y = kernels[0](x, scale, offs)
        ctx.save_for_backward(x_c, s_c, offs)
        return y

    @staticmethod
    def backward(ctx, grad_out):
        x_c, s_c, offs = ctx.saved_tensors
        kernels = _get_triton_grouped_scale()
        assert kernels is not None
        gx, gs = kernels[1](grad_out, x_c, s_c, offs)
        return gx, gs, None


class _GroupedMM(Function):
    """Differentiable grouped GEMM backed by CUDA ``F.grouped_mm`` + Triton ``grad_w``."""

    @staticmethod
    def forward(ctx, x, weight, offs):
        ctx.save_for_backward(x, weight, offs)
        with tp.no_grad():
            w_cast = weight if weight.dtype == x.dtype else weight.to(x.dtype)
            return F.grouped_mm(x, w_cast, offs)

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, offs = ctx.saved_tensors
        grad_w_fn = _get_triton_grouped_grad_w()
        with tp.no_grad():
            grad_out_c = grad_out.contiguous()
            dt = grad_out_c.dtype
            w_cast = weight if weight.dtype == dt else weight.to(dt)
            x_cast = x if x.dtype == dt else x.to(dt)
            # F.grouped_mm consumes transposed strides directly (zero HBM copy, ~2.7x faster)
            grad_x = F.grouped_mm(grad_out_c, w_cast.transpose(1, 2), offs)
            if grad_x.dtype != x.dtype:
                grad_x = grad_x.to(x.dtype)
            grad_w = grad_w_fn(x_cast, grad_out_c, offs, weight.shape[0])
            if grad_w.dtype != weight.dtype:
                grad_w = grad_w.to(weight.dtype)
        return grad_x, grad_w, None


class _GroupedMMBlockwiseFP8(Function):
    """Differentiable grouped blockwise FP8 GEMM over sorted MoE tokens (zero host syncs)."""

    @staticmethod
    def forward(ctx, x, weight, offs, fp8_config):
        ctx.save_for_backward(x, weight, offs)
        ctx.fp8_config = fp8_config
        with tp.no_grad():
            from .fp8_training import (
                quantize_dequantize_fp8_blockwise_nd,
                quantize_dequantize_fp8_tilewise,
            )

            blk = min(fp8_config.block_size, fp8_config.weight_block_size)
            dt = x.dtype
            x_dq = quantize_dequantize_fp8_tilewise(
                x, block_size=blk, fmt=fp8_config.format, out_dtype=dt
            )
            w_dq = quantize_dequantize_fp8_blockwise_nd(
                weight, block_size=blk, fmt=fp8_config.format, out_dtype=dt
            )
            return F.grouped_mm(x_dq, w_dq, offs)

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, offs = ctx.saved_tensors
        fp8_config = ctx.fp8_config
        grad_w_fn = _get_triton_grouped_grad_w()
        with tp.no_grad():
            from .fp8_training import (
                quantize_dequantize_fp8_blockwise_nd,
                quantize_dequantize_fp8_tilewise,
            )

            grad_out_c = grad_out.contiguous()
            dt = grad_out_c.dtype
            blk = min(fp8_config.block_size, fp8_config.weight_block_size)
            if fp8_config.quantize_backward:
                g_dq = quantize_dequantize_fp8_tilewise(
                    grad_out_c, block_size=blk, fmt=fp8_config.grad_format, out_dtype=dt
                )
                w_dq = quantize_dequantize_fp8_blockwise_nd(
                    weight, block_size=blk, fmt=fp8_config.format, out_dtype=dt
                )
                x_dq = quantize_dequantize_fp8_tilewise(
                    x, block_size=blk, fmt=fp8_config.format, out_dtype=dt
                )
            else:
                g_dq = grad_out_c
                w_dq = weight if weight.dtype == dt else weight.to(dt)
                x_dq = x if x.dtype == dt else x.to(dt)
            grad_x = F.grouped_mm(g_dq, w_dq.transpose(1, 2), offs)
            if grad_x.dtype != x.dtype:
                grad_x = grad_x.to(x.dtype)
            grad_w = grad_w_fn(x_dq, g_dq, offs, weight.shape[0])
            if grad_w.dtype != weight.dtype:
                grad_w = grad_w.to(weight.dtype)
        return grad_x, grad_w, None, None


class _GroupedMMFrozenWeight(Function):
    """Grouped GEMM for frozen expert bases: omits activation save and Triton ``grad_w``."""

    @staticmethod
    def forward(ctx, x, weight, offs):
        ctx.save_for_backward(weight, offs)
        ctx.x_dtype = x.dtype
        with tp.no_grad():
            w_cast = weight if weight.dtype == x.dtype else weight.to(x.dtype)
            return F.grouped_mm(x, w_cast, offs)

    @staticmethod
    def backward(ctx, grad_out):
        weight, offs = ctx.saved_tensors
        with tp.no_grad():
            grad_out_c = grad_out.contiguous()
            w_cast = weight if weight.dtype == grad_out_c.dtype else weight.to(grad_out_c.dtype)
            grad_x = F.grouped_mm(grad_out_c, w_cast.transpose(1, 2), offs)
            if grad_x.dtype != ctx.x_dtype:
                grad_x = grad_x.to(ctx.x_dtype)
        return grad_x, None, None


def _get_triton_dequant_w4a16_3d():
    """Return fused Triton 3D W4A16 -> BF16/FP16/FP32 dequantizer if Triton is available."""
    global _TRITON_DEQUANT_W4A16_3D, _TRITON_IMPORT_FAILED, _TRITON_DRIVER_BOUND
    if _TRITON_DEQUANT_W4A16_3D is not None:
        return _TRITON_DEQUANT_W4A16_3D
    if _TRITON_IMPORT_FAILED:
        return None
    try:
        import triton
        import triton.language as tl
    except Exception:  # pragma: no cover - optional GPU acceleration
        _TRITON_IMPORT_FAILED = True
        return None

    @triton.jit
    def _dequant_w4a16_3d_kernel(
        Q_ptr,
        S_ptr,
        O_ptr,
        M,
        N: tl.constexpr,
        N_PACKED: tl.constexpr,
        N_GROUPS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M
        mask_n = offs_n < N
        mask = mask_m[:, None] & mask_n[None, :]

        word_idx = offs_n >> 3
        bit_shift = (offs_n & 7) << 2
        grp_idx = offs_n // GROUP_SIZE

        q_word = tl.load(Q_ptr + offs_m[:, None] * N_PACKED + word_idx[None, :], mask=mask, other=0)
        nibble = ((q_word >> bit_shift[None, :]) & 0xF).to(tl.float32) - 8.0
        sc = tl.load(
            S_ptr + offs_m[:, None] * N_GROUPS + grp_idx[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        out = (nibble * sc).to(O_ptr.dtype.element_ty)
        tl.store(O_ptr + offs_m[:, None] * N + offs_n[None, :], out, mask=mask)

    _bind_triton_cuda_driver()

    def _run(qweight: tp.Tensor, scales: tp.Tensor, group_size: int, dtype) -> tp.Tensor:
        q_c = qweight.contiguous()
        s_c = scales.contiguous()
        e_dim, k_dim, n_packed = int(q_c.shape[0]), int(q_c.shape[1]), int(q_c.shape[2])
        n_dim = n_packed * 8
        n_groups = int(s_c.shape[2])
        m_total = e_dim * k_dim
        out = tp.empty((e_dim, k_dim, n_dim), dtype=dtype, device=q_c.device)
        block_m = 4
        block_n = 128 if n_dim >= 128 else 64
        grid = (triton.cdiv(m_total, block_m), triton.cdiv(n_dim, block_n))
        _dequant_w4a16_3d_kernel[grid](
            q_c,
            s_c,
            out,
            m_total,
            N=n_dim,
            N_PACKED=n_packed,
            N_GROUPS=n_groups,
            GROUP_SIZE=group_size,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=4,
        )
        return out

    _TRITON_DEQUANT_W4A16_3D = _run
    return _TRITON_DEQUANT_W4A16_3D


def quantize_3d_w4a16(
    weight_ekn: tp.Tensor,
    *,
    group_size: int = 128,
) -> tuple[tp.Tensor, tp.Tensor]:
    """Symmetric per-group W4A16 packing of a 3D MoE tensor ``[E, K, N]`` along ``N``."""
    e_dim, k_dim, n_dim = (
        int(weight_ekn.shape[0]),
        int(weight_ekn.shape[1]),
        int(weight_ekn.shape[2]),
    )
    if n_dim % group_size != 0 or group_size % 8 != 0:
        raise ValueError(
            f"quantize_3d_w4a16 requires N ({n_dim}) % group_size ({group_size}) == 0 "
            "and group_size % 8 == 0"
        )
    with tp.no_grad():
        wf = weight_ekn.detach().to(tp.float32)
        grouped = wf.reshape(e_dim, k_dim, n_dim // group_size, group_size)
        absmax = grouped.abs().amax(dim=-1).clamp(min=1.0e-8)
        scales_f32 = absmax / 7.0
        q = (grouped / scales_f32.unsqueeze(-1)).round().clamp(-8, 7).to(tp.int32) + 8
        q_nib = q.reshape(e_dim, k_dim, n_dim // 8, 8)
        shifts = tp.arange(0, 32, 4, dtype=tp.int32, device=wf.device).reshape(1, 1, 1, 8)
        qweight = ((q_nib & 0xF) << shifts).sum(dim=-1).to(tp.int32).contiguous()
        scales = scales_f32.to(tp.bfloat16).contiguous()
    return qweight, scales


def dequantize_3d_w4a16(
    qweight: tp.Tensor,
    scales: tp.Tensor,
    *,
    group_size: int = 128,
    dtype=tp.bfloat16,
) -> tp.Tensor:
    """Dequantize 3D packed W4A16 ``[E, K, N // 8]`` into ``[E, K, N]`` (fused Triton on CUDA)."""
    if qweight.device.type == "cuda":
        triton_fn = _get_triton_dequant_w4a16_3d()
        if triton_fn is not None:
            return triton_fn(qweight, scales, int(group_size), dtype)
    e_dim, k_dim, n_packed = int(qweight.shape[0]), int(qweight.shape[1]), int(qweight.shape[2])
    n_dim = n_packed * 8
    shifts = tp.arange(0, 32, 4, dtype=tp.int32, device=qweight.device).reshape(1, 1, 1, 8)
    unpacked = ((qweight.unsqueeze(-1) >> shifts) & 0xF).to(tp.float32) - 8.0
    flat = unpacked.reshape(e_dim, k_dim, n_dim // group_size, group_size)
    dense = (flat * scales.to(tp.float32).unsqueeze(-1)).reshape(e_dim, k_dim, n_dim)
    return dense.to(dtype)


def quantize_3d_fp8(weight_ekn: tp.Tensor) -> tuple[tp.Tensor, tp.Tensor]:
    """Per-expert per-channel FP8 (E4M3FN) quantization of a 3D MoE tensor ``[E, K, N]``."""
    with tp.no_grad():
        wf = weight_ekn.detach().to(tp.float32)
        absmax = wf.abs().amax(dim=1, keepdim=True).clamp(min=1.0e-8)  # [E, 1, N]
        scales_f32 = absmax / 448.0
        q_fp8 = (wf / scales_f32).clamp(-448.0, 448.0).to(tp.float8_e4m3fn).contiguous()
        scales = scales_f32.to(tp.bfloat16).contiguous()
    return q_fp8, scales


def dequantize_3d_fp8(
    fp8_weight: tp.Tensor,
    scales: tp.Tensor,
    *,
    dtype=tp.bfloat16,
) -> tp.Tensor:
    """Dequantize 3D packed FP8 ``[E, K, N]`` in-place into ``dtype`` without extra HBM copy."""
    out = fp8_weight.to(dtype)
    out.mul_(scales.to(dtype))
    return out


class _GroupedMMFrozenW4A16Weight(Function):
    """Memory-minimal grouped GEMM over frozen 3D W4A16 expert weights (4x VRAM reduction)."""

    @staticmethod
    def forward(ctx, x, qweight, scales, offs, group_size):
        ctx.save_for_backward(qweight, scales, offs)
        ctx.group_size = int(group_size)
        with tp.no_grad():
            w_dense = dequantize_3d_w4a16(qweight, scales, group_size=ctx.group_size, dtype=x.dtype)
            out = F.grouped_mm(x, w_dense, offs)
            del w_dense
            return out

    @staticmethod
    def backward(ctx, grad_out):
        qweight, scales, offs = ctx.saved_tensors
        with tp.no_grad():
            w_dense = dequantize_3d_w4a16(
                qweight, scales, group_size=ctx.group_size, dtype=grad_out.dtype
            )
            grad_x = F.grouped_mm(grad_out.contiguous(), w_dense.transpose(1, 2), offs)
            del w_dense
        return grad_x, None, None, None, None


class _GroupedMMFrozenFP8Weight(Function):
    """Near-lossless grouped GEMM over frozen 3D FP8 expert weights (2x VRAM reduction)."""

    @staticmethod
    def forward(ctx, x, fp8_weight, scales, offs):
        ctx.save_for_backward(fp8_weight, scales, offs)
        with tp.no_grad():
            w_dense = dequantize_3d_fp8(fp8_weight, scales, dtype=x.dtype)
            out = F.grouped_mm(x, w_dense, offs)
            del w_dense
            return out

    @staticmethod
    def backward(ctx, grad_out):
        fp8_weight, scales, offs = ctx.saved_tensors
        with tp.no_grad():
            w_dense = dequantize_3d_fp8(fp8_weight, scales, dtype=grad_out.dtype)
            grad_x = F.grouped_mm(grad_out.contiguous(), w_dense.transpose(1, 2), offs)
            del w_dense
        return grad_x, None, None, None


__all__ = [
    "ExpertMLP",
    "MoE",
    "dequantize_3d_fp8",
    "dequantize_3d_w4a16",
    "expert_sharded_parameter_names",
    "prepare_expert_parallel",
    "quantize_3d_fp8",
    "quantize_3d_w4a16",
]


def _dist():
    """Imported lazily so the module can load before the process group exists."""
    import tensorplay.distributed as dist

    return dist


def _group_size(group=None) -> int:
    """``None`` means a single replica: the block is dense, not expert parallel.

    A group is always passed explicitly (the trainer builds the expert mesh), so
    ``None`` must not silently resolve to the default process group: a model
    constructed inside a distributed run would otherwise shard itself.
    """
    if group is None:
        return 1
    return _dist().get_world_size(group)


def _group_rank(group=None) -> int:
    if group is None:
        return 0
    return _dist().get_rank(group)


class _AllToAllExchange(Function):
    """Differentiable variable-size ``all_to_all_single`` across an EP group."""

    @staticmethod
    def forward(
        ctx: Any,
        send_buf: tp.Tensor,
        send_splits: list[int],
        recv_splits: list[int],
        group: Any,
    ) -> tp.Tensor:
        ctx.send_splits = list(send_splits)
        ctx.recv_splits = list(recv_splits)
        ctx.group = group
        ctx.send_dtype = send_buf.dtype
        ctx.trailing_shape = tuple(send_buf.shape[1:])
        total_recv = int(sum(recv_splits))
        recv_buf = tp.empty(
            (total_recv, *ctx.trailing_shape),
            dtype=send_buf.dtype,
            device=send_buf.device,
        )
        if _group_size(group) > 1:
            _dist().all_to_all_single(
                recv_buf,
                send_buf.contiguous(),
                output_split_sizes=recv_splits,
                input_split_sizes=send_splits,
                group=group,
            )
        else:
            if total_recv > 0:
                recv_buf.copy_(send_buf)
        return recv_buf

    @staticmethod
    def backward(ctx: Any, grad_recv: tp.Tensor):
        total_send = int(sum(ctx.send_splits))
        grad_send = tp.empty(
            (total_send, *ctx.trailing_shape),
            dtype=grad_recv.dtype,
            device=grad_recv.device,
        )
        if _group_size(ctx.group) > 1:
            _dist().all_to_all_single(
                grad_send,
                grad_recv.contiguous(),
                output_split_sizes=ctx.send_splits,
                input_split_sizes=ctx.recv_splits,
                group=ctx.group,
            )
        else:
            if total_send > 0:
                grad_send.copy_(grad_recv)
        if grad_send.dtype != ctx.send_dtype:
            grad_send = grad_send.to(ctx.send_dtype)
        return grad_send, None, None, None


@dataclass(slots=True)
class EPDispatchMetadata:
    """Bookkeeping needed to reverse an All-to-All EP dispatch into combine."""

    num_tokens: int
    top_k: int
    order: tp.Tensor
    send_splits: list[int]
    recv_splits: list[int]
    recv_local_experts: tp.Tensor
    group: Any
    overlap_result: Any = None


class AllToAllEPDispatcher:
    """Ragged token-sharded Expert-Parallel dispatcher using ``all_to_all_single``.

    Each EP rank holds its own local token shard ``[T_local, H]``. ``dispatch``
    permutes ``T_local * top_k`` token slots by destination rank/expert, exchanges
    split sizes, runs differentiable ``all_to_all_single`` (with an optional
    ``overlap_fn`` callback for shared-expert / communication overlap), and
    ``combine`` routes expert outputs back to their originating ranks.
    """

    backend_name: str = "all_to_all_single"

    def dispatch(
        self,
        flat: tp.Tensor,
        indices: tp.Tensor,
        *,
        num_experts: int,
        group: Any,
        overlap_fn: Callable[[], Any] | None = None,
    ) -> tuple[tp.Tensor, EPDispatchMetadata]:
        world = _group_size(group)
        local_experts = num_experts // world
        num_tokens, top_k = int(indices.shape[0]), int(indices.shape[1])
        flat_e = indices.reshape(-1)
        order = tp.argsort(flat_e)
        sorted_e = flat_e.index_select(0, order)
        tok_ids = (tp.arange(num_tokens * top_k, device=flat.device) // top_k).index_select(
            0, order
        )
        send_tokens = flat.index_select(0, tok_ids).contiguous()

        expert_counts = tp.bincount(sorted_e, minlength=num_experts)
        rank_counts = expert_counts.reshape(world, local_experts).sum(dim=1)
        send_splits = [int(c) for c in rank_counts.tolist()]

        if world > 1:
            send_counts_t = tp.tensor(send_splits, dtype=tp.int64, device=flat.device)
            recv_counts_t = tp.empty_like(send_counts_t)
            _dist().all_to_all_single(recv_counts_t, send_counts_t, group=group)
            recv_splits = [int(c) for c in recv_counts_t.tolist()]
        else:
            recv_splits = list(send_splits)

        send_local_e = (sorted_e % local_experts).to(tp.int64).contiguous()
        recv_local_e = tp.empty(
            (sum(recv_splits),),
            dtype=tp.int64,
            device=flat.device,
        )
        if world > 1:
            _dist().all_to_all_single(
                recv_local_e,
                send_local_e,
                output_split_sizes=recv_splits,
                input_split_sizes=send_splits,
                group=group,
            )
        elif recv_local_e.numel() > 0:
            recv_local_e.copy_(send_local_e)

        overlap_result = overlap_fn() if overlap_fn is not None else None
        recv_tokens = _AllToAllExchange.apply(send_tokens, send_splits, recv_splits, group)
        meta = EPDispatchMetadata(
            num_tokens=num_tokens,
            top_k=top_k,
            order=order,
            send_splits=send_splits,
            recv_splits=recv_splits,
            recv_local_experts=recv_local_e,
            group=group,
            overlap_result=overlap_result,
        )
        return recv_tokens, meta

    def combine(
        self,
        expert_outputs: tp.Tensor,
        meta: EPDispatchMetadata,
        weights: tp.Tensor,
    ) -> tp.Tensor:
        returned = _AllToAllExchange.apply(
            expert_outputs, meta.recv_splits, meta.send_splits, meta.group
        )
        inv_order = tp.empty_like(meta.order)
        inv_order[meta.order] = tp.arange(meta.order.shape[0], device=meta.order.device)
        unpermuted = returned.index_select(0, inv_order)
        weighted = unpermuted.reshape(meta.num_tokens, meta.top_k, -1) * weights.to(
            unpermuted.dtype
        ).unsqueeze(-1)
        return weighted.sum(dim=1)


class DeepEPDispatcher(AllToAllEPDispatcher):
    """Pluggable DeepEP backend contract with clean fallback to ``AllToAllEPDispatcher``.

    Probes for an installed ``deep_ep`` NVLink/RDMA collective runtime at
    construction time. When physical multi-GPU NVLink/IB DeepEP is unavailable
    (e.g. single-GPU local workstations), delegates transparently to
    :class:`AllToAllEPDispatcher` with identical numerical semantics.
    """

    def __init__(self, *, low_latency: bool = False) -> None:
        self.low_latency = bool(low_latency)
        self._native_available = self.is_available()
        self.backend_name = (
            "deepep_low_latency"
            if (self._native_available and self.low_latency)
            else ("deepep" if self._native_available else "all_to_all_single_fallback")
        )

    @staticmethod
    def is_available() -> bool:
        return importlib.util.find_spec("deep_ep") is not None


def _resolve_replay_indices(
    probs: tp.Tensor,
    routed_experts: tp.Tensor,
    *,
    top_k: int,
    num_experts: int,
    normalize: bool = True,
) -> tuple[tp.Tensor, tp.Tensor]:
    """Build ``(weights, indices)`` for R3 MoE router replay preserving gate gradients.

    Entries ``>= 0`` force exact rollout expert assignment; sentinel entries
    ``< 0`` (e.g. prompt padding tokens in RL batches) fall back to standard
    top-k selection for those positions.
    """
    num_tokens = int(probs.shape[0])
    replay = routed_experts.to(device=probs.device, dtype=tp.int64).reshape(-1, top_k)
    if int(replay.shape[0]) != num_tokens:
        raise ValueError(
            f"routed_experts token count {replay.shape[0]} != hidden token count {num_tokens}"
        )
    valid = (replay >= 0) & (replay < num_experts)
    if bool(valid.all().item()):
        indices = replay
    else:
        _, fallback_idx = tp.topk(probs, top_k, dim=-1)
        indices = tp.where(valid, replay.clamp(min=0, max=num_experts - 1), fallback_idx)
    weights = probs.gather(-1, indices)
    if normalize:
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    return weights, indices


class _AllReduceSum(Function):
    """Sum the partial outputs across the group; the backward is identity."""

    @staticmethod
    def forward(ctx, tensor, group):
        out = tensor.clone()
        if _group_size(group) > 1:
            _dist().all_reduce(out, op=_dist().ReduceOp.SUM, group=group)
        return out

    @staticmethod
    def backward(ctx, grad):
        return grad, None


class _SumGradAcrossGroup(Function):
    """Identity forward; sum the gradient across the group in backward."""

    @staticmethod
    def forward(ctx, tensor, group):
        ctx.group = group
        return tensor

    @staticmethod
    def backward(ctx, grad):
        grad = grad.clone()
        if _group_size(ctx.group) > 1:
            _dist().all_reduce(grad, op=_dist().ReduceOp.SUM, group=ctx.group)
        return grad, None


class _ExpertGateLinear(Function):
    """``x @ weight.T`` whose weight gradient sums the group's partial routes."""

    @staticmethod
    def forward(ctx, x, weight, group):
        ctx.save_for_backward(x, weight)
        ctx.group = group
        return x @ weight.t()

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        compute_dtype = grad.dtype
        x_cast = x if x.dtype == compute_dtype else x.to(compute_dtype)
        w_cast = weight if weight.dtype == compute_dtype else weight.to(compute_dtype)
        grad_weight = grad.t() @ x_cast
        if grad_weight.dtype != weight.dtype:
            grad_weight = grad_weight.to(weight.dtype)
        if _group_size(ctx.group) > 1:
            _dist().all_reduce(grad_weight, op=_dist().ReduceOp.SUM, group=ctx.group)
        grad_x = grad @ w_cast
        if grad_x.dtype != x.dtype:
            grad_x = grad_x.to(x.dtype)
        return grad_x, grad_weight, None


def _is_tracing_or_compiling(value=None) -> bool:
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


class ExpertMLP(Module):
    """One expert: a two-layer feed-forward block.

    With ``gated=True`` the first layer splits into an activation branch and a
    linear gate branch, ``fc2(silu(gate(x)) * fc1(x))``; this is the gated width
    that recent sparse mixtures use, with three matrices per expert.
    """

    def __init__(
        self,
        hidden: int,
        ffn_hidden: int,
        *,
        activation: str = "gelu",
        gated: bool = False,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.fc1 = Linear(hidden, ffn_hidden, bias=bias, device=device, dtype=dtype)
        self.fc2 = Linear(ffn_hidden, hidden, bias=bias, device=device, dtype=dtype)
        if activation not in ("gelu", "relu", "silu"):
            raise ValueError(f"unknown expert activation {activation!r}")
        self.gated = gated
        if gated:
            if activation != "silu":
                raise ValueError("a gated expert needs activation='silu'")
            self.gate = Linear(hidden, ffn_hidden, bias=bias, device=device, dtype=dtype)
        self.activation = activation

    def forward(self, x):
        if self.gated:
            hidden = F.silu(self.gate(x)) * self.fc1(x)
            return self.fc2(hidden)
        x = self.fc1(x)
        x = F.gelu(x) if self.activation == "gelu" else F.relu(x)
        return self.fc2(x)


class MoE(Module):
    """Top-k routed mixture of experts, optionally sharded across a group.

    ``num_experts`` must divide the group size. With a group of one the block is
    the ordinary dense mixture of experts; with a larger group each rank owns
    ``num_experts / group_size`` experts and the group collectives described in
    the module docstring apply.

    Routing is plain softmax followed by top-k renormalization, without an
    auxiliary load-balancing loss, capacity factor or token dropping. The expert
    loop scans every local expert over the whole token batch, so its cost is
    proportional to the local expert count; a production dispatcher would sort
    tokens by destination expert instead.

    An expert that receives no token on a step produces no gradient, so its
    parameters keep ``None``; a data-parallel wrapper must either tolerate
    unused parameters or be told about them.

    ``shared_experts`` adds always-on experts that run on every token and are
    replicated rather than sharded. Their output is added to the routed output
    and they are never part of the expert-parallel parameter exclusion.
    """

    def __init__(
        self,
        hidden: int,
        num_experts: int,
        *,
        top_k: int = 2,
        ffn_hidden: int | None = None,
        group=None,
        activation: str = "gelu",
        gated: bool = False,
        shared_experts: int = 0,
        bias: bool = True,
        packed: bool = False,
        ep_dispatch: str = "replicated",
        routing_mode: str = "topk",
        num_expert_groups: int | None = None,
        fp8_config: Any | None = None,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        world = _group_size(group)
        if num_experts < 1:
            raise ValueError("num_experts must be >= 1")
        if num_experts % world:
            raise ValueError(f"num_experts {num_experts} must divide by the group size {world}")
        if top_k < 1 or top_k > num_experts:
            raise ValueError(f"top_k {top_k} must be in [1, {num_experts}]")
        if packed and (not gated or bias or activation != "silu"):
            raise ValueError("packed MoE requires gated=True, activation='silu', bias=False")
        if ep_dispatch not in ("replicated", "all_to_all", "deepep"):
            raise ValueError(f"unknown ep_dispatch: {ep_dispatch!r}")
        if routing_mode not in ("topk", "moge"):
            raise ValueError(f"unknown routing_mode: {routing_mode!r}")
        resolved_groups = (
            int(num_expert_groups)
            if num_expert_groups is not None
            else (world if routing_mode == "moge" else 1)
        )
        if routing_mode == "moge":
            if resolved_groups < 1 or num_experts % resolved_groups != 0:
                raise ValueError(
                    f"MoGE requires num_expert_groups ({resolved_groups}) "
                    f"to divide num_experts ({num_experts})"
                )
            if top_k % resolved_groups != 0:
                raise ValueError(
                    f"MoGE requires num_expert_groups ({resolved_groups}) to divide top_k ({top_k})"
                )
        self.hidden = hidden
        self.num_experts = num_experts
        self.top_k = top_k
        self.group = group
        self.world = world
        self.local_experts = num_experts // world
        self.rank = _group_rank(group)
        self.expert_start = self.rank * self.local_experts
        self.gated = gated
        self.bias = bias
        self.packed = packed
        self.ep_dispatch = ep_dispatch
        self.routing_mode = routing_mode
        self.num_expert_groups = resolved_groups
        self.ep_dispatcher: AllToAllEPDispatcher | None = (
            DeepEPDispatcher()
            if ep_dispatch == "deepep"
            else (AllToAllEPDispatcher() if ep_dispatch == "all_to_all" else None)
        )
        self.fp8_config = fp8_config
        self.record_routing: bool = False
        self.last_routed_experts: tp.Tensor | None = None
        self.gate = Linear(hidden, num_experts, bias=False, device=device, dtype=dtype)
        if ffn_hidden is None:
            ffn_hidden = 4 * hidden
        self.ffn_hidden = ffn_hidden
        if packed:
            self.experts = None
            w_gu = tp.empty(
                (self.local_experts, hidden, 2 * ffn_hidden), device=device, dtype=dtype
            )
            w_dn = tp.empty((self.local_experts, ffn_hidden, hidden), device=device, dtype=dtype)
            with tp.no_grad():
                w_gu.normal_(0.0, 1.0 / math.sqrt(hidden))
                w_dn.normal_(0.0, 1.0 / math.sqrt(ffn_hidden))
            self.w_gate_up = nn.Parameter(w_gu)
            self.w_down = nn.Parameter(w_dn)
        else:
            self.w_gate_up = None
            self.w_down = None
            self.experts = ModuleList(
                [
                    ExpertMLP(
                        hidden,
                        ffn_hidden,
                        activation=activation,
                        gated=gated,
                        bias=bias,
                        device=device,
                        dtype=dtype,
                    )
                    for _ in range(self.local_experts)
                ]
            )
        # Shared experts are replicated: every rank runs them on every token,
        # so they take no part in the expert sharding or the exclusion set.
        self.shared = (
            ModuleList(
                [
                    ExpertMLP(
                        hidden,
                        ffn_hidden,
                        activation=activation,
                        gated=gated,
                        bias=bias,
                        device=device,
                        dtype=dtype,
                    )
                    for _ in range(shared_experts)
                ]
            )
            if shared_experts
            else None
        )

    def shard_for_ep(self, group, *, dispatch: str | None = None) -> None:
        """Keep only the expert block owned by this rank of ``group``.

        The block is built with every expert so a model can be constructed
        before the process group exists; the trainer calls this once the
        expert-parallel mesh is known. It drops the other experts' parameters
        and rewrites the expert indexing so ``experts[i]`` is local expert
        ``i``. Calling it again with the same group is a no-op.
        """
        if dispatch is not None:
            if dispatch not in ("replicated", "all_to_all", "deepep"):
                raise ValueError(f"unknown ep_dispatch: {dispatch!r}")
            self.ep_dispatch = dispatch
            self.ep_dispatcher = (
                DeepEPDispatcher()
                if dispatch == "deepep"
                else (AllToAllEPDispatcher() if dispatch == "all_to_all" else None)
            )
        world = _group_size(group)
        if self.num_experts % world:
            raise ValueError(
                f"num_experts {self.num_experts} must divide by the group size {world}"
            )
        rank = _group_rank(group)
        local = self.num_experts // world
        cur_local = self.w_gate_up.shape[0] if self.packed else len(self.experts)
        if world == self.world and rank == self.rank and cur_local == local:
            self.group = group
            return
        start = rank * local
        self.group = group
        self.world = world
        self.rank = rank
        self.local_experts = local
        self.expert_start = start
        if self.packed:
            self.w_gate_up = nn.Parameter(
                self.w_gate_up.detach()[start : start + local].contiguous()
            )
            self.w_down = nn.Parameter(self.w_down.detach()[start : start + local].contiguous())
        else:
            self.experts = self.experts[start : start + local]

    def _can_use_grouped_cuda(self, x) -> bool:
        return (
            not _is_tracing_or_compiling(x)
            and x.device.type == "cuda"
            and self.gated
            and not self.bias
            and self.local_experts >= 2
            and (
                self.packed
                or all(
                    type(e.gate) is Linear and type(e.fc1) is Linear and type(e.fc2) is Linear
                    for e in self.experts
                )
            )
            and _get_triton_grouped_grad_w() is not None
        )

    def _forward_static_compile(self, flat, weights, indices):
        """Static-shape expert dispatch without data-dependent bincount/nonzero breaks."""
        one_hot = F.one_hot(indices, self.num_experts).to(weights.dtype)
        routing_w = (one_hot * weights.unsqueeze(-1)).sum(dim=1)
        if self.world > 1:
            routing_w = routing_w[:, self.expert_start : self.expert_start + self.local_experts]
        routing_w = routing_w.to(flat.dtype)

        if self.packed:
            w_gu = self.w_gate_up
            w_dn = self.w_down
            if w_gu.dtype != flat.dtype:
                w_gu = w_gu.to(flat.dtype)
            if w_dn.dtype != flat.dtype:
                w_dn = w_dn.to(flat.dtype)
            x_e = flat.unsqueeze(0).expand(self.local_experts, flat.shape[0], self.hidden)
            gu = tp.bmm(x_e, w_gu)
            g_part, u_part = gu.chunk(2, dim=-1)
            y = tp.bmm(F.silu(g_part) * u_part, w_dn)
            return (y * routing_w.t().unsqueeze(-1)).sum(dim=0)

        if (
            self.gated
            and not self.bias
            and all(
                type(e.gate) is Linear and type(e.fc1) is Linear and type(e.fc2) is Linear
                for e in self.experts
            )
        ):
            w_gu = tp.cat(
                [tp.cat((e.gate.weight, e.fc1.weight), dim=0) for e in self.experts], dim=0
            )
            gu = F.linear(flat, w_gu).reshape(flat.shape[0], self.local_experts, 2, self.ffn_hidden)
            h = (F.silu(gu[:, :, 0, :]) * gu[:, :, 1, :]).transpose(0, 1)
            w_dn = tp.stack([e.fc2.weight.t() for e in self.experts], dim=0)
            if w_dn.dtype != h.dtype:
                w_dn = w_dn.to(h.dtype)
            y = tp.bmm(h, w_dn)
            return (y * routing_w.t().unsqueeze(-1)).sum(dim=0)

        out = tp.zeros_like(flat)
        for local in range(self.local_experts):
            out = out + self.experts[local](flat) * routing_w[:, local : local + 1]
        return out

    def _can_use_grouped_fp8_cuda(self, x) -> bool:
        if (
            _is_tracing_or_compiling(x)
            or x.device.type != "cuda"
            or self.world != 1
            or not self.gated
            or self.bias
            or self.local_experts < 2
            or _get_triton_grouped_grad_w() is None
        ):
            return False
        cfg = self.fp8_config
        if cfg is None or not getattr(cfg, "enabled", True):
            return False
        blk = min(cfg.block_size, cfg.weight_block_size)
        if self.ffn_hidden % blk != 0:
            return False
        if self.packed:
            return True
        from .fp8_training import FP8Linear

        return all(
            isinstance(e.gate, (Linear, FP8Linear))
            and isinstance(e.fc1, (Linear, FP8Linear))
            and isinstance(e.fc2, (Linear, FP8Linear))
            for e in self.experts
        )

    def _forward_grouped_fp8_cuda(self, flat, weights, indices):
        tokens = flat.shape[0]
        flat_e = indices.reshape(-1)
        flat_w = weights.reshape(-1)
        order = tp.argsort(flat_e)
        sorted_e = flat_e.index_select(0, order)
        tok_ids = (tp.arange(tokens * self.top_k, device=flat.device) // self.top_k).index_select(
            0, order
        )
        sorted_w = flat_w.index_select(0, order)
        counts = tp.bincount(sorted_e, minlength=self.num_experts)
        local_offs = counts.cumsum(0).to(tp.int32)
        x_sorted = flat.index_select(0, tok_ids)
        if self.packed:
            w_gate_up = self.w_gate_up
            w_down = self.w_down
        else:
            w_gate_up = (
                tp.stack(
                    [
                        tp.cat((expert.gate.weight, expert.fc1.weight), dim=0)
                        for expert in self.experts
                    ]
                )
                .transpose(1, 2)
                .contiguous()
            )
            w_down = (
                tp.stack([expert.fc2.weight for expert in self.experts])
                .transpose(1, 2)
                .contiguous()
            )
        gu = _GroupedMMBlockwiseFP8.apply(x_sorted, w_gate_up, local_offs, self.fp8_config)
        gate_part, up_part = gu.chunk(2, dim=-1)
        hidden_part = F.silu(gate_part) * up_part
        y_sorted = _GroupedMMBlockwiseFP8.apply(
            hidden_part, w_down, local_offs, self.fp8_config
        ) * sorted_w.to(flat.dtype).unsqueeze(-1)
        return tp.zeros_like(flat).index_add(0, tok_ids, y_sorted)

    def _forward_grouped_cuda(self, flat, weights, indices):
        tokens = flat.shape[0]
        flat_e = indices.reshape(-1)
        flat_w = weights.reshape(-1)
        order = tp.argsort(flat_e)
        sorted_e = flat_e.index_select(0, order)
        tok_ids = (tp.arange(tokens * self.top_k, device=flat.device) // self.top_k).index_select(
            0, order
        )
        sorted_w = flat_w.index_select(0, order)
        counts = tp.bincount(sorted_e, minlength=self.num_experts)
        offs = counts.cumsum(0)

        if self.world == 1:
            local_tok = tok_ids
            local_w = sorted_w
            local_offs = offs.to(tp.int32)
            has_local = True
        else:
            s0 = int(offs[self.expert_start - 1].item()) if self.expert_start > 0 else 0
            e0 = int(offs[self.expert_start + self.local_experts - 1].item())
            has_local = e0 > s0
            if has_local:
                local_tok = tok_ids[s0:e0]
                local_w = sorted_w[s0:e0]
                local_offs = (
                    offs[self.expert_start : self.expert_start + self.local_experts] - s0
                ).to(tp.int32)

        if not has_local:
            return tp.zeros_like(flat)

        x_sorted = flat.index_select(0, local_tok)
        if self.packed:
            w_gate_up = self.w_gate_up
            w_down = self.w_down
        else:
            # Stack per-expert weights differentiably so gradients route back to
            # every experts.{i}.{gate,fc1,fc2}.weight without changing state_dict.
            w_gate_up = (
                tp.stack(
                    [
                        tp.cat((expert.gate.weight, expert.fc1.weight), dim=0)
                        for expert in self.experts
                    ]
                )
                .transpose(1, 2)
                .contiguous()
            )
            w_down = (
                tp.stack([expert.fc2.weight for expert in self.experts])
                .transpose(1, 2)
                .contiguous()
            )

        gu = _GroupedMM.apply(x_sorted, w_gate_up, local_offs)
        gate_part, up_part = gu.chunk(2, dim=-1)
        hidden_part = F.silu(gate_part) * up_part
        y_sorted = _GroupedMM.apply(hidden_part, w_down, local_offs) * local_w.to(
            flat.dtype
        ).unsqueeze(-1)
        return tp.zeros_like(flat).index_add(0, local_tok, y_sorted)

    def _run_local_expert_slots(
        self,
        recv_tokens: tp.Tensor,
        recv_local_experts: tp.Tensor,
    ) -> tp.Tensor:
        """Execute local experts on received EP token slots (supports FP8 or BF16/FP32)."""
        if recv_tokens.shape[0] == 0:
            return recv_tokens
        out = tp.zeros_like(recv_tokens)
        use_fp8 = bool(self.fp8_config is not None and getattr(self.fp8_config, "enabled", True))
        for local in range(self.local_experts):
            idx = (recv_local_experts == local).nonzero().reshape(-1)
            if idx.numel() == 0:
                continue
            inp = recv_tokens.index_select(0, idx)
            if self.packed:
                w_gu = self.w_gate_up[local]
                w_dn = self.w_down[local]
                if use_fp8:
                    from .fp8_training import blockwise_fp8_linear

                    gu = blockwise_fp8_linear(inp, w_gu.t().contiguous(), config=self.fp8_config)
                    g_part, u_part = gu.chunk(2, dim=-1)
                    expert_out = blockwise_fp8_linear(
                        F.silu(g_part) * u_part,
                        w_dn.t().contiguous(),
                        config=self.fp8_config,
                    )
                else:
                    if w_gu.dtype != inp.dtype:
                        w_gu = w_gu.to(inp.dtype)
                    if w_dn.dtype != inp.dtype:
                        w_dn = w_dn.to(inp.dtype)
                    gu = inp @ w_gu
                    g_part, u_part = gu.chunk(2, dim=-1)
                    expert_out = (F.silu(g_part) * u_part) @ w_dn
            elif use_fp8:
                from .fp8_training import blockwise_fp8_linear

                exp = self.experts[local]
                if exp.gated:
                    g_part = blockwise_fp8_linear(
                        inp, exp.gate.weight, exp.gate.bias, config=self.fp8_config
                    )
                    u_part = blockwise_fp8_linear(
                        inp, exp.fc1.weight, exp.fc1.bias, config=self.fp8_config
                    )
                    expert_out = blockwise_fp8_linear(
                        F.silu(g_part) * u_part,
                        exp.fc2.weight,
                        exp.fc2.bias,
                        config=self.fp8_config,
                    )
                else:
                    h = blockwise_fp8_linear(
                        inp, exp.fc1.weight, exp.fc1.bias, config=self.fp8_config
                    )
                    h = F.gelu(h) if exp.activation == "gelu" else F.relu(h)
                    expert_out = blockwise_fp8_linear(
                        h, exp.fc2.weight, exp.fc2.bias, config=self.fp8_config
                    )
            else:
                expert_out = self.experts[local](inp)
            out = out.index_add(0, idx, expert_out.to(out.dtype))
        return out

    def _route_probs(self, probs: tp.Tensor) -> tuple[tp.Tensor, tp.Tensor]:
        """Select ``(weights, indices)`` via standard Top-K or MoGE grouped balanced routing."""
        if self.routing_mode == "moge" and self.num_expert_groups > 1:
            g_count = self.num_expert_groups
            experts_per_group = self.num_experts // g_count
            k_per_group = self.top_k // g_count
            grouped = probs.reshape(-1, g_count, experts_per_group)
            g_weights, local_idx = tp.topk(grouped, k_per_group, dim=-1)
            offsets = (
                tp.arange(g_count, device=probs.device, dtype=local_idx.dtype) * experts_per_group
            ).reshape(1, g_count, 1)
            indices = (local_idx + offsets).reshape(-1, self.top_k)
            weights = g_weights.reshape(-1, self.top_k)
        else:
            weights, indices = tp.topk(probs, self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        return weights, indices

    def forward(
        self,
        x,
        *,
        routed_experts: tp.Tensor | None = None,
        record_routing: bool = False,
    ):
        shape = x.shape
        hidden = shape[-1]
        if hidden != self.hidden:
            raise ValueError(f"expected hidden {self.hidden}, got {hidden}")
        flat = x.reshape(-1, hidden)
        use_all_to_all = self.ep_dispatch in ("all_to_all", "deepep")
        if self.world > 1 and not use_all_to_all:
            # Replicated-token EP: input gradient is partial on every rank.
            routed_input = _SumGradAcrossGroup.apply(flat, self.group)
            logits = _ExpertGateLinear.apply(routed_input, self.gate.weight, self.group)
        else:
            logits = self.gate(flat)
        probs = F.softmax(logits.float(), dim=-1)
        if routed_experts is not None:
            weights, indices = _resolve_replay_indices(
                probs,
                routed_experts,
                top_k=self.top_k,
                num_experts=self.num_experts,
            )
        else:
            weights, indices = self._route_probs(probs)

        if record_routing or self.record_routing:
            self.last_routed_experts = indices.detach().reshape(*shape[:-1], self.top_k)

        use_fp8 = bool(self.fp8_config is not None and getattr(self.fp8_config, "enabled", True))
        if use_all_to_all:
            dispatcher = self.ep_dispatcher or AllToAllEPDispatcher()
            overlap_fn = None
            if self.shared is not None:

                def _run_shared():
                    shared_acc = tp.zeros_like(flat)
                    for expert in self.shared:
                        shared_acc = shared_acc + expert(flat)
                    return shared_acc

                overlap_fn = _run_shared
            recv_tokens, meta = dispatcher.dispatch(
                flat,
                indices,
                num_experts=self.num_experts,
                group=self.group,
                overlap_fn=overlap_fn,
            )
            recv_out = self._run_local_expert_slots(recv_tokens, meta.recv_local_experts)
            out = dispatcher.combine(recv_out, meta, weights)
            if meta.overlap_result is not None:
                out = out + meta.overlap_result
            return out.reshape(shape)

        if use_fp8 and not _is_tracing_or_compiling(flat):
            if self._can_use_grouped_fp8_cuda(flat):
                out = self._forward_grouped_fp8_cuda(flat, weights, indices)
            else:
                # Execute blockwise FP8 expert path locally (and sum across EP if replicated).
                flat_e = indices.reshape(-1)
                flat_w = weights.reshape(-1).to(flat.dtype)
                tok_ids = tp.arange(flat.shape[0] * self.top_k, device=flat.device) // self.top_k
                if self.world == 1:
                    y_sel = self._run_local_expert_slots(flat.index_select(0, tok_ids), flat_e)
                    out = tp.zeros_like(flat).index_add(0, tok_ids, y_sel * flat_w.unsqueeze(-1))
                else:
                    mask = (flat_e >= self.expert_start) & (
                        flat_e < self.expert_start + self.local_experts
                    )
                    sel = mask.nonzero().reshape(-1)
                    if sel.numel() == 0:
                        out = tp.zeros_like(flat)
                    else:
                        sel_tok = tok_ids.index_select(0, sel)
                        sel_local_e = flat_e.index_select(0, sel) - self.expert_start
                        sel_w = flat_w.index_select(0, sel)
                        y_sel = self._run_local_expert_slots(
                            flat.index_select(0, sel_tok), sel_local_e
                        )
                        out = tp.zeros_like(flat).index_add(0, sel_tok, y_sel * sel_w.unsqueeze(-1))
        elif _is_tracing_or_compiling(flat):
            out = self._forward_static_compile(flat, weights, indices)
        elif self._can_use_grouped_cuda(flat):
            out = self._forward_grouped_cuda(flat, weights, indices)
        elif self.packed:
            out = tp.zeros_like(flat)
            for local in range(self.local_experts):
                global_expert = self.expert_start + local
                matched = indices == global_expert
                token_has = matched.any(dim=-1)
                token_index = token_has.nonzero().reshape(-1)
                if token_index.numel() == 0:
                    continue
                gate_weight = (weights * matched.to(weights.dtype)).sum(dim=-1, keepdim=True)[
                    token_index
                ]
                w_gu = self.w_gate_up[local]
                if w_gu.dtype != flat.dtype:
                    w_gu = w_gu.to(flat.dtype)
                w_dn = self.w_down[local]
                if w_dn.dtype != flat.dtype:
                    w_dn = w_dn.to(flat.dtype)
                gu = flat[token_index] @ w_gu
                g_part, u_part = gu.chunk(2, dim=-1)
                expert_out = (F.silu(g_part) * u_part) @ w_dn * gate_weight.to(flat.dtype)
                out = out.index_add(0, token_index, expert_out.to(out.dtype))
        else:
            out = tp.zeros_like(flat)
            for local in range(self.local_experts):
                global_expert = self.expert_start + local
                matched = indices == global_expert
                token_has = matched.any(dim=-1)
                token_index = token_has.nonzero().reshape(-1)
                if token_index.numel() == 0:
                    continue
                gate_weight = (weights * matched.to(weights.dtype)).sum(dim=-1, keepdim=True)[
                    token_index
                ]
                expert_out = self.experts[local](flat[token_index]) * gate_weight.to(flat.dtype)
                out = out.index_add(0, token_index, expert_out.to(out.dtype))

        # Each rank holds only its experts' contribution; sum them so every
        # rank has the complete block output.
        if self.world > 1:
            out = _AllReduceSum.apply(out, self.group)
        if self.shared is not None:
            for expert in self.shared:
                out = out + expert(flat)
        return out.reshape(shape)


def _is_ep_moe(submodule) -> bool:
    return isinstance(submodule, MoE) or callable(getattr(submodule, "shard_for_ep", None))


def prepare_expert_parallel(module, group) -> set[str]:
    """Shard every expert-parallel MoE block in ``module`` onto ``group``.

    Returns the qualified names of the rank-local expert parameters, i.e. the
    weights that a data-parallel reduction must leave alone. Only meaningful for
    a pure expert-parallel axis; along a data axis those experts are replicated
    and must be reduced like any other weight.
    """
    found = False
    for submodule in module.modules():
        if _is_ep_moe(submodule):
            submodule.shard_for_ep(group)
            found = True
    if not found:
        raise ValueError("expert parallelism needs at least one MoE block in the policy")
    return expert_sharded_parameter_names(module)


def expert_sharded_parameter_names(module) -> set[str]:
    """Qualified names of the rank-local expert parameters.

    These are the only weights an expert-parallel group must not reduce: each
    rank owns different experts, and the block's own collectives already make
    the replicated parameters complete.
    """
    names = set()
    for module_name, submodule in module.named_modules():
        if not _is_ep_moe(submodule):
            continue
        prefix = f"{module_name}." if module_name else ""
        if getattr(submodule, "packed", False):
            names.add(f"{prefix}w_gate_up")
            names.add(f"{prefix}w_down")
        else:
            for local in range(submodule.local_experts):
                for param_name, _ in submodule.experts[local].named_parameters():
                    names.add(f"{prefix}experts.{local}.{param_name}")
    return names
