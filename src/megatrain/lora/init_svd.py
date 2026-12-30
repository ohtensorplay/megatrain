# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Base-immutable orthogonal SVD subspace initialization for LoRA / DoRA.

Implements fast randomized subspace iteration (Halko-Martinsson-Tropp) to
extract the top-``k`` principal right-singular directions of a frozen base
weight ``W_0`` without ever running an expensive full SVD on large matrices
(e.g., ``5120 x 17408`` in 27B models) and without ever mutating ``W_0``:

- ``milora_zero``: initializes ``lora_A`` to orthonormal rows strictly
  orthogonal to ``W_0``'s top-``k`` principal right-singular subspace (scaled
  to match Kaiming row norm ``1 / sqrt(3)``) with ``lora_B = 0``.
  Guarantees ``Step-0 delta == 0`` (``Step-1 base_kl == 0.0000``) while
  confining early LoRA updates away from Base's principal reasoning subspace.
- ``pissa_zero``: initializes ``lora_A`` to the top-``r`` right-singular
  vectors of ``W_0`` (scaled to Kaiming row norm) with ``lora_B = 0``.
"""

from __future__ import annotations

import contextlib
import math
from typing import Any

import tensorplay as tp

from .base import LoRAError

VALID_INIT_METHODS: tuple[str, ...] = ("kaiming", "milora_zero", "pissa_zero")


def _ensure_cpu_lapack() -> None:
    """Import numpy lazily so TensorPlay resolves OpenBLAS LAPACK on CPU."""
    with contextlib.suppress(ImportError):
        import numpy  # noqa: F401


def _deterministic_randn(
    shape: tuple[int, ...],
    *,
    device: Any,
    dtype: Any,
    seed: int,
) -> tp.Tensor:
    """Sample a deterministic standard normal tensor without disturbing global RNG."""
    # Generate deterministically on CPU under a scoped seed save/restore when
    # possible, or direct manual_seed on CPU followed by move to target device
    # so CPU and CUDA/DCU produce bit-identical initial subspaces.
    cpu_state = None
    get_rng = getattr(tp, "get_rng_state", None)
    set_rng = getattr(tp, "set_rng_state", None)
    if callable(get_rng) and callable(set_rng):
        try:
            cpu_state = get_rng()
        except Exception:
            cpu_state = None
    try:
        tp.manual_seed(int(seed) & 0x7FFFFFFF)
        out = tp.randn(shape, dtype=tp.float32, device="cpu")
    finally:
        if cpu_state is not None and callable(set_rng):
            with contextlib.suppress(Exception):
                set_rng(cpu_state)
    if str(device) != "cpu" or dtype != tp.float32:
        out = out.to(device=device, dtype=dtype)
    return out


def compute_top_right_singular_basis(
    weight: tp.Tensor,
    top_k: int,
    *,
    oversample: int = 8,
    n_iter: int = 4,
    seed: int = 42,
) -> tp.Tensor:
    """Compute top-``k`` orthonormal right-singular vectors ``[k_eff, in_features]``.

    Uses randomized power-iteration projection (``O(m * n * (k + p))`` matmuls)
    and never mutates ``weight``.
    """
    if weight.ndim != 2:
        raise LoRAError(f"SVD subspace init expects a 2-D weight, got shape {tuple(weight.shape)}")
    m, n = int(weight.shape[0]), int(weight.shape[1])
    k_eff = max(0, min(int(top_k), min(m, n)))
    if k_eff == 0:
        return tp.empty((0, n), dtype=tp.float32, device=weight.device)

    with tp.no_grad():
        dev = weight.device
        if getattr(dev, "type", str(dev)) == "cpu":
            _ensure_cpu_lapack()
        # For small matrices, exact compact SVD is already sub-millisecond and
        # avoids any randomized approximation error.
        if min(m, n) <= 256 and m * n <= 262_144:
            w_f = weight.detach().to(tp.float32)
            _, _, vh = tp.linalg.svd(w_f, full_matrices=False)
            return vh[:k_eff].contiguous()

        p = min(k_eff + max(4, int(oversample)), min(m, n))
        # On GPU with large BF16/FP16 weights, run the tall-skinny subspace
        # projections in native weight dtype (Tensor Core / MFMA fast path) and
        # orthonormalize in FP32 for numerical stability; use FP32 on CPU.
        use_low_prec_mm = (
            getattr(dev, "type", "cpu") == "cuda"
            and weight.dtype in (tp.bfloat16, tp.float16)
            and m * n >= 1_048_576
        )
        w_mm = weight.detach() if use_low_prec_mm else weight.detach().to(tp.float32)
        mm_dtype = w_mm.dtype

        omega = _deterministic_randn((n, p), device=dev, dtype=mm_dtype, seed=seed)
        y = (w_mm @ omega).to(tp.float32)
        q, _ = tp.linalg.qr(y)

        for _ in range(max(1, int(n_iter))):
            z = (w_mm.t() @ q.to(mm_dtype)).to(tp.float32)
            z, _ = tp.linalg.qr(z)
            y = (w_mm @ z.to(mm_dtype)).to(tp.float32)
            q, _ = tp.linalg.qr(y)

        b_small = (q.to(mm_dtype).t() @ w_mm).to(tp.float32)  # [p, n]
        _, _, vh = tp.linalg.svd(b_small, full_matrices=False)
        return vh[:k_eff].contiguous()


def init_lora_a_svd(
    weight: tp.Tensor,
    r: int,
    *,
    method: str = "milora_zero",
    top_k: int = 64,
    oversample: int = 8,
    n_iter: int = 4,
    seed: int = 42,
) -> tp.Tensor:
    """Initialize ``lora_A`` ``[r, in_features]`` without modifying ``weight``.

    Every row of the returned ``lora_A`` has L2 norm ``1 / sqrt(3)`` (matching
    ``kaiming_uniform_(a=sqrt(5))``) and pairwise orthogonal rows. For
    ``milora_zero``, rows are additionally orthogonal to ``weight``'s top-``k``
    right-singular subspace (``||A @ V_top^T||_F < 1e-5``).
    """
    if method not in ("milora_zero", "pissa_zero"):
        raise LoRAError(
            f"unsupported SVD init_method {method!r}; expected 'milora_zero' or 'pissa_zero'"
        )
    if weight.ndim != 2:
        raise LoRAError(f"init_lora_a_svd expects 2-D weight, got shape {tuple(weight.shape)}")
    m, n = int(weight.shape[0]), int(weight.shape[1])
    if r < 1 or r > n:
        raise LoRAError(f"invalid LoRA rank r={r} for in_features={n}")

    row_scale = 1.0 / math.sqrt(3.0)
    dev = weight.device
    out_dtype = weight.dtype

    with tp.no_grad():
        if getattr(dev, "type", str(dev)) == "cpu":
            _ensure_cpu_lapack()
        if method == "pissa_zero":
            k_top = min(r, min(m, n))
            v_top = compute_top_right_singular_basis(
                weight, k_top, oversample=oversample, n_iter=n_iter, seed=seed
            )
            if k_top == r:
                return (v_top * row_scale).to(device=dev, dtype=out_dtype).contiguous()
            # Pad extra rows orthogonally if r > min(m, n)
            extra = _deterministic_randn(
                (r - k_top, n), device=dev, dtype=tp.float32, seed=seed + 1000003
            )
            extra = extra - (extra @ v_top.t()) @ v_top
            extra = extra - (extra @ v_top.t()) @ v_top
            q_ex, _ = tp.linalg.qr(extra.t())
            a_f32 = tp.cat((v_top, q_ex.t()), dim=0)
            return (a_f32 * row_scale).to(device=dev, dtype=out_dtype).contiguous()

        # milora_zero: orthogonal to top-k principal right-singular subspace of W_0
        k_eff = max(0, min(int(top_k), min(m, n) - r))
        q_top = compute_top_right_singular_basis(
            weight, k_eff, oversample=oversample, n_iter=n_iter, seed=seed
        )
        g = _deterministic_randn((r, n), device=dev, dtype=tp.float32, seed=seed + 1000003)
        if k_eff > 0:
            # Two-pass Classical Gram-Schmidt guarantees ||G @ Q_top^T||_F < 1e-6
            g = g - (g @ q_top.t()) @ q_top
            g = g - (g @ q_top.t()) @ q_top
        q_rows, _ = tp.linalg.qr(g.t())  # [n, r]
        a_orth = q_rows.t()  # [r, n]
        if k_eff > 0:
            # Final re-projection + orthonormalization removes any QR drift
            a_orth = a_orth - (a_orth @ q_top.t()) @ q_top
            q_rows, _ = tp.linalg.qr(a_orth.t())
            a_orth = q_rows.t()
        return (a_orth * row_scale).to(device=dev, dtype=out_dtype).contiguous()


__all__ = [
    "VALID_INIT_METHODS",
    "compute_top_right_singular_basis",
    "init_lora_a_svd",
]
