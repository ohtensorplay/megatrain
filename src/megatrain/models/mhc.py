# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Manifold-Constrained Hyper-Connection (mHC) multi-branch residual topology.

Implements the N-stream residual architecture used by frontier MoE / openPangu-2.0
models while delegating the fused stream mixing update to Layer 0
:func:`tensorplay.ops.mega.mhc_residual` so every backend (Ascend NPU, DCU,
MetaX, CUDA, MPS, CPU) shares one clean hardware-agnostic Layer 1 module.
"""

from __future__ import annotations

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from tensorplay.ops.mega import mhc_residual


class MHCResidual(nn.Module):
    """N-branch manifold-constrained residual connector with Sinkhorn-Knopp projection.

    Maintains ``num_streams`` parallel residual streams ``[..., N, D]``:
    * :meth:`pre_mix` contracts the N streams into one ``[..., D]`` sublayer
      input using softmax-normalized ``h_pre`` weights.
    * :meth:`forward` updates all N streams via Layer 0 ``mhc_residual`` using
      a doubly-stochastic ``H_res`` (projected onto the Birkhoff polytope via
      ``sinkhorn_iters`` Sinkhorn-Knopp steps) plus ``h_post * branch_out``.
    """

    def __init__(
        self,
        num_streams: int = 4,
        *,
        sinkhorn_iters: int = 5,
        init_identity_logit: float = 4.0,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        if num_streams < 1:
            raise ValueError("num_streams must be >= 1")
        if sinkhorn_iters < 0:
            raise ValueError("sinkhorn_iters must be >= 0")
        self.num_streams = int(num_streams)
        self.sinkhorn_iters = int(sinkhorn_iters)

        work_dtype = dtype if dtype is not None else tp.float32
        # Initialize H_res near identity so step-0 signal propagation matches
        # standard residual connections without exploding activations.
        if sinkhorn_iters > 0:
            h_res_init = tp.eye(self.num_streams, device=device, dtype=work_dtype) * float(
                init_identity_logit
            )
        else:
            h_res_init = tp.eye(self.num_streams, device=device, dtype=work_dtype)
        self.h_res = nn.Parameter(h_res_init)
        self.h_pre = nn.Parameter(tp.zeros((self.num_streams,), device=device, dtype=work_dtype))
        self.h_post = nn.Parameter(
            tp.full(
                (self.num_streams,),
                1.0 / float(self.num_streams),
                device=device,
                dtype=work_dtype,
            )
        )

    def expand(self, x: tp.Tensor) -> tp.Tensor:
        """Broadcast a single hidden stream ``[..., D]`` into ``[..., N, D]``."""
        return x.unsqueeze(-2).expand(*x.shape[:-1], self.num_streams, x.shape[-1]).contiguous()

    def collapse(self, streams: tp.Tensor) -> tp.Tensor:
        """Average N parallel streams ``[..., N, D]`` back to ``[..., D]``."""
        return streams.mean(dim=-2)

    def pre_mix(self, streams: tp.Tensor) -> tp.Tensor:
        """Contract ``[..., N, D]`` streams into a single ``[..., D]`` sublayer input."""
        w_pre = F.softmax(self.h_pre.to(tp.float32), dim=-1)
        mixed = (streams.to(tp.float32) * w_pre.unsqueeze(-1)).sum(dim=-2)
        return mixed if mixed.dtype == streams.dtype else mixed.to(streams.dtype)

    def forward(self, streams: tp.Tensor, branch_out: tp.Tensor) -> tp.Tensor:
        """Apply doubly-stochastic stream mixing + branch scatter via Layer 0 ``mhc_residual``."""
        return mhc_residual(
            streams,
            branch_out,
            self.h_res,
            self.h_post,
            sinkhorn_iters=self.sinkhorn_iters,
        )


__all__ = ["MHCResidual"]
