# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for Pangu-Infra MoGE grouped routing and mHC residual in megaTrain."""

from __future__ import annotations

import pytest
import tensorplay as tp

from megatrain.models import MHCResidual
from megatrain.moe import MoE

DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("packed", [False, True])
def test_moge_hard_group_load_balance_and_backward(device: str, packed: bool) -> None:
    tp.manual_seed(13)
    num_experts, num_groups, top_k = 16, 4, 4
    moe = MoE(
        hidden=32,
        num_experts=num_experts,
        top_k=top_k,
        ffn_hidden=48,
        activation="silu",
        gated=True,
        bias=False,
        packed=packed,
        routing_mode="moge",
        num_expert_groups=num_groups,
        device=device,
        dtype=tp.float32,
    )
    x = tp.randn((3, 10, 32), device=device, dtype=tp.float32, requires_grad=True)
    y = moe(x, record_routing=True)
    assert y.shape == x.shape
    assert moe.last_routed_experts is not None

    # Every single token must pick exact top_k // num_groups = 1 expert per group,
    # guaranteeing identical token counts across all 4 expert groups.
    routed = moe.last_routed_experts.reshape(-1, top_k)
    experts_per_group = num_experts // num_groups
    group_ids = routed // experts_per_group
    for g in range(num_groups):
        per_tok_in_group = (group_ids == g).sum(dim=-1)
        assert bool((per_tok_in_group == (top_k // num_groups)).all().item())

    y.pow(2).mean().backward()
    assert x.grad is not None and bool(tp.isfinite(x.grad).all().item())
    assert moe.gate.weight.grad is not None


@pytest.mark.parametrize("device", DEVICES)
def test_mhc_residual_module_end_to_end(device: str) -> None:
    tp.manual_seed(21)
    mhc = MHCResidual(num_streams=4, sinkhorn_iters=8, device=device, dtype=tp.float32)
    x = tp.randn((2, 6, 32), device=device, dtype=tp.float32, requires_grad=True)

    streams = mhc.expand(x)
    assert streams.shape == (2, 6, 4, 32)
    sub_in = mhc.pre_mix(streams)
    assert sub_in.shape == x.shape
    # Step-0 stability: zero branch_out preserves x closely via near-identity H_res
    zero_step = mhc.collapse(mhc(streams, tp.zeros_like(sub_in)))
    assert tp.allclose(zero_step, x, atol=1e-4)

    branch_out = sub_in * 0.5
    next_streams = mhc(streams, branch_out)
    out = mhc.collapse(next_streams)
    out.pow(2).mean().backward()
    assert x.grad is not None
    assert mhc.h_res.grad is not None
    assert mhc.h_pre.grad is not None
    assert mhc.h_post.grad is not None
