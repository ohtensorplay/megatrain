# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Single-rank checks for the mixture-of-experts block and its shard contract."""

import pytest
import tensorplay as tp
import tensorplay.nn.functional as F

from megatrain.moe import (
    ExpertMLP,
    MoE,
    expert_sharded_parameter_names,
    prepare_expert_parallel,
)


def test_one_rank_matches_dense_reference() -> None:
    tp.manual_seed(11)
    hidden, experts, top_k, ffn = 8, 3, 2, 16
    block = MoE(hidden, experts, top_k=top_k, ffn_hidden=ffn, device="cpu")
    x = tp.randn(4, 5, hidden, requires_grad=True)

    actual = block(x)
    actual.sum().backward()
    actual_grad = x.grad

    reference = MoE(hidden, experts, top_k=top_k, ffn_hidden=ffn, device="cpu")
    reference.load_state_dict(block.state_dict())
    x_ref = tp.tensor(x.detach().numpy(), requires_grad=True)

    flat = x_ref.reshape(-1, hidden)
    probs = F.softmax(flat @ reference.gate.weight.t(), dim=-1)
    weights, indices = tp.topk(probs, top_k, dim=-1)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    out = tp.zeros_like(flat)
    for expert in range(experts):
        matched = indices == expert
        tokens = matched.any(dim=-1).nonzero().reshape(-1)
        gate = (weights * matched.to(weights.dtype)).sum(dim=-1, keepdim=True)[tokens]
        out = out.index_add(0, tokens, reference.experts[expert](flat[tokens]) * gate)
    expected = out.reshape(x_ref.shape)
    expected.sum().backward()

    assert tp.allclose(actual, expected, atol=1e-6)
    assert tp.allclose(actual_grad, x_ref.grad, atol=1e-6)


def test_forward_preserves_shape_and_gradients() -> None:
    tp.manual_seed(12)
    block = MoE(6, 4, top_k=1, ffn_hidden=12, device="cpu")
    x = tp.randn(7, 6, requires_grad=True)

    out = block(x)
    out.sum().backward()

    assert out.shape == x.shape
    assert x.grad is not None
    # Only routed experts receive gradient; an expert with no token keeps
    # ``None`` and the trainer's reduction has to tolerate it.
    assert block.gate.weight.grad is not None
    routed = [p for p in block.parameters() if p.grad is not None]
    assert len(routed) > 1
    assert all(bool(tp.isfinite(p.grad).all()) for p in routed)


def test_expert_parameter_names_cover_only_local_experts() -> None:
    block = MoE(4, 4, top_k=2, ffn_hidden=8, device="cpu")
    names = expert_sharded_parameter_names(block)

    expected = {
        f"experts.{index}.{layer}.{tensor}"
        for index in range(block.local_experts)
        for layer in ("fc1", "fc2")
        for tensor in ("weight", "bias")
    }
    assert names == expected


def test_rejects_top_k_above_expert_count() -> None:
    try:
        MoE(4, 3, top_k=4, ffn_hidden=8, device="cpu")
    except ValueError as error:
        assert "top_k" in str(error)
    else:  # pragma: no cover - the constructor must reject this routing
        raise AssertionError("MoE accepted top_k above the expert count")


def test_expert_mlp_activation_dispatch() -> None:
    tp.manual_seed(13)
    gelu = ExpertMLP(4, 6, activation="gelu", device="cpu")
    relu = ExpertMLP(4, 6, activation="relu", device="cpu")
    relu.load_state_dict(gelu.state_dict())
    x = tp.randn(3, 4)

    assert tp.allclose(gelu(x), F.gelu(relu.fc1(x)) @ relu.fc2.weight.t() + relu.fc2.bias)
    assert tp.allclose(relu(x), F.relu(relu.fc1(x)) @ relu.fc2.weight.t() + relu.fc2.bias)


def test_shared_experts_are_always_on() -> None:
    tp.manual_seed(17)
    block = MoE(8, 3, top_k=2, ffn_hidden=16, shared_experts=1, device="cpu")
    x = tp.randn(4, 5, 8)
    block(x).sum().backward()

    reference = MoE(8, 3, top_k=2, ffn_hidden=16, shared_experts=1, device="cpu")
    reference.load_state_dict(block.state_dict())
    reference.shared[0](x.reshape(-1, 8)).sum().backward()

    for name, parameter in block.shared[0].named_parameters():
        expected = dict(reference.shared[0].named_parameters())[name].grad
        assert tp.allclose(parameter.grad, expected, atol=1e-6), name


def test_prepare_expert_parallel_needs_a_mixture_block() -> None:
    with pytest.raises(ValueError, match="MoE"):
        prepare_expert_parallel(tp.nn.Linear(4, 4), None)
