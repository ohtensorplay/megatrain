# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Unit and compilation tests for Layer 2 linear-attention LLM modules."""

from __future__ import annotations

import pytest
import tensorplay as tp
from mega_models.llm import GatedDeltaNet, GatedRMSNorm, KimiDeltaAttention
from tensorplay.nn.cache import LinearStateCache


def _make_gdn(device: str, dtype: tp.dtype, **overrides) -> GatedDeltaNet:
    tp.manual_seed(42)
    kwargs = dict(
        hidden_size=64,
        num_v_heads=4,
        num_k_heads=4,
        head_k_dim=16,
        head_v_dim=16,
    )
    kwargs.update(overrides)
    mod = GatedDeltaNet(**kwargs).to(device=device, dtype=dtype)
    with tp.no_grad():
        mod.conv1d_weight.normal_(0.0, 0.05)
    return mod


def _make_kda(device: str, dtype: tp.dtype, **overrides) -> KimiDeltaAttention:
    tp.manual_seed(42)
    kwargs = dict(
        hidden_size=48,
        num_heads=4,
        head_dim=12,
    )
    kwargs.update(overrides)
    mod = KimiDeltaAttention(**kwargs).to(device=device, dtype=dtype)
    with tp.no_grad():
        mod.conv1d_weight.normal_(0.0, 0.05)
    return mod


@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
def test_gated_rms_norm_forward_and_backward_cpu(activation: str) -> None:
    tp.manual_seed(0)
    norm = GatedRMSNorm(16, eps=1e-6, activation=activation)
    x = tp.randn(2, 5, 16, requires_grad=True)
    gate = tp.randn(2, 5, 16, requires_grad=True)

    out = norm(x, gate)
    assert out.shape == x.shape
    assert out.dtype == x.dtype
    assert activation in norm.extra_repr()

    out.pow(2).mean().backward()
    assert x.grad is not None and bool(tp.isfinite(x.grad).all().item())
    assert gate.grad is not None and bool(tp.isfinite(gate.grad).all().item())
    assert norm.weight.grad is not None and bool(tp.isfinite(norm.weight.grad).all().item())


def test_gated_rms_norm_rejects_invalid_activation() -> None:
    with pytest.raises(ValueError, match="unsupported gate activation"):
        GatedRMSNorm(8, activation="relu")


def test_gated_delta_net_shape_state_dict_and_cache_cpu() -> None:
    mod = _make_gdn(
        "cpu",
        tp.float32,
        hidden_size=32,
        num_v_heads=4,
        num_k_heads=2,
        head_k_dim=16,
        head_v_dim=8,
    )
    mod.eval()

    expected_keys = {
        "in_proj_qkvz.weight",
        "in_proj_ba.weight",
        "conv1d_weight",
        "dt_bias",
        "A_log",
        "norm.weight",
        "out_proj.weight",
    }
    assert set(mod.state_dict().keys()) == expected_keys

    tp.manual_seed(1)
    x = tp.randn(2, 13, 32)
    with tp.no_grad():
        full = mod(x)
        assert full.shape == tp.Size((2, 13, 32))

        cache = LinearStateCache()
        prefix = mod(x[:, :-1, :], past_key_values=cache)
        step = mod(x[:, -1:, :], past_key_values=cache)

    assert (prefix - full[:, :-1]).abs().max().item() < 1e-5
    assert (step.squeeze(1) - full[:, -1]).abs().max().item() < 1e-5
    assert cache.recurrent_states[0].shape == tp.Size((2, 4, 16, 8))
    assert cache.recurrent_states[0].dtype == tp.float32
    assert cache.conv_states[0].shape[-1] == mod.conv_kernel_size - 1


def test_gated_delta_net_invalid_head_config() -> None:
    with pytest.raises(ValueError, match="divisible"):
        GatedDeltaNet(hidden_size=32, num_v_heads=4, num_k_heads=3, head_k_dim=8)


def test_kimi_delta_attention_shape_state_dict_and_cache_cpu() -> None:
    mod = _make_kda("cpu", tp.float32, hidden_size=36, num_heads=3, head_dim=12)
    mod.eval()

    expected_keys = {
        "q_proj.weight",
        "k_proj.weight",
        "v_proj.weight",
        "conv1d_weight",
        "f_a_proj.weight",
        "f_b_proj.weight",
        "dt_bias",
        "A_log",
        "b_proj.weight",
        "g_a_proj.weight",
        "g_b_proj.weight",
        "o_norm.weight",
        "o_proj.weight",
    }
    assert set(mod.state_dict().keys()) == expected_keys

    tp.manual_seed(2)
    x = tp.randn(2, 13, 36)
    with tp.no_grad():
        full = mod(x)
        assert full.shape == tp.Size((2, 13, 36))

        cache = LinearStateCache()
        prefix = mod(x[:, :-1, :], past_key_values=cache)
        step = mod(x[:, -1:, :], past_key_values=cache)

    assert (prefix - full[:, :-1]).abs().max().item() < 1e-5
    assert (step.squeeze(1) - full[:, -1]).abs().max().item() < 1e-5
    assert cache.recurrent_states[0].shape == tp.Size((2, 3, 12, 12))
    assert cache.recurrent_states[0].dtype == tp.float32


def test_gated_delta_net_compile_cpu() -> None:
    mod = _make_gdn(
        "cpu",
        tp.float32,
        hidden_size=32,
        num_v_heads=4,
        num_k_heads=2,
        head_k_dim=8,
        head_v_dim=8,
    )
    compiled = tp.compile(mod)

    tp.manual_seed(11)
    x_eager = tp.randn(2, 16, 32, requires_grad=True)
    x_comp = x_eager.detach().clone().requires_grad_(True)

    y_eager = mod(x_eager)
    y_eager.pow(2).mean().backward()
    eager_grads = {k: p.grad.detach().clone() for k, p in mod.named_parameters()}

    for p in mod.parameters():
        p.grad = None
    y_comp = compiled(x_comp)
    y_comp.pow(2).mean().backward()

    assert (y_eager - y_comp).abs().max().item() < 1e-4
    assert (x_eager.grad - x_comp.grad).abs().max().item() < 1e-4
    for name, param in mod.named_parameters():
        assert (eager_grads[name] - param.grad).abs().max().item() < 1e-4


def test_kimi_delta_attention_compile_cpu() -> None:
    mod = _make_kda("cpu", tp.float32, hidden_size=24, num_heads=3, head_dim=8)
    compiled = tp.compile(mod)

    tp.manual_seed(12)
    x_eager = tp.randn(2, 16, 24, requires_grad=True)
    x_comp = x_eager.detach().clone().requires_grad_(True)

    y_eager = mod(x_eager)
    y_eager.pow(2).mean().backward()
    eager_grads = {k: p.grad.detach().clone() for k, p in mod.named_parameters()}

    for p in mod.parameters():
        p.grad = None
    y_comp = compiled(x_comp)
    y_comp.pow(2).mean().backward()

    assert (y_eager - y_comp).abs().max().item() < 1e-4
    assert (x_eager.grad - x_comp.grad).abs().max().item() < 1e-4
    for name, param in mod.named_parameters():
        assert (eager_grads[name] - param.grad).abs().max().item() < 1e-4


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [tp.float32, tp.bfloat16])
def test_gated_delta_net_compile_multistep_cuda(dtype: tp.dtype) -> None:
    mod = _make_gdn("cuda", dtype)
    compiled = tp.compile(mod)

    tol_y = 1e-4 if dtype == tp.float32 else 2e-2
    tol_g = 1e-4 if dtype == tp.float32 else 2e-2

    for step in range(3):
        tp.manual_seed(100 + step)
        x_eager = tp.randn(2, 32, 64, device="cuda", dtype=dtype, requires_grad=True)
        x_comp = x_eager.detach().clone().requires_grad_(True)

        for p in mod.parameters():
            p.grad = None
        y_eager = mod(x_eager)
        y_eager.float().pow(2).mean().backward()
        eager_grads = {k: p.grad.detach().clone() for k, p in mod.named_parameters()}
        eager_x_grad = x_eager.grad.detach().clone()

        for p in mod.parameters():
            p.grad = None
        y_comp = compiled(x_comp)
        y_comp.float().pow(2).mean().backward()

        assert bool(tp.isfinite(y_comp).all().item())
        assert bool(tp.isfinite(x_comp.grad).all().item())
        assert (y_eager.float() - y_comp.float()).abs().max().item() < tol_y
        assert (eager_x_grad.float() - x_comp.grad.float()).abs().max().item() < tol_g
        for name, param in mod.named_parameters():
            assert bool(tp.isfinite(param.grad).all().item())
            diff = (eager_grads[name].float() - param.grad.float()).abs().max().item()
            assert diff < tol_g, f"step {step} param {name} grad diff {diff}"


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [tp.float32, tp.bfloat16])
def test_kimi_delta_attention_compile_multistep_cuda(dtype: tp.dtype) -> None:
    mod = _make_kda("cuda", dtype)
    compiled = tp.compile(mod)

    tol_y = 1e-4 if dtype == tp.float32 else 2e-2
    tol_g = 1e-4 if dtype == tp.float32 else 2e-2

    for step in range(2):
        tp.manual_seed(200 + step)
        x_eager = tp.randn(2, 16, 48, device="cuda", dtype=dtype, requires_grad=True)
        x_comp = x_eager.detach().clone().requires_grad_(True)

        for p in mod.parameters():
            p.grad = None
        y_eager = mod(x_eager)
        y_eager.float().pow(2).mean().backward()
        eager_grads = {k: p.grad.detach().clone() for k, p in mod.named_parameters()}
        eager_x_grad = x_eager.grad.detach().clone()

        for p in mod.parameters():
            p.grad = None
        y_comp = compiled(x_comp)
        y_comp.float().pow(2).mean().backward()

        assert bool(tp.isfinite(y_comp).all().item())
        assert bool(tp.isfinite(x_comp.grad).all().item())
        assert (y_eager.float() - y_comp.float()).abs().max().item() < tol_y
        assert (eager_x_grad.float() - x_comp.grad.float()).abs().max().item() < tol_g
        for name, param in mod.named_parameters():
            assert bool(tp.isfinite(param.grad).all().item())
            diff = (eager_grads[name].float() - param.grad.float()).abs().max().item()
            assert diff < tol_g, f"step {step} param {name} grad diff {diff}"


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_gated_delta_net_compile_reduce_overhead_cuda() -> None:
    mod = _make_gdn("cuda", tp.bfloat16)
    compiled = tp.compile(mod, mode="reduce-overhead")
    for step in range(3):
        tp.manual_seed(20 + step)
        x = tp.randn(2, 16, 64, device="cuda", dtype=tp.bfloat16)
        with tp.no_grad():
            ref = mod(x)
            out = compiled(x)
        assert bool(tp.isfinite(out).all().item())
        assert (ref.float() - out.float()).abs().max().item() < 2e-2


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_kimi_delta_attention_compile_reduce_overhead_cuda() -> None:
    mod = _make_kda("cuda", tp.bfloat16)
    compiled = tp.compile(mod, mode="reduce-overhead")
    for step in range(3):
        tp.manual_seed(30 + step)
        x = tp.randn(2, 16, 48, device="cuda", dtype=tp.bfloat16)
        with tp.no_grad():
            ref = mod(x)
            out = compiled(x)
        assert bool(tp.isfinite(out).all().item())
        assert (ref.float() - out.float()).abs().max().item() < 2e-2
