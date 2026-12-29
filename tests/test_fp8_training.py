# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for blockwise FP8 training (1x128 activations, 128x128 weights) via ops.mega.fp8_mm."""

from __future__ import annotations

import gc

import pytest
import tensorplay as tp
import tensorplay.nn as nn

from megatrain import (
    FP8Config,
    FP8Linear,
    MicroBatchItem,
    MoE,
    StepExecutor,
    convert_linear_to_fp8,
    hardware_fp8_supported,
    quantize_fp8_blockwise,
    quantize_fp8_tilewise,
)


def _devices() -> list[str]:
    return ["cpu", "cuda"] if tp.cuda.is_available() else ["cpu"]


def test_quantize_tilewise_and_blockwise_shapes() -> None:
    tp.manual_seed(5)
    x = tp.randn((7, 192), dtype=tp.float32)
    xq, xs, orig_k = quantize_fp8_tilewise(x, block_size=128)
    assert orig_k == 192
    assert tuple(xq.shape) == (7, 256)
    assert tuple(xs.shape) == (7, 2)
    assert bool((xs > 0).all().item())

    w = tp.randn((160, 192), dtype=tp.float32)
    wq, ws, orig_n, orig_wk = quantize_fp8_blockwise(w, block_size=128)
    assert (orig_n, orig_wk) == (160, 192)
    assert tuple(wq.shape) == (256, 256)
    assert tuple(ws.shape) == (2, 2)
    assert bool((ws > 0).all().item())


@pytest.mark.parametrize("device", _devices())
def test_fp8_linear_forward_backward_accuracy(device: str) -> None:
    tp.manual_seed(21)
    ref = nn.Linear(192, 160, bias=True, device=device, dtype=tp.float32)
    fp8 = FP8Linear.from_linear(ref, config=FP8Config(block_size=128, weight_block_size=128))

    x_ref = tp.randn((4, 8, 192), device=device, dtype=tp.float32, requires_grad=True)
    x_fp8 = x_ref.detach().clone().requires_grad_(True)

    y_ref = ref(x_ref)
    y_fp8 = fp8(x_fp8)

    cos_fwd = float(
        (
            (y_ref.reshape(-1) * y_fp8.reshape(-1)).sum() / (y_ref.norm() * y_fp8.norm() + 1e-12)
        ).item()
    )
    assert cos_fwd > 0.995, f"FP8 forward cosine similarity too low: {cos_fwd}"

    target = tp.randn_like(y_ref)
    (y_ref - target).pow(2).mean().backward()
    (y_fp8 - target).pow(2).mean().backward()

    cos_gx = float(
        (
            (x_ref.grad.reshape(-1) * x_fp8.grad.reshape(-1)).sum()
            / (x_ref.grad.norm() * x_fp8.grad.norm() + 1e-12)
        ).item()
    )
    cos_gw = float(
        (
            (ref.weight.grad.reshape(-1) * fp8.weight.grad.reshape(-1)).sum()
            / (ref.weight.grad.norm() * fp8.weight.grad.norm() + 1e-12)
        ).item()
    )
    assert cos_gx > 0.99, f"FP8 grad_x cosine similarity too low: {cos_gx}"
    assert cos_gw > 0.99, f"FP8 grad_w cosine similarity too low: {cos_gw}"
    assert fp8.bias is not None and fp8.bias.grad is not None
    assert float((ref.bias.grad - fp8.bias.grad).abs().max().item()) < 0.05

    if device == "cuda":
        # Verify honest hardware capability reporting on local GPU.
        major, minor = tp.cuda.get_device_capability(0)
        assert hardware_fp8_supported("cuda") == ((major, minor) >= (8, 9))
        del ref, fp8, x_ref, x_fp8, y_ref, y_fp8, target
        gc.collect()
        tp.cuda.empty_cache()


@pytest.mark.parametrize("device", _devices())
def test_fp8_moe_and_step_executor_convergence(device: str) -> None:
    tp.manual_seed(33)
    fp8_cfg = FP8Config(block_size=64, weight_block_size=64)

    class _TinyFP8Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(64, 64, device=device, dtype=tp.float32)
            self.moe = MoE(
                hidden=64,
                num_experts=4,
                top_k=2,
                ffn_hidden=64,
                activation="silu",
                gated=True,
                bias=False,
                fp8_config=fp8_cfg,
                device=device,
                dtype=tp.float32,
            )
            self.lm_head = nn.Linear(64, 16, device=device, dtype=tp.float32)

        def forward(self, x: tp.Tensor) -> tp.Tensor:
            h = tp.relu(self.proj(x))
            h = h + self.moe(h)
            return self.lm_head(h)

    model = _TinyFP8Block()
    converted = convert_linear_to_fp8(model, config=fp8_cfg)
    # proj + 4 experts * 3 linears converted; gate and lm_head remain high-precision nn.Linear.
    assert converted >= 1
    assert type(model.proj) is FP8Linear
    assert type(model.moe.gate) is nn.Linear
    assert type(model.lm_head) is nn.Linear

    opt = tp.optim.AdamW(model.parameters(), lr=3e-3)
    executor = StepExecutor(
        policy=model,
        optimizer=opt,
        device=device,
        max_grad_norm=1.0,
        forward_fn=lambda payload: model(payload[0]),
        fp8_config=fp8_cfg,
    )
    assert executor.fp8_enabled is True
    assert executor.fp8_block_size == 64

    x = tp.randn((8, 4, 64), device=device, dtype=tp.float32)
    y = tp.randn((8, 4, 16), device=device, dtype=tp.float32)

    losses: list[float] = []
    for _ in range(12):
        metrics = executor.execute_microbatches(
            [MicroBatchItem(start=0, stop=8, payload=(x, y), weight=1.0)],
            loss_fn=lambda out, payload: ((out - payload[1]).pow(2).mean(), {}),
        )
        losses.append(float(metrics["train/loss"]))

    assert all(tp.isfinite(tp.tensor(v)).item() for v in losses)
    assert losses[-1] < losses[0] * 0.5, f"FP8 training failed to converge: {losses}"

    if device == "cuda":
        del model, opt, executor, x, y
        gc.collect()
        tp.cuda.empty_cache()


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_cuda_triton_fp8_quantize_bit_exact_and_bf16_grouped_moe() -> None:
    tp.manual_seed(41)
    x = tp.randn((24, 128), device="cuda", dtype=tp.float32) * 2.5
    for fmt, fp8_dt, fp8_max in (
        ("e4m3fn", tp.float8_e4m3fn, 448.0),
        ("e5m2", tp.float8_e5m2, 57344.0),
    ):
        q_tri, s_tri, orig_k = quantize_fp8_tilewise(x, block_size=64, fmt=fmt)
        assert orig_k == 128
        blk = x.reshape(24, 2, 64)
        s_ref = blk.abs().amax(dim=-1).clamp(min=1e-12) / fp8_max
        q_ref = (blk / s_ref.unsqueeze(-1)).clamp(-fp8_max, fp8_max).reshape(24, 128).to(fp8_dt)
        assert float((s_tri - s_ref).abs().max().item()) < 1e-6
        assert bool((q_tri.view(tp.uint8) == q_ref.view(tp.uint8)).all().item())

    fp8_cfg = FP8Config(block_size=64, weight_block_size=64)
    moe = MoE(
        hidden=128,
        num_experts=4,
        top_k=2,
        ffn_hidden=128,
        activation="silu",
        gated=True,
        bias=False,
        fp8_config=fp8_cfg,
        device="cuda",
        dtype=tp.bfloat16,
    )
    convert_linear_to_fp8(moe, config=fp8_cfg, skip_names=("gate",))
    inp = tp.randn((2, 16, 128), device="cuda", dtype=tp.bfloat16, requires_grad=True)
    out = moe(inp)
    assert tuple(out.shape) == (2, 16, 128)
    assert bool(tp.isfinite(out.float()).all().item())
    out.float().pow(2).mean().backward()
    assert inp.grad is not None and bool(tp.isfinite(inp.grad.float()).all().item())
    del moe, inp, out, x
    gc.collect()
    tp.cuda.empty_cache()
