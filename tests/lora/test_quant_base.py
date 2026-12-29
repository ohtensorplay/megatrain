# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""FrozenInt4Linear native W4A16 dispatch, autograd, cache lifecycle, and LoRA tests."""

from __future__ import annotations

import pytest
import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F

from megatrain.lora.base import LoraConfig
from megatrain.lora.quant_base import FrozenInt4Linear, inject_quant_lora


def _dense_ref(mod: FrozenInt4Linear, x: tp.Tensor) -> tp.Tensor:
    w = mod.dequantize(dtype=x.dtype).to(x.device)
    b = mod.bias
    if b is not None:
        b = b.to(device=x.device, dtype=x.dtype)
    return F.linear(x, w, b)


@pytest.mark.parametrize("shape", [(64,), (4, 64), (2, 3, 64)])
@pytest.mark.parametrize("with_bias", [False, True])
def test_frozen_int4_cpu_accuracy_and_shapes(shape: tuple[int, ...], with_bias: bool) -> None:
    tp.manual_seed(11)
    lin = nn.Linear(64, 32, bias=with_bias, device="cpu", dtype=tp.float32)
    mod = FrozenInt4Linear.from_linear(lin, group_size=32, compute_dtype=tp.float32)
    x = tp.randn(shape, dtype=tp.float32)
    with tp.no_grad():
        actual = mod(x)
        expected = _dense_ref(mod, x)
    assert tuple(actual.shape) == (*shape[:-1], 32)
    assert float((actual - expected).abs().max().item()) < 1e-4


def test_frozen_int4_cpu_asymmetric_zero_point() -> None:
    tp.manual_seed(13)
    lin = nn.Linear(64, 32, bias=False, device="cpu", dtype=tp.float32)
    base = FrozenInt4Linear.from_linear(lin, group_size=32, compute_dtype=tp.float32)
    zeros = tp.full_like(base.scales, 5.5)
    mod = FrozenInt4Linear(
        base.qweight,
        base.scales,
        zeros=zeros,
        group_size=32,
        compute_dtype=tp.float32,
    )
    x = tp.randn((4, 64), dtype=tp.float32)
    with tp.no_grad():
        actual = mod(x)
        expected = _dense_ref(mod, x)
    assert float((actual - expected).abs().max().item()) < 1e-4


def test_frozen_int4_cpu_fallback_unaligned_shape() -> None:
    tp.manual_seed(17)
    lin = nn.Linear(32, 10, bias=True, device="cpu", dtype=tp.float32)
    mod = FrozenInt4Linear.from_linear(lin, group_size=16, compute_dtype=tp.float32)
    x = tp.randn((3, 32), dtype=tp.float32)
    with tp.no_grad():
        actual = mod(x)
        expected = _dense_ref(mod, x)
    assert float((actual - expected).abs().max().item()) < 1e-5


def test_frozen_int4_state_dict_and_inference_mode() -> None:
    tp.manual_seed(19)
    lin = nn.Linear(64, 32, bias=True, device="cpu", dtype=tp.float32)
    mod = FrozenInt4Linear.from_linear(lin, group_size=32, compute_dtype=tp.float32)
    sd = mod.state_dict()
    assert set(sd.keys()) == {"qweight", "scales", "int4_bias"}

    rebuilt = FrozenInt4Linear(
        tp.zeros_like(mod.qweight),
        tp.ones_like(mod.scales),
        group_size=32,
        compute_dtype=tp.float32,
        bias=tp.zeros(32, dtype=tp.float32),
    )
    rebuilt.load_state_dict(sd, strict=True)
    x = tp.randn((4, 64), dtype=tp.float32)
    with tp.inference_mode():
        y1 = mod(x)
        y2 = rebuilt(x)
    assert float((y1 - y2).abs().max().item()) == 0.0


def test_frozen_int4_input_autograd_and_lora_training() -> None:
    tp.manual_seed(23)
    lin = nn.Linear(64, 32, bias=False, device="cpu", dtype=tp.float32)
    mod = FrozenInt4Linear.from_linear(lin, group_size=32, compute_dtype=tp.float32)

    x1 = tp.randn((4, 64), dtype=tp.float32, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    mod(x1).square().mean().backward()
    _dense_ref(mod, x2).square().mean().backward()
    assert x1.grad is not None and x2.grad is not None
    assert float((x1.grad - x2.grad).abs().max().item()) < 1e-4

    class TwoLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(64, 32, bias=False, device="cpu", dtype=tp.float32)
            self.down_proj = nn.Linear(32, 64, bias=False, device="cpu", dtype=tp.float32)

        def forward(self, h: tp.Tensor) -> tp.Tensor:
            return self.down_proj(F.silu(self.gate_proj(h)))

    net = TwoLayer()
    state = inject_quant_lora(
        net,
        LoraConfig(r=4, lora_alpha=8, target_modules=("gate_proj", "down_proj")),
        quantize_missing_w4a16=True,
        group_size=32,
        compute_dtype=tp.float32,
    )
    out = net(tp.randn((3, 64), dtype=tp.float32))
    out.square().mean().backward()
    for layer in state.layers.values():
        assert layer.lora_A.grad is not None
        assert layer.lora_B.grad is not None


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_frozen_int4_cuda_accuracy_and_device_transfer() -> None:
    tp.manual_seed(29)
    lin = nn.Linear(128, 64, bias=True, device="cpu", dtype=tp.float32)
    mod = FrozenInt4Linear.from_linear(lin, group_size=64, compute_dtype=tp.bfloat16)
    mod = mod.to("cuda")
    x = tp.randn((4, 128), device="cuda", dtype=tp.bfloat16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    actual = mod(x)
    expected = _dense_ref(mod, x_ref)
    assert float((actual - expected).abs().max().item()) < 0.05

    actual.float().square().mean().backward()
    expected.float().square().mean().backward()
    assert x.grad is not None and x_ref.grad is not None
    assert float((x.grad - x_ref.grad).abs().max().item()) < 0.05

    mod_cpu = mod.to("cpu")
    x_cpu = tp.randn((2, 128), dtype=tp.float32)
    with tp.no_grad():
        assert float((mod_cpu(x_cpu) - _dense_ref(mod_cpu, x_cpu)).abs().max().item()) < 1e-4
