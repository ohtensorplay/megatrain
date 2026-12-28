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


def test_dora_low_rank_direction_norm_exact_algebraic_parity():
    """Verify O(out*r) low-rank Gram identity matches dense FP32 ||W + s*B@A||_2."""
    from megatrain.lora.dora import DoRAConfig, DoRALinear

    tp.manual_seed(2026)
    base = tp.nn.Linear(32, 48, bias=False, dtype=tp.float32)
    layer = DoRALinear(base, DoRAConfig(r=8, lora_alpha=16, use_rslora=True))
    with tp.no_grad():
        layer.lora_B.copy_(tp.randn_like(layer.lora_B) * 0.25)
        dense_ref = (
            (
                (
                    base.weight.float()
                    + (layer.lora_B.float() @ layer.lora_A.float()) * layer.scaling
                )
                ** 2
            )
            .sum(dim=1)
            .sqrt()
        )
        fast_norm = layer._direction_norm()
    assert float((dense_ref - fast_norm).abs().max().item()) < 1e-5


def test_generic_moe_3d_packed_dora_grouped_gemm_and_peft_export_cuda():
    """Verify zero-copy GroupedMM + 3D packed DoRA + Triton GroupedRowScale parity on CUDA."""
    if not tp.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from megainfer.contracts.geometry import CausalLMGeometry

    from megatrain.lora import DoRAConfig, inject_dora, lora_plus_optimizer
    from megatrain.models.generic_causal_lm import GenericTrainingMoE

    tp.manual_seed(123)
    cfg = CausalLMGeometry(
        model_type="minicpm5_moe",
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        num_experts=8,
        experts_per_token=2,
        moe_scoring_func="sigmoid",
        moe_use_score_bias=True,
        norm_topk_prob=True,
        routed_scaling_factor=2.0,
        shared_expert_intermediate_size=32,
    )
    moe_ref = GenericTrainingMoE(cfg, device="cuda", dtype=tp.bfloat16)
    moe_fast = GenericTrainingMoE(cfg, device="cuda", dtype=tp.bfloat16)
    moe_fast.load_state_dict(moe_ref.state_dict())

    dcfg = DoRAConfig(
        r=8, lora_alpha=16, target_modules=("gate_proj", "up_proj", "down_proj"), use_rslora=True
    )
    tp.manual_seed(77)
    st_ref = inject_dora(moe_ref, dcfg)
    tp.manual_seed(77)
    st_fast = inject_dora(moe_fast, dcfg)
    with tp.no_grad():
        for k in st_ref.layers:
            rb = tp.randn_like(st_ref.layers[k].lora_B) * 0.05
            st_ref.layers[k].lora_B.copy_(rb)
            st_fast.layers[k].lora_B.copy_(rb)

    assert (
        moe_fast.pack_experts_and_adapters(pack_adapters=True, adapter_state=st_fast, moe_prefix="")
        is True
    )
    assert st_fast.parameter_count == st_ref.parameter_count
    sd_ref, sd_fast = st_ref.state_dict(), st_fast.state_dict()
    assert set(sd_ref) == set(sd_fast)
    assert (
        max(float((sd_ref[k].float() - sd_fast[k].float()).abs().max().item()) for k in sd_ref)
        == 0.0
    )

    x_ref = tp.randn((2, 16, 64), device="cuda", dtype=tp.bfloat16, requires_grad=True)
    x_fast = x_ref.detach().clone().requires_grad_(True)
    moe_ref._classify_grouped_cuda_mode = lambda: None
    y_ref = moe_ref(x_ref)
    y_fast = moe_fast(x_fast)
    assert float((y_ref.float() - y_fast.float()).abs().max().item()) < 0.03
    y_ref.float().sum().backward()
    y_fast.float().sum().backward()
    assert float((x_ref.grad.float() - x_fast.grad.float()).abs().max().item()) < 0.05

    opt = lora_plus_optimizer(st_fast, lr=1e-3, ratio=8.0, fused=True)
    opt.step()


def test_packed_quantized_moe_w4a16_fp8_and_kv_cache_cuda():
    """Verify 3D Packed W4A16/FP8 MoE + Triton dequant + adapter reload + KV-cache parity."""
    if not tp.cuda.is_available():
        pytest.skip("CUDA required")
    from megainfer.contracts.geometry import CausalLMGeometry

    from megatrain.lora import LoraConfig, inject_lora, lora_plus_optimizer
    from megatrain.models.generic_causal_lm import GenericCausalLMForTraining
    from megatrain.moe import dequantize_3d_w4a16, quantize_3d_w4a16

    tp.manual_seed(2026)
    w = tp.randn((8, 128, 256), device="cuda", dtype=tp.bfloat16) * 0.05
    qw, sc = quantize_3d_w4a16(w, group_size=128)
    assert (
        float(
            (
                dequantize_3d_w4a16(qw, sc, group_size=128, dtype=tp.bfloat16)
                - dequantize_3d_w4a16(qw.cpu(), sc.cpu(), group_size=128, dtype=tp.bfloat16).to(
                    "cuda"
                )
            )
            .abs()
            .max()
            .item()
        )
        == 0.0
    )

    cfg = CausalLMGeometry(
        model_type="minicpm5_moe",
        vocab_size=64,
        hidden_size=256,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=512,
        num_experts=8,
        experts_per_token=2,
        moe_scoring_func="sigmoid",
        moe_use_score_bias=True,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        shared_expert_intermediate_size=128,
        attn_output_gate=True,
    )
    for qmode in ("w4a16", "fp8"):
        model = GenericCausalLMForTraining(cfg, device="cpu", dtype=tp.bfloat16)
        st = inject_lora(
            model,
            LoraConfig(
                r=8,
                lora_alpha=16,
                target_modules=(
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ),
                use_rslora=True,
            ),
        )
        assert (
            model.pack_moe_experts(
                adapter_state=st, pack_adapters=True, base_quant=qmode, group_size=128
            )
            == 2
        )
        model.to("cuda")
        model.device = tp.device("cuda")
        opt = lora_plus_optimizer(st, lr=1e-4, ratio=16.0, fused=True)
        ids = tp.randint(0, 64, (2, 24), device="cuda", dtype=tp.long)
        opt.zero_grad(set_to_none=True)
        loss = model(ids).float().square().mean()
        loss.backward()
        opt.step()
        assert bool(tp.isfinite(loss))

        # Round-trip adapter checkpoint restore into 3D packed MoE
        sd = st.state_dict()
        assert (
            model.layers[0].mlp.load_packed_adapter_state("layers.0.mlp", sd, strict=True) == 8 * 6
        )

        # KV-cache parity
        model.eval()
        with tp.no_grad():
            full_logits = model(ids)
            prefill, pkv = model(ids[:, :-4], use_cache=True)
            parts = [prefill]
            for step in range(4):
                tok = ids[:, -4 + step : (-3 + step if step < 3 else None)]
                sl, pkv = model(tok, past_key_values=pkv, use_cache=True)
                parts.append(sl)
            cached = tp.cat(parts, dim=1)
            assert float((full_logits.float() - cached.float()).abs().max().item()) < 0.03


def test_expert_gate_linear_mixed_dtype_amp_backward() -> None:
    if not tp.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from megatrain.moe import _ExpertGateLinear

    tp.manual_seed(42)
    w = tp.nn.Parameter(tp.randn(4, 32, device="cuda", dtype=tp.float32))
    x = tp.randn(16, 32, device="cuda", dtype=tp.float32, requires_grad=True)
    with tp.amp.autocast("cuda", dtype=tp.bfloat16):
        y = _ExpertGateLinear.apply(x, w, None)
    assert y.dtype == tp.bfloat16
    y.float().sum().backward()
    assert x.grad is not None and x.grad.dtype == tp.float32
    assert w.grad is not None and w.grad.dtype == tp.float32
    assert bool(tp.isfinite(x.grad).all()) and bool(tp.isfinite(w.grad).all())


def test_moe_static_compile_dispatch_matches_eager() -> None:
    tp.manual_seed(99)
    block = MoE(
        16,
        4,
        top_k=2,
        ffn_hidden=32,
        activation="silu",
        gated=True,
        bias=False,
        shared_experts=1,
        device="cpu",
    )
    x = tp.randn(2, 6, 16, requires_grad=True)
    y_eager = block(x)
    y_eager.sum().backward()
    gx_eager = x.grad.detach().clone()

    x2 = x.detach().clone().requires_grad_(True)
    flat = x2.reshape(-1, 16)
    probs = F.softmax(block.gate(flat).float(), dim=-1)
    weights, indices = tp.topk(probs, block.top_k, dim=-1)
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    y_static = block._forward_static_compile(flat, weights, indices)
    for sh in block.shared:
        y_static = y_static + sh(flat)
    y_static = y_static.reshape(x2.shape)
    y_static.sum().backward()

    assert tp.allclose(y_static, y_eager, atol=1e-5)
    assert tp.allclose(x2.grad, gx_eager, atol=1e-5)
