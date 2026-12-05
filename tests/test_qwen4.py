# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Numerical checks for the Qwen4 training forward."""

import tensorplay as tp
import tensorplay.nn.functional as F

from megatrain.models.qwen4 import (
    GatedDeltaNet,
    Qwen4ForCausalLM,
    Qwen4TextConfig,
    QwenSparseAttention,
    apply_partial_rope,
    chunk_gated_delta_rule,
)


def make_config(**overrides):
    fields = dict(
        model_type="qwen4_moe_text",
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        layer_types=("linear_attention", "full_attention"),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention_bias=False,
        tie_word_embeddings=False,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        router_aux_loss_coef=0.001,
        output_gate_type="sigmoid",
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        linear_conv_kernel_dim=4,
        mamba_ssm_dtype="float32",
        full_attention_interval=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=16,
        indexer_compress_ratio=4,
        rope_theta=10000.0,
        partial_rotary_factor=0.5,
        hc_count=2,
        hc_lowrank=8,
        ple_layer_ids=(),
        ple_embed_dim=0,
        ple_conv_kernel_size=0,
        ngram_size=0,
        ngram_vocab_size_base=0,
        bos_token_id=0,
        eos_token_id=0,
    )
    fields.update(overrides)
    return Qwen4TextConfig(**fields)


def sequential_delta_rule(q, k, v, g, beta, scale):
    """Token-by-token definition of the gated delta rule."""
    batch, heads, tokens, key_dim = k.shape
    value_dim = v.shape[-1]
    state = tp.zeros((batch, heads, key_dim, value_dim), dtype=q.dtype)
    out = []
    query = q * scale
    for step in range(tokens):
        decay = g[:, :, step].exp().unsqueeze(-1).unsqueeze(-1)
        decayed = state * decay
        prediction = (k[:, :, step].unsqueeze(-2) @ decayed).squeeze(-2)
        write = beta[:, :, step].unsqueeze(-1).unsqueeze(-1) * (
            k[:, :, step].unsqueeze(-1) @ (v[:, :, step] - prediction).unsqueeze(-2)
        )
        state = decayed + write
        out.append((query[:, :, step].unsqueeze(-2) @ state).squeeze(-2))
    return tp.stack(out, dim=2)


def test_chunked_delta_rule_matches_token_recursion() -> None:
    tp.manual_seed(1)
    batch, heads, tokens, key_dim, value_dim = 2, 3, 10, 4, 5
    q = tp.randn(batch, heads, tokens, key_dim)
    k = tp.randn(batch, heads, tokens, key_dim)
    v = tp.randn(batch, heads, tokens, value_dim)
    g = -F.softplus(tp.randn(batch, heads, tokens))
    beta = tp.rand(batch, heads, tokens) * 0.5 + 0.25
    scale = key_dim**-0.5

    expected = sequential_delta_rule(q, k, v, g, beta, scale)
    actual = chunk_gated_delta_rule(q, k, v, g, beta, scale=scale, chunk_size=4)

    assert actual.shape == expected.shape
    assert tp.allclose(actual, expected, atol=2e-4), float((actual - expected).abs().max())


def test_chunked_delta_rule_gradient_matches_recursion() -> None:
    tp.manual_seed(2)
    batch, heads, tokens, dim = 1, 2, 8, 3
    q = tp.randn(batch, heads, tokens, dim, requires_grad=True)
    k = tp.randn(batch, heads, tokens, dim, requires_grad=True)
    v = tp.randn(batch, heads, tokens, dim, requires_grad=True)
    g = -tp.rand(batch, heads, tokens) - 0.5
    beta = tp.rand(batch, heads, tokens) * 0.5 + 0.25

    expected = sequential_delta_rule(q, k, v, g, beta, dim**-0.5)
    expected.square().sum().backward()
    grads = {name: tensor.grad.clone() for name, tensor in (("q", q), ("k", k), ("v", v))}

    q2 = tp.tensor(q.detach().numpy(), requires_grad=True)
    k2 = tp.tensor(k.detach().numpy(), requires_grad=True)
    v2 = tp.tensor(v.detach().numpy(), requires_grad=True)
    actual = chunk_gated_delta_rule(q2, k2, v2, g, beta, scale=dim**-0.5, chunk_size=4)
    actual.square().sum().backward()

    for name, tensor in (("q", q2), ("k", k2), ("v", v2)):
        assert tp.allclose(tensor.grad, grads[name], atol=3e-4), (
            name,
            float((tensor.grad - grads[name]).abs().max()),
        )


def test_rope_matches_explicit_rotation() -> None:
    tp.manual_seed(3)
    tokens, dim = 5, 8
    x = tp.randn(2, 2, tokens, dim)
    positions = tp.arange(0, tokens)
    rotated = apply_partial_rope(x, positions, 4, 10000.0)

    exponent = tp.arange(0, 4, 2, dtype=tp.float32) / 4
    inverse = 1.0 / (10000.0**exponent)
    angles = positions.reshape(-1, 1).float() * inverse.reshape(1, -1)
    cos, sin = tp.cos(angles), tp.sin(angles)
    first, second = x[..., :2], x[..., 2:4]
    expected_first = first * cos.reshape(1, 1, tokens, -1) - second * sin.reshape(1, 1, tokens, -1)
    expected_second = second * cos.reshape(1, 1, tokens, -1) + first * sin.reshape(1, 1, tokens, -1)
    assert tp.allclose(rotated[..., :2], expected_first, atol=1e-6)
    assert tp.allclose(rotated[..., 2:4], expected_second, atol=1e-6)
    assert tp.allclose(rotated[..., 4:], x[..., 4:], atol=1e-6)


def test_sparse_attention_falls_back_to_causal_with_large_budget() -> None:
    tp.manual_seed(4)
    config = make_config(num_attention_heads=4, num_key_value_heads=4, indexer_budget=64)
    attention = QwenSparseAttention(config)
    x = tp.randn(2, 6, config.hidden_size)
    positions = tp.arange(0, 6)

    out = attention(x, positions)
    query = attention.q_proj(x).reshape(2, 6, 4, 8)
    key = attention.k_proj(x).reshape(2, 6, 4, 8)
    value = attention.v_proj(x).reshape(2, 6, 4, 8)
    query = apply_partial_rope(query.transpose(1, 2), positions, 4, 10000.0)
    key = apply_partial_rope(key.transpose(1, 2), positions, 4, 10000.0)
    expected = (
        F.scaled_dot_product_attention(query, key, value.transpose(1, 2), is_causal=True)
        .transpose(1, 2)
        .reshape(2, 6, -1)
    )
    expected = attention.o_proj(expected * attention.gate_proj(x).sigmoid())

    assert tp.allclose(out, expected, atol=2e-5)


def test_sparse_selection_is_causal_and_keeps_the_own_block() -> None:
    tp.manual_seed(5)
    config = make_config(indexer_budget=8, indexer_compress_ratio=4)
    attention = QwenSparseAttention(config)
    x = tp.randn(1, 16, config.hidden_size)
    positions = tp.arange(0, 16)

    mask = attention._selection_mask(x, positions)
    assert mask is not None
    assert mask.shape == (1, 1, 16, 16)
    allowed = mask.reshape(16, 16)

    # causal
    upper = tp.arange(16).reshape(1, 16) > tp.arange(16).reshape(16, 1)
    assert not bool((allowed & upper).any())
    # every query keeps its own incomplete block
    for row in range(16):
        own_start = (row // 4) * 4
        assert bool(allowed[row, own_start : row + 1].all())
    # the budget is respected: at most top-k complete blocks plus the own block
    for row in range(16):
        complete = allowed[row].reshape(4, 4).any(dim=-1)
        assert int(complete.sum()) <= attention.block_topk + 1


def test_full_model_forward_and_backward() -> None:
    tp.manual_seed(6)
    config = make_config(hc_count=2)
    model = Qwen4ForCausalLM(config)
    tokens = tp.randint(0, config.vocab_size, (2, 12))

    logits = model(tokens)
    assert logits.shape == (2, 12, config.vocab_size)
    loss = logits.square().mean()
    loss.backward()

    hidden_grad = next(
        layer.attention_mixer.norm.weight.grad
        for layer in model.layers
        if layer.attention_mixer.norm.weight.grad is not None
    )
    assert hidden_grad is not None
    assert bool(tp.isfinite(loss).all())

    # frozen indexer never receives gradient
    for layer in model.layers:
        if isinstance(layer.attn, QwenSparseAttention):
            assert layer.attn.index_qk.weight.grad is None


def test_gated_delta_net_layer_runs() -> None:
    tp.manual_seed(7)
    config = make_config()
    layer = GatedDeltaNet(config)
    x = tp.randn(2, 9, config.hidden_size, requires_grad=True)
    out = layer(x)
    out.sum().backward()
    assert out.shape == x.shape
    assert x.grad is not None
