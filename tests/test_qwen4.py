# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Numerical checks for Qwen4 PLE, MTP, and chunked GatedDeltaNet training."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import tensorplay as tp
import tensorplay.nn.functional as F

from megatrain import BaseTrainer, TrainerConfig, TrainSample, collate, mtp_sft_loss
from megatrain.losses import TensorBatch, sft_loss
from megatrain.models import (
    CausalLMGeometry,
    GenericCausalLMForTraining,
    GenericTrainingGatedDeltaNet,
    MTPOutput,
    MultiTokenPredictionHead,
)
from megatrain.models.qwen4 import (
    GatedDeltaNet,
    Qwen4ConfigError,
    Qwen4ForCausalLM,
    Qwen4TextConfig,
    QwenSparseAttention,
    apply_partial_rope,
    chunk_gated_delta_rule,
    compute_ple_ngram_rows,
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


# -- Deliverable 1: PLE (Per-Layer N-gram Lexical Embedding) ---------------


def _reference_megainfer_ple_rows(
    toks_2d: np.ndarray,
    *,
    ngram_size: int,
    heads_per_ngram: int,
    eos_id: int,
    mult: list[int],
    h_off: list[int],
    h_voc: list[int],
) -> np.ndarray:
    """Exact token-by-token Python hashing loop from MegaInfer runtime.py."""
    b_sz, q_len = toks_2d.shape
    n_heads = (ngram_size - 1) * heads_per_ngram
    n_prev = ngram_size - 1
    mask64 = 0xFFFFFFFFFFFFFFFF
    out = np.empty((b_sz, q_len, n_heads), dtype=np.int64)
    for b in range(b_sz):
        prev_buf: list[int] = []
        for loc_t in range(q_len):
            cur_tok = int(toks_2d[b, loc_t])
            ctx = [cur_tok]
            cut = False
            for s in range(1, ngram_size):
                if cut or s > len(prev_buf):
                    cut = True
                    ctx.append(eos_id)
                else:
                    pt = prev_buf[-s]
                    if pt < 0 or pt == eos_id:
                        cut = True
                        ctx.append(eos_id)
                    else:
                        ctx.append(pt)
            for n in range(2, ngram_size + 1):
                mixed = (ctx[0] * mult[0]) & mask64
                for j in range(1, n):
                    mixed ^= (ctx[j] * mult[j]) & mask64
                base = (n - 2) * heads_per_ngram
                for g in range(heads_per_ngram):
                    hi = base + g
                    out[b, loc_t, hi] = (mixed % h_voc[hi]) + h_off[hi]
            prev_buf.append(cur_tok)
            if len(prev_buf) > n_prev:
                del prev_buf[:-n_prev]
    return out


def test_ple_ngram_hash_and_forward_match_megainfer_runtime(tmp_path: Path) -> None:
    """Verify PLE n-gram hashing (with EOS cuts) and FP8 shard forward match MegaInfer."""
    from megainfer.kernels.ops import KernelPolicy
    from megainfer.manifest import ManifestModel, try_compile_day0_manifest
    from megainfer.runtime.batch import BatchPhase, ExecutionBatch
    from megainfer.runtime.cache import PagedKVCache
    from megainfer.runtime.hybrid_cache import GDNStateCache, HybridCache

    ngram_size = 3
    heads_per_ngram = 4
    n_ple_heads = (ngram_size - 1) * heads_per_ngram
    eos_id = 63
    mult = [1_000_003, 2_000_003, 3_000_017]
    h_voc = [29] * n_ple_heads
    h_off = [h * 29 for h in range(n_ple_heads)]

    toks = np.asarray(
        [
            [5, 11, eos_id, 7, 19, 23, 0, eos_id, 42],
            [eos_id, 3, 4, -1, 8, 9, 10, 12, 15],
        ],
        dtype=np.int64,
    )
    expected_rows = _reference_megainfer_ple_rows(
        toks,
        ngram_size=ngram_size,
        heads_per_ngram=heads_per_ngram,
        eos_id=eos_id,
        mult=mult,
        h_off=h_off,
        h_voc=h_voc,
    )
    actual_rows = compute_ple_ngram_rows(
        tp.tensor(toks.tolist(), dtype=tp.long),
        ngram_size=ngram_size,
        heads_per_ngram=heads_per_ngram,
        eos_token_id=eos_id,
        layer_multipliers=np.asarray(mult, dtype=np.int64),
        ngram_heads_offsets=np.asarray(h_off, dtype=np.int64),
        ngram_heads_vocab_sizes=np.asarray(h_voc, dtype=np.int64),
    )
    assert np.array_equal(actual_rows, expected_rows)

    # Build a checkpoint with 4 FP8 PLE shards on layer index 1 (ple_layer_ids=[2])
    # and compare Qwen4PerLayerLexicalEmbedding directly against MegaInfer ManifestModel!
    tp.manual_seed(2026)
    hidden = 64
    hc_count = 4
    hc_lowrank = 16
    hc_dim = hc_count * hidden
    ple_head_dim = 8
    ple_embed_dim = n_ple_heads * ple_head_dim
    ple_conv_k = 4
    split_parts = 4
    rows_per_shard = 64
    vocab = 128

    ckpt = tmp_path / "ple_parity_ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    cfg_dict = {
        "model_type": "qwen4_moe_text",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "tie_word_embeddings": False,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32,
        "output_gate_type": "sigmoid",
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_conv_kernel_dim": 4,
        "indexer_n_heads": 2,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 16,
        "indexer_budget": 32,
        "indexer_compress_ratio": 4,
        "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.5},
        "hc_count": hc_count,
        "hc_lowrank": hc_lowrank,
        "ple_layer_ids": [2],
        "ple_embed_dim": ple_embed_dim,
        "ple_conv_kernel_size": ple_conv_k,
        "ngram_size": ngram_size,
        "ngram_vocab_size_base": 29,
        "heads_per_ngram": heads_per_ngram,
        "split_ngram_parts": split_parts,
        "bos_token_id": 0,
        "eos_token_id": eos_id,
    }
    (ckpt / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")

    s = 0.05
    prefix = "model.language_model."
    w: dict[str, tp.Tensor] = {
        f"{prefix}embed_tokens.weight": tp.randn((vocab, hidden), dtype=tp.float32) * s,
        "lm_head.weight": tp.randn((vocab, hidden), dtype=tp.float32) * s,
        f"{prefix}hyper_connection_mixer.hc_norm.weight": tp.randn((hc_dim,)) * 0.02,
        f"{prefix}hyper_connection_mixer.input_mix_weight_down.weight": (
            tp.randn((hc_lowrank, hc_dim)) * s
        ),
        f"{prefix}hyper_connection_mixer.input_mix_weight_up.weight": (
            tp.randn((hc_dim, hc_lowrank)) * s
        ),
    }
    for i, ltype in enumerate(cfg_dict["layer_types"]):
        hp = f"{prefix}layers.{i}"
        for sub in ("attn_hyper_connection", "mlp_hyper_connection"):
            w[f"{hp}.{sub}.hc_norm.weight"] = tp.randn((hc_dim,)) * 0.02
            w[f"{hp}.{sub}.input_mix_weight_down.weight"] = tp.randn((hc_lowrank, hc_dim)) * s
            w[f"{hp}.{sub}.input_mix_weight_up.weight"] = tp.randn((hc_dim, hc_lowrank)) * s
            w[f"{hp}.{sub}.block_inject_weight.weight"] = tp.randn((hc_count, hc_dim)) * s
        if i == 1:
            w[f"{hp}.ple.key_proj.weight"] = tp.randn((hc_dim, ple_embed_dim)) * s
            w[f"{hp}.ple.value_proj.weight"] = tp.randn((hidden, ple_embed_dim)) * s
            w[f"{hp}.ple.norm_key.weight"] = tp.randn((hc_dim,)) * 0.02
            w[f"{hp}.ple.norm_query.weight"] = tp.randn((hc_dim,)) * 0.02
            w[f"{hp}.ple.norm_conv.weight"] = tp.randn((hc_dim,)) * 0.02
            w[f"{hp}.ple.conv1d.weight"] = tp.randn((hc_dim, 1, ple_conv_k)) * s
            w[f"{hp}.ple.ple_embedding.layer_multipliers"] = tp.tensor(mult, dtype=tp.long)
            w[f"{hp}.ple.ple_embedding.ngram_heads_offsets"] = tp.tensor(h_off, dtype=tp.long)
            w[f"{hp}.ple.ple_embedding.ngram_heads_vocab_sizes"] = tp.tensor(h_voc, dtype=tp.long)
            w[f"{hp}.ple.ple_embedding.ngram_embedding.weight_scale"] = tp.tensor(
                [0.25], dtype=tp.bfloat16
            )
            for sh in range(split_parts):
                raw_fp32 = tp.randn((rows_per_shard, ple_head_dim), dtype=tp.float32) * 0.5
                w[f"{hp}.ple.ple_embedding.ngram_embedding.shard_{sh}.weight"] = raw_fp32.to(
                    tp.float8_e4m3fn
                )
        if ltype == "linear_attention":
            conv_w = 2 * (2 * 8) + (4 * 8)
            w[f"{hp}.linear_attn.in_proj_qkv.weight"] = tp.randn((conv_w, hidden)) * s
            w[f"{hp}.linear_attn.in_proj_z.weight"] = tp.randn((32, hidden)) * s
            w[f"{hp}.linear_attn.in_proj_b.weight"] = tp.randn((4, hidden)) * s
            w[f"{hp}.linear_attn.in_proj_a.weight"] = tp.randn((4, hidden)) * s
            w[f"{hp}.linear_attn.conv1d.weight"] = tp.randn((conv_w, 1, 4)) * s
            w[f"{hp}.linear_attn.A_log"] = tp.randn((4,)) * 0.2 - 1.0
            w[f"{hp}.linear_attn.dt_bias"] = tp.randn((4,)) * 0.1
            w[f"{hp}.linear_attn.norm.weight"] = tp.ones((8,))
            w[f"{hp}.linear_attn.out_proj.weight"] = tp.randn((hidden, 32)) * s
        else:
            w[f"{hp}.self_attn.q_proj.weight"] = tp.randn((2 * 4 * 16, hidden)) * s
            w[f"{hp}.self_attn.k_proj.weight"] = tp.randn((2 * 16, hidden)) * s
            w[f"{hp}.self_attn.v_proj.weight"] = tp.randn((2 * 16, hidden)) * s
            w[f"{hp}.self_attn.o_proj.weight"] = tp.randn((hidden, 4 * 16)) * s
            w[f"{hp}.self_attn.q_norm.weight"] = tp.randn((16,)) * 0.02
            w[f"{hp}.self_attn.k_norm.weight"] = tp.randn((16,)) * 0.02
            w[f"{hp}.self_attn.indexer.index_qk_proj.weight"] = tp.randn((3 * 16, hidden)) * s
            w[f"{hp}.self_attn.indexer.q_layernorm.weight"] = tp.randn((16,)) * 0.02
            w[f"{hp}.self_attn.indexer.k_layernorm.weight"] = tp.randn((16,)) * 0.02
        w[f"{hp}.mlp.gate.weight"] = tp.randn((4, hidden)) * s
        for e in range(4):
            w[f"{hp}.mlp.experts.{e}.gate_proj.weight"] = tp.randn((32, hidden)) * s
            w[f"{hp}.mlp.experts.{e}.up_proj.weight"] = tp.randn((32, hidden)) * s
            w[f"{hp}.mlp.experts.{e}.down_proj.weight"] = tp.randn((hidden, 32)) * s
        w[f"{hp}.mlp.shared_expert.gate_proj.weight"] = tp.randn((32, hidden)) * s
        w[f"{hp}.mlp.shared_expert.up_proj.weight"] = tp.randn((32, hidden)) * s
        w[f"{hp}.mlp.shared_expert.down_proj.weight"] = tp.randn((hidden, 32)) * s
        w[f"{hp}.mlp.shared_expert_gate.weight"] = tp.randn((1, hidden)) * s

    tp.save(w, ckpt / "model.safetensors")

    # 1. Load into MegaInfer ManifestModel and isolate the ple_ngram op on layer 1!
    manifest = try_compile_day0_manifest(ckpt, dtype="float32")
    assert manifest is not None
    serving_model, _ = ManifestModel.from_manifest(
        manifest, ckpt, device="cpu", dtype=tp.float32, kernel_policy=KernelPolicy(use_triton=False)
    )
    ple_calls = [c for c in manifest.programs[0].calls if c.op == "ple_ngram"]
    assert len(ple_calls) == 1
    lowered_step = serving_model._lower_call(ple_calls[0], {"input_ids": 0, "streams": 1})
    serving_ple_fn = lowered_step[0].fn if isinstance(lowered_step, tuple) else lowered_step.fn

    seq_tokens = [10, 21, eos_id, 7, 19, 33, 44, eos_id, 5, 12]
    t_len = len(seq_tokens)
    pos = tp.arange(t_len, dtype=tp.long)
    exec_batch = ExecutionBatch(
        input_ids=tp.tensor(seq_tokens, dtype=tp.long),
        positions=pos,
        slot_mapping=pos,
        block_tables=tp.tensor([[0, 1]], dtype=tp.int32),
        sequence_lengths=tp.tensor([t_len], dtype=tp.int32),
        token_active=tp.ones(t_len, dtype=tp.bool),
        query_start_loc=(0, t_len),
        query_lengths=(t_len,),
        context_lengths=(0,),
        phases=(BatchPhase.PREFILL,),
        page_size=8,
        sample_indices=tp.tensor([t_len - 1], dtype=tp.long),
        gdn_state_indices=tp.tensor([[0, 0]], dtype=tp.int32),
    )
    dummy_cache = HybridCache(
        kv=PagedKVCache(
            num_layers=2,
            num_pages=4,
            page_size=8,
            num_kv_heads=2,
            head_dim=16,
            dtype=tp.float32,
            device="cpu",
            layer_indices=(1,),
        ),
        gdn=GDNStateCache(
            layer_indices=(0,),
            num_slots=2,
            conv_width=64,
            conv_kernel_dim=4,
            num_value_heads=4,
            key_head_dim=8,
            value_head_dim=8,
            dtype=tp.float32,
            device="cpu",
        ),
    )
    streams_in_3d = tp.randn((t_len, hc_count, hidden), dtype=tp.float32)
    serving_out_3d = serving_ple_fn(exec_batch, dummy_cache, exec_batch.input_ids, streams_in_3d)

    # 2. Load the exact same checkpoint into megaTrain Qwen4ForCausalLM (CPU-offloaded)!
    q4_cfg = Qwen4TextConfig.from_path(ckpt / "config.json")
    assert q4_cfg.layers[0] if hasattr(q4_cfg, "layers") else not q4_cfg.has_lexical_embedding(0)
    assert q4_cfg.has_lexical_embedding(1)

    train_cpu = Qwen4ForCausalLM(q4_cfg, ple_cpu_offload=True, dtype=tp.float32)
    rep = train_cpu.load_ple_weights(ckpt)
    assert rep["loaded_projections"] == 6
    assert rep["loaded_table_tensors"] == 4 + 4  # 3 metadata + 1 weight_scale + 4 FP8 shards
    assert train_cpu.layers[0].ple is None
    assert train_cpu.layers[1].ple is not None and train_cpu.layers[1].ple.cpu_offload is True

    train_streams_in = streams_in_3d.reshape(1, t_len, hc_dim).clone().requires_grad_(True)
    train_ids = tp.tensor([seq_tokens], dtype=tp.long)
    train_out = train_cpu.layers[1].ple(train_ids, train_streams_in)
    expected_out = serving_out_3d.reshape(1, t_len, hc_dim)

    max_diff = float((train_out - expected_out).abs().max().item())
    assert max_diff < 1e-5, f"PLE serving vs training max_diff={max_diff}"

    train_out.square().sum().backward()
    assert train_streams_in.grad is not None
    assert train_cpu.layers[1].ple.key_proj.weight.grad is not None
    assert train_cpu.layers[1].ple.conv1d.weight.grad is not None


def test_ple_cpu_offload_matches_in_device_forward_and_gradients(tmp_path: Path) -> None:
    """Verify exact forward & backward equivalence between in-device PLE and CPU-offloaded PLE."""
    tp.manual_seed(11)
    config = make_config(
        ple_layer_ids=(1, 2),
        ple_embed_dim=16,
        ple_conv_kernel_size=4,
        ngram_size=3,
        ngram_vocab_size_base=32,
        heads_per_ngram=2,
        eos_token_id=7,
    )
    model_dev = Qwen4ForCausalLM(config, ple_cpu_offload=False)
    model_cpu = Qwen4ForCausalLM(config, ple_cpu_offload=True)

    # Offloaded model must NOT register n-gram embedding tables in parameters() or state_dict().
    assert any("ngram_embedding.weight" in k for k, _ in model_dev.named_parameters())
    assert not any("ngram_embedding" in k for k, _ in model_cpu.named_parameters())
    assert not any("ngram_embedding" in k for k in model_cpu.state_dict())

    # load_state_dict(strict=True) transfers dense PLE tables directly into CPU-offloaded shards!
    model_cpu.load_state_dict(model_dev.state_dict(), strict=True)

    tokens = tp.tensor([[3, 7, 12, 19, 25, 7, 4, 8], [1, 2, 3, 4, 5, 6, 7, 8]], dtype=tp.long)
    logits_dev = model_dev(tokens)
    logits_cpu = model_cpu(tokens)
    assert tp.allclose(logits_cpu, logits_dev, atol=1e-6), float(
        (logits_cpu - logits_dev).abs().max().item()
    )

    logits_dev.square().mean().backward()
    logits_cpu.square().mean().backward()
    dev_params = dict(model_dev.named_parameters())
    checked = 0
    for name, param_cpu in model_cpu.named_parameters():
        if param_cpu.grad is None:
            continue
        grad_dev = dev_params[name].grad
        assert grad_dev is not None
        assert tp.allclose(param_cpu.grad, grad_dev, atol=1e-6), (
            name,
            float((param_cpu.grad - grad_dev).abs().max().item()),
        )
        checked += 1
    assert checked > 20

    # Also verify BF16 and FP8 CPU-offloaded storage + BaseTrainer checkpoint save/load roundtrip!
    for cpu_dt, tol in (("bfloat16", 5e-2), ("float8_e4m3fn", 1.5e-1)):
        m_quant = Qwen4ForCausalLM(config, ple_cpu_offload=True, ple_cpu_dtype=cpu_dt)
        m_quant.load_state_dict(model_dev.state_dict(), strict=True)
        out_q = m_quant(tokens)
        assert tp.allclose(out_q, logits_dev.detach(), atol=tol)

    ckpt_dir = tmp_path / "ple_trainer_ckpt"
    trainer = BaseTrainer(
        model_cpu,
        TrainerConfig(device="cpu", learning_rate=1e-3, checkpoint_dir=str(ckpt_dir)),
    )
    batch = collate([TrainSample([3, 7, 12, 19, 25, 4], [0, 0, 1, 1, 1, 1])])
    metrics = trainer.train_step(batch)
    assert metrics["train/loss"] > 0.0
    saved = trainer.save_checkpoint(ckpt_dir / "step_1")
    trainer.load_checkpoint(saved)


def test_trainable_ple_updates_only_touched_rows_and_rejects_cpu_offload() -> None:
    tp.manual_seed(13)
    config = make_config(
        ple_layer_ids=(1,),
        ple_embed_dim=8,
        ple_conv_kernel_size=3,
        ngram_size=3,
        ngram_vocab_size_base=24,
        heads_per_ngram=1,
    )
    with pytest.raises(Qwen4ConfigError):
        Qwen4ForCausalLM(config, trainable_ple=True, ple_cpu_offload=True)

    model = Qwen4ForCausalLM(config, trainable_ple=True)
    emb_mod = model.layers[0].ple.ple_embedding
    assert emb_mod.cpu_offload is False
    assert emb_mod.ngram_embedding is not None
    assert emb_mod.ngram_embedding.weight.requires_grad is True

    tokens = tp.tensor([[2, 5, 9, 11]], dtype=tp.long)
    touched = set(
        compute_ple_ngram_rows(
            tokens,
            ngram_size=config.ngram_size,
            heads_per_ngram=config.effective_heads_per_ngram,
            eos_token_id=config.eos_token_id,
            layer_multipliers=emb_mod.layer_multipliers.numpy(),
            ngram_heads_offsets=emb_mod.ngram_heads_offsets.numpy(),
            ngram_heads_vocab_sizes=emb_mod.ngram_heads_vocab_sizes.numpy(),
        )
        .reshape(-1)
        .tolist()
    )
    logits = model(tokens)
    logits.square().sum().backward()
    grad = emb_mod.ngram_embedding.weight.grad
    assert grad is not None
    row_norms = grad.abs().sum(dim=-1).tolist()
    for row_idx, norm in enumerate(row_norms):
        if row_idx not in touched:
            assert norm == 0.0
    assert any(row_norms[idx] > 0.0 for idx in touched)


# -- Deliverable 2: MTP (Multi-Token Prediction Head & Shifted Loss) -------


def test_mtp_head_fused_vs_eager_logits_and_multidepth_gradients() -> None:
    """Fused shared-head MTP loss matches eager logits loss & gradients on non-aligned vocab."""
    tp.manual_seed(17)
    # Non-block-aligned vocabulary size 73 per CONTRIBUTING.md numerics discipline.
    config = make_config(vocab_size=73, mtp_num_hidden_layers=2)
    model_eager = Qwen4ForCausalLM(config, num_mtp_heads=2, return_mtp=True, return_hidden=False)
    model_fused = Qwen4ForCausalLM(config, num_mtp_heads=2, return_mtp=True, return_hidden=True)
    model_fused.load_state_dict(model_eager.state_dict(), strict=True)

    batch = collate(
        [
            TrainSample([4, 9, 15, 22, 31, 44, 58], [0, 0, 1, 1, 1, 1, 1]),
            TrainSample([2, 8, 13, 27, 39], [0, 1, 1, 1, 1]),
        ]
    )
    tensors = TensorBatch(batch, device="cpu")

    out_eager = model_eager(tensors)
    assert isinstance(out_eager, MTPOutput) and not out_eager.is_hidden
    assert len(out_eager.mtp_hidden) == 2 and out_eager.mtp_logits is not None
    loss_eager, diag_eager = mtp_sft_loss(out_eager, tensors, mtp_loss_coef=0.25)
    loss_eager.backward()

    out_fused = model_fused(tensors)
    assert isinstance(out_fused, MTPOutput) and out_fused.is_hidden
    assert out_fused.mtp_logits is None  # no full [B, T, V] MTP logits materialized!
    loss_fused, diag_fused = mtp_sft_loss(
        out_fused,
        tensors,
        head_weight=model_fused.head.weight,
        mtp_loss_coef=0.25,
    )
    loss_fused.backward()

    assert float((loss_eager - loss_fused).abs().item()) < 1e-5
    assert float((diag_eager["mtp_ce"] - diag_fused["mtp_ce"]).abs().item()) < 1e-5
    assert float(diag_eager["mtp_tokens"].item()) == float(diag_fused["mtp_tokens"].item())

    eager_params = dict(model_eager.named_parameters())
    for name, p_fused in model_fused.named_parameters():
        if p_fused.grad is None:
            continue
        p_eager = eager_params[name]
        assert p_eager.grad is not None
        diff = float((p_fused.grad - p_eager.grad).abs().max().item())
        assert diff < 1e-5, f"grad mismatch on {name}: {diff}"

    # Verify BaseTrainer integration reduces joint main + MTP loss over steps.
    trainer = BaseTrainer(model_fused, TrainerConfig(device="cpu", learning_rate=5e-3))
    m0 = trainer.train_step(
        batch,
        loss_fn=mtp_sft_loss,
        loss_kwargs={"head_weight": model_fused.head.weight, "mtp_loss_coef": 0.2},
    )
    m1 = trainer.train_step(
        batch,
        loss_fn=mtp_sft_loss,
        loss_kwargs={"head_weight": model_fused.head.weight, "mtp_loss_coef": 0.2},
    )
    assert "train/mtp_ce" in m0 and "train/mtp_tokens" in m0
    assert m1["train/loss"] < m0["train/loss"]


def test_mtp_sft_loss_strict_shift_isolates_prompt_padding_and_short_boundaries() -> None:
    """Prompt tokens (loss_mask==0), left/right padding, and short sequences never leak into MTP."""
    tp.manual_seed(19)
    vocab, hidden = 53, 16
    head_w = tp.randn((vocab, hidden), dtype=tp.float32, requires_grad=True)

    # Row 0: 3-token prompt [0,0,0], 3 target tokens [1,1,1], 2 right-pad [0,0].
    # Row 1: 2 left-pad tokens (attention_mask=0) + 1 prompt + 5 targets!
    # At k=1 (shift=2), t=1 in Row 1 has target t+2=3 (loss_mask=1), BUT origin t=1 is left-pad
    # (attention_mask[1, 1] == 0), so it MUST be excluded!
    raw_batch = collate(
        [
            TrainSample([10, 11, 12, 21, 22, 23], [0, 0, 0, 1, 1, 1]),
            TrainSample([1, 2, 30, 31, 32, 33, 34, 35], [0, 0, 0, 1, 1, 1, 1, 1]),
        ]
    )
    # Mark first two positions of Row 1 as left-padding in attention_mask.
    raw_batch.attention_mask[1][0] = 0
    raw_batch.attention_mask[1][1] = 0
    tensors = TensorBatch(raw_batch, device="cpu")
    bsz, seq_len = tensors.input_ids.shape

    main_h = tp.randn((bsz, seq_len, hidden), dtype=tp.float32, requires_grad=True)
    mtp_h1 = tp.randn((bsz, seq_len - 1, hidden), dtype=tp.float32, requires_grad=True)
    mtp_h2 = tp.randn((bsz, seq_len - 2, hidden), dtype=tp.float32, requires_grad=True)
    out = MTPOutput(main=main_h, mtp_hidden=(mtp_h1, mtp_h2), is_hidden=True)

    coef = 0.3
    loss, diag = mtp_sft_loss(out, tensors, head_weight=head_w, mtp_loss_coef=coef)

    # Hand-compute exact reference main CE and shifted MTP CEs for k=1 (shift=2) and k=2 (shift=3).
    ref_main, _ = sft_loss(F.linear(main_h.detach(), head_w.detach()), tensors)
    manual_depth_ces = []
    manual_mtp_tokens = 0
    for k, h_k in ((1, mtp_h1.detach()), (2, mtp_h2.detach())):
        shift = 1 + k
        valid_losses = []
        for b in range(bsz):
            for t in range(seq_len - shift):
                tgt_pos = t + shift
                mask_val = float(tensors.loss_mask[b, tgt_pos].item())
                window_ok = all(
                    float(tensors.attention_mask[b, t + off].item()) != 0.0
                    for off in range(shift + 1)
                )
                if mask_val > 0.0 and window_ok:
                    logits_bt = F.linear(h_k[b, t : t + 1], head_w.detach())
                    tgt_bt = tensors.input_ids[b, tgt_pos : tgt_pos + 1]
                    valid_losses.append(F.cross_entropy(logits_bt, tgt_bt, reduction="sum"))
                    manual_mtp_tokens += 1
        manual_depth_ces.append(sum(valid_losses) / len(valid_losses))

    expected_mtp_ce = (manual_depth_ces[0] + manual_depth_ces[1]) / 2.0
    expected_total = ref_main + coef * expected_mtp_ce
    assert float((loss.detach() - expected_total).abs().item()) < 1e-6
    assert float((diag["mtp_ce"] - expected_mtp_ce).abs().item()) < 1e-6
    assert int(diag["mtp_tokens"].item()) == manual_mtp_tokens

    # Gradients on masked/padded MTP rows (Row 0 t=0 -> prompt pos 2; Row 1 t=1 -> left-pad)
    # and trailing unused position h_k[:, -1] MUST be identically zero!
    loss.backward()
    assert mtp_h1.grad is not None and mtp_h2.grad is not None
    assert float(mtp_h1.grad[0, 0].abs().max().item()) == 0.0  # t=0 predicts prompt token pos 2
    assert float(mtp_h1.grad[0, 4].abs().max().item()) == 0.0  # t=4 predicts right-pad pos 6
    assert float(mtp_h1.grad[1, 1].abs().max().item()) == 0.0  # t=1 has left-padded origin
    assert float(mtp_h1.grad[:, -1].abs().max().item()) == 0.0  # boundary t = T - 2 has no t + 2
    assert float(mtp_h2.grad[:, -1].abs().max().item()) == 0.0  # boundary t = T - 3 has no t + 3

    # Short boundary sequence (T=2 -> shift=2 has 0 targets): finite zero MTP loss, zero NaNs.
    short_batch = TensorBatch(collate([TrainSample([3, 4], [0, 1])]), device="cpu")
    sh_main = tp.randn((1, 2, hidden), requires_grad=True)
    sh_mtp1 = tp.randn((1, 1, hidden), requires_grad=True)
    sh_loss, sh_diag = mtp_sft_loss(
        MTPOutput(main=sh_main, mtp_hidden=(sh_mtp1,), is_hidden=True),
        short_batch,
        head_weight=head_w.detach(),
        mtp_loss_coef=0.2,
    )
    sh_loss.backward()
    assert bool(tp.isfinite(sh_loss).all())
    assert float(sh_diag["mtp_ce"].item()) == 0.0
    assert int(sh_diag["mtp_tokens"].item()) == 0


def test_mtp_checkpoint_loading_qwen_sidecar_deepseek_inline_and_megainfer_parity(
    tmp_path: Path,
) -> None:
    """Verify Qwen mtp.safetensors sidecar & DeepSeek inline loading + MegaInfer forward parity."""
    from megainfer.contracts.rotary import RotaryCache
    from megainfer.kernels.bindings import bind_kernel_plan
    from megainfer.kernels.ops import KernelPolicy
    from megainfer.manifest.mtp import ManifestMultiTokenPredictor
    from megainfer.manifest.schema import ManifestMetadata
    from megainfer.runtime.batch import BatchPhase, ExecutionBatch
    from megainfer.runtime.cache import PagedKVCache

    tp.manual_seed(23)
    vocab, hidden, inter = 64, 32, 48
    heads, kv_heads, head_dim = 4, 2, 8
    s = 0.08

    # 1. Qwen / Qwen4 mtp.safetensors sidecar layout + MegaInfer ManifestMultiTokenPredictor parity!
    sidecar_dir = tmp_path / "qwen4_mtp_pkg"
    sidecar_dir.mkdir(parents=True, exist_ok=True)
    mtp_weights = {
        "mtp.pre_fc_norm_embedding.weight": tp.randn((hidden,)) * 0.05,
        "mtp.pre_fc_norm_hidden.weight": tp.randn((hidden,)) * 0.05,
        "mtp.fc.weight": tp.randn((hidden, 2 * hidden)) * s,
        "mtp.norm.weight": tp.randn((hidden,)) * 0.05,
        "mtp.layers.0.input_layernorm.weight": tp.randn((hidden,)) * 0.05,
        "mtp.layers.0.post_attention_layernorm.weight": tp.randn((hidden,)) * 0.05,
        "mtp.layers.0.self_attn.q_proj.weight": tp.randn((heads * head_dim, hidden)) * s,
        "mtp.layers.0.self_attn.k_proj.weight": tp.randn((kv_heads * head_dim, hidden)) * s,
        "mtp.layers.0.self_attn.v_proj.weight": tp.randn((kv_heads * head_dim, hidden)) * s,
        "mtp.layers.0.self_attn.o_proj.weight": tp.randn((hidden, heads * head_dim)) * s,
        "mtp.layers.0.mlp.gate_proj.weight": tp.randn((inter, hidden)) * s,
        "mtp.layers.0.mlp.up_proj.weight": tp.randn((inter, hidden)) * s,
        "mtp.layers.0.mlp.down_proj.weight": tp.randn((hidden, inter)) * s,
    }
    tp.save(mtp_weights, sidecar_dir / "mtp.safetensors")

    q4_cfg = make_config(
        vocab_size=vocab,
        hidden_size=hidden,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        partial_rotary_factor=1.0,
    )
    q4_model = Qwen4ForCausalLM(q4_cfg, enable_mtp=False)
    rep = q4_model.load_mtp_weights(sidecar_dir)
    assert q4_model.mtp is not None and rep["stages"] == 1

    meta = ManifestMetadata(
        model_type="qwen4_moe_text",
        architecture="Qwen4ForCausalLM",
        vocab_size=vocab,
        hidden_size=hidden,
        num_layers=2,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        partial_rotary_factor=1.0,
        offset_rms_norm=True,
    )
    policy = KernelPolicy(use_triton=False)
    bindings = bind_kernel_plan(policy, device="cpu", dtype=tp.float32)
    rotary = RotaryCache(q4_cfg, device="cpu")
    serving_mtp = ManifestMultiTokenPredictor.from_checkpoint(
        sidecar_dir,
        meta,
        embed_weight=q4_model.embed.weight,
        lm_head_weight=q4_model.head.weight,
        rotary=rotary,
        device=tp.device("cpu"),
        dtype=tp.float32,
        kernel_policy=policy,
        kernel_bindings=bindings,
    )

    full_ids = tp.tensor([[5, 12, 19, 27, 33, 41]], dtype=tp.long)
    trunk_h = tp.randn((1, 6, hidden), dtype=tp.float32)
    train_mtp_h = q4_model.mtp(full_ids, trunk_h, embed_tokens=q4_model.embed)[0]

    step_ids = full_ids[0, 1:]  # [12, 19, 27, 33, 41]
    pos = tp.arange(5, dtype=tp.long)
    mtp_cache = PagedKVCache(
        num_layers=1,
        num_pages=4,
        page_size=4,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        dtype=tp.float32,
        device="cpu",
    )
    mtp_exec = ExecutionBatch(
        input_ids=step_ids,
        positions=pos,
        slot_mapping=pos,
        block_tables=tp.tensor([[0, 1]], dtype=tp.int32),
        sequence_lengths=tp.tensor([5], dtype=tp.int32),
        token_active=tp.ones(5, dtype=tp.bool),
        query_start_loc=(0, 5),
        query_lengths=(5,),
        context_lengths=(0,),
        phases=(BatchPhase.PREFILL,),
        page_size=4,
        sample_indices=tp.tensor([4], dtype=tp.long),
    )
    serving_mtp_h = serving_mtp(mtp_exec, trunk_h[0, :-1], mtp_cache)
    diff = float((train_mtp_h[0] - serving_mtp_h).abs().max().item())
    assert diff < 1e-5, f"MTP training vs MegaInfer serving diff={diff}"

    # Partial RoPE (0.25) on-the-fly path matches RotaryCache SSOT bit-for-bit.
    partial_cfg = make_config(
        vocab_size=vocab,
        hidden_size=hidden,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        partial_rotary_factor=0.25,
    )
    partial_model = Qwen4ForCausalLM(partial_cfg, enable_mtp=False)
    partial_model.load_mtp_weights(sidecar_dir)
    assert partial_model.mtp is not None
    partial_rotary = RotaryCache(partial_cfg, device="cpu")
    h_direct = partial_model.mtp(full_ids, trunk_h, embed_tokens=partial_model.embed)[0]
    h_cached = partial_model.mtp(
        full_ids, trunk_h, embed_tokens=partial_model.embed, rotary=partial_rotary
    )[0]
    assert float((h_direct - h_cached).abs().max().item()) < 1e-6

    # 2. DeepSeek-V3 / GLM inline layout (model.layers.{N}.{enorm, hnorm, eh_proj, packed})
    # + dedicated draft_lm_head case!
    ds_dir = tmp_path / "deepseek_inline_mtp"
    ds_dir.mkdir(parents=True, exist_ok=True)
    mp = "model.layers.2"
    ds_weights = {
        f"{mp}.enorm.weight": tp.ones((hidden,)),
        f"{mp}.hnorm.weight": tp.ones((hidden,)),
        f"{mp}.eh_proj.weight": tp.randn((hidden, 2 * hidden)) * s,
        f"{mp}.shared_head.norm.weight": tp.ones((hidden,)),
        f"{mp}.input_layernorm.weight": tp.ones((hidden,)),
        f"{mp}.post_attention_layernorm.weight": tp.ones((hidden,)),
        f"{mp}.self_attn.qkv_proj.weight": tp.randn(((heads + 2 * kv_heads) * head_dim, hidden))
        * s,
        f"{mp}.self_attn.o_proj.weight": tp.randn((hidden, heads * head_dim)) * s,
        f"{mp}.mlp.gate_up_proj.weight": tp.randn((2 * inter, hidden)) * s,
        f"{mp}.mlp.down_proj.weight": tp.randn((hidden, inter)) * s,
        f"{mp}.lm_head.weight": tp.randn((vocab, hidden)) * s,
    }
    tp.save(ds_weights, ds_dir / "model.safetensors")
    ds_head, ds_rep = MultiTokenPredictionHead.from_checkpoint(
        ds_dir,
        hidden_size=hidden,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        num_main_layers=2,
    )
    assert ds_rep["stages"] == 1
    assert ds_head.draft_lm_head is not None
    ds_out_h = ds_head(full_ids, trunk_h, embed_tokens=q4_model.embed)[0]
    ds_logits = ds_head.compute_logits(ds_out_h)
    assert tuple(ds_logits.shape) == (1, 5, vocab)


# -- Deliverable 3: Accelerated GenericTrainingGatedDeltaNet ---------------


@pytest.mark.parametrize("gate_type", ["silu", "sigmoid"])
def test_generic_training_gated_deltanet_chunked_matches_recurrent_forward_and_grads(
    gate_type: str,
) -> None:
    """Chunked GenericTrainingGatedDeltaNet matches step-by-step recurrence within atol <= 1e-4."""
    tp.manual_seed(29)
    geom = CausalLMGeometry(
        model_type="qwen3_5_text",
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        layer_types=("linear_attention", "linear_attention", "full_attention"),
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        gdn_output_gate_type=gate_type,
        attn_output_gate=True,
        offset_rms_norm=True,
    )
    # Non-multiple seq_len=19 with chunk_size=8 exercises chunk padding + multi-chunk carry!
    gdn_chunked = GenericTrainingGatedDeltaNet(geom, chunk_size=8, device="cpu", dtype=tp.float32)
    with tp.no_grad():
        gdn_chunked.A_log.copy_(tp.randn_like(gdn_chunked.A_log) * 0.3 - 0.5)
        gdn_chunked.dt_bias.copy_(tp.randn_like(gdn_chunked.dt_bias) * 0.2 + 0.1)
    gdn_recur = GenericTrainingGatedDeltaNet(geom, chunk_size=8, device="cpu", dtype=tp.float32)
    gdn_recur.load_state_dict(gdn_chunked.state_dict(), strict=True)

    rotary = gdn_chunked  # unused by linear attention
    pos = tp.zeros((2, 19), dtype=tp.long)
    mask = tp.ones((2, 19), dtype=tp.long)
    x_chunk = tp.randn((2, 19, geom.hidden_size), dtype=tp.float32, requires_grad=True)
    x_recur = tp.tensor(x_chunk.detach().numpy(), dtype=tp.float32, requires_grad=True)

    out_chunk = gdn_chunked(x_chunk, rotary, pos, mask, use_chunked=True)  # type: ignore[arg-type]
    out_recur = gdn_recur(x_recur, rotary, pos, mask, use_chunked=False)  # type: ignore[arg-type]

    fwd_diff = float((out_chunk - out_recur).abs().max().item())
    assert fwd_diff <= 1e-4, f"chunked vs recurrent forward max diff={fwd_diff}"

    weights = tp.randn_like(out_chunk)
    (out_chunk * weights).sum().backward()
    (out_recur * weights).sum().backward()

    assert x_chunk.grad is not None and x_recur.grad is not None
    x_grad_diff = float((x_chunk.grad - x_recur.grad).abs().max().item())
    assert x_grad_diff <= 1e-4, f"input grad diff={x_grad_diff}"

    recur_params = dict(gdn_recur.named_parameters())
    for name, p_chunk in gdn_chunked.named_parameters():
        assert p_chunk.grad is not None
        p_rec = recur_params[name]
        assert p_rec.grad is not None
        gdiff = float((p_chunk.grad - p_rec.grad).abs().max().item())
        assert gdiff <= 1e-4, f"param {name} grad diff={gdiff}"

    # Full Qwen3.5/3.8 hybrid GenericCausalLMForTraining + MTP step via BaseTrainer.
    if gate_type == "silu":
        hybrid = GenericCausalLMForTraining(
            geom,
            num_mtp_heads=1,
            return_mtp=True,
            return_hidden=True,
            device="cpu",
            dtype=tp.float32,
        )
        trainer = BaseTrainer(hybrid, TrainerConfig(device="cpu", learning_rate=5e-3))
        batch = collate([TrainSample([1, 5, 9, 13, 17, 21, 25], [0, 0, 1, 1, 1, 1, 1])])
        metrics = trainer.train_step(
            batch,
            loss_fn=mtp_sft_loss,
            loss_kwargs={"head_weight": hybrid.output_head_weight, "mtp_loss_coef": 0.1},
        )
        assert metrics["train/loss"] > 0.0 and metrics["train/mtp_ce"] > 0.0


def test_qwen4_ple_mtp_zero_serving_or_torch_import() -> None:
    """Subprocess check: Qwen4 PLE + MTP runs purely on tensorplay with zero megainfer/torch."""
    code = (
        "import sys, tensorplay as tp\n"
        "from megatrain import mtp_sft_loss\n"
        "from megatrain.models.qwen4 import Qwen4ForCausalLM, Qwen4TextConfig\n"
        "assert 'megainfer' not in sys.modules\n"
        "assert 'torch' not in sys.modules\n"
        "print('QWEN4_ISOLATION_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "QWEN4_ISOLATION_OK" in proc.stdout
