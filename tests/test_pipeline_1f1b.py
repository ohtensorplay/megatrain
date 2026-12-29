# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Exact numerical & gradient parity tests for 2-Stage 1F1B pipeline and O(chunk) linear CE."""

from __future__ import annotations

import math
import subprocess
import sys

import pytest
import tensorplay as tp
import tensorplay.nn.functional as F
from mega_spec.geometry import CausalLMGeometry

from megatrain import (
    StagePlacement,
    TensorBatch,
    TrainSample,
    apo_zero_loss,
    collate,
    collate_preferences_paired,
    run_two_stage_1f1b,
    sequence_logprobs,
    sequence_logprobs_with_head,
    sft_loss,
    sft_loss_with_head,
    simpo_loss,
    supports_two_stage_1f1b,
)
from megatrain.chat_data import PreferenceSample
from megatrain.lora import LoraConfig, inject_lora
from megatrain.models.generic_causal_lm import GenericCausalLMForTraining


def _make_hybrid_two_stage_model(
    seed: int = 17, *, gc_stride: int = 0
) -> GenericCausalLMForTraining:
    """Build a 4-layer hybrid GDN + Full-Attn model with 2-stage placement + LoRA."""
    tp.manual_seed(seed)
    cfg = CausalLMGeometry(
        model_type="qwen3_5_text",
        vocab_size=48,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        layer_types=("linear_attention", "full_attention", "linear_attention", "full_attention"),
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        attn_output_gate=True,
        qk_norm=True,
        offset_rms_norm=True,
    )
    placement = StagePlacement(("cpu", "cpu"), boundaries=(2,))
    model = GenericCausalLMForTraining(
        cfg,
        dtype=tp.float32,
        stage_placement=placement,
    )
    lora_state = inject_lora(
        model,
        LoraConfig(
            r=4,
            lora_alpha=4,
            target_modules=(
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "in_proj_qkv",
                "in_proj_z",
                "out_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ),
        ),
    )
    # Non-zero lora_B so gradients flow through both Stage 0 and Stage 1 LoRA A & B on step 0.
    with tp.no_grad():
        for layer in lora_state.layers.values():
            layer.lora_B.copy_(tp.randn_like(layer.lora_B) * 0.05)

    if gc_stride > 0:
        model.enable_gradient_checkpointing(True, stride=gc_stride)
    else:
        model.enable_gradient_checkpointing(False)
    model.train()
    return model


@pytest.mark.parametrize("gc_stride", [0, 2])
def test_two_stage_1f1b_sft_exact_gradient_parity(gc_stride: int) -> None:
    """2-Stage 1F1B SFT matches sequential grad_accum=4 gradients to < 1e-5."""
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, megatrain; "
            "from megatrain import run_two_stage_1f1b, supports_two_stage_1f1b; "
            "assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, f"Zero-torch probe failed: {probe.stderr}"

    batches = [
        TensorBatch(
            collate(
                [
                    TrainSample(token_ids=[1, 2, 3, 4, 5, 6], loss_mask=[0, 0, 1, 1, 1, 1]),
                    TrainSample(token_ids=[7, 8, 9, 10], loss_mask=[0, 1, 1, 1]),
                ]
            ),
            device="cpu",
        ),
        TensorBatch(
            collate([TrainSample(token_ids=[3, 4, 5, 6, 7], loss_mask=[0, 0, 1, 1, 1])]),
            device="cpu",
        ),
        TensorBatch(
            collate(
                [
                    TrainSample(token_ids=[11, 12, 13, 14, 15], loss_mask=[0, 0, 1, 1, 1]),
                    TrainSample(token_ids=[16, 17, 18, 19, 20, 21], loss_mask=[0, 0, 0, 1, 1, 1]),
                ]
            ),
            device="cpu",
        ),
        # Include an edge-case microbatch with 0 active tokens (constant 0 loss, None grad).
        TensorBatch(
            collate([TrainSample(token_ids=[2, 3, 4, 5], loss_mask=[0, 0, 0, 0])]),
            device="cpu",
        ),
    ]

    model_seq = _make_hybrid_two_stage_model(seed=42, gc_stride=gc_stride)
    model_1f1b = _make_hybrid_two_stage_model(seed=42, gc_stride=gc_stride)
    assert supports_two_stage_1f1b(model_1f1b)

    inv_accum = 1.0 / float(len(batches))
    hw_seq = model_seq.output_head_weight
    seq_losses: list[float] = []
    for tb in batches:
        hidden = model_seq(tb, return_hidden=True, return_mtp=False)
        loss_t, _ = sft_loss_with_head(hidden, tb, hw_seq, ce_chunk_tokens=3)
        seq_losses.append(float(loss_t.detach()))
        (loss_t * inv_accum).backward()

    hw_1f1b = model_1f1b.output_head_weight

    def _sft_loss_fn(hidden_s1: tp.Tensor, tb: TensorBatch) -> tuple[tp.Tensor, tp.Tensor]:
        loss_t, _ = sft_loss_with_head(hidden_s1, tb, hw_1f1b, ce_chunk_tokens=3)
        return loss_t * inv_accum, loss_t.detach()

    outs = run_two_stage_1f1b(
        model_1f1b,
        batches,
        _sft_loss_fn,
        return_hidden=True,
        return_mtp=False,
    )
    pipe_losses = [float(raw_det) for _, raw_det in outs]

    for sl, pl in zip(seq_losses, pipe_losses, strict=True):
        assert math.isclose(sl, pl, abs_tol=1e-5, rel_tol=1e-5)

    checked = 0
    for (name, p_seq), (_, p_pipe) in zip(
        model_seq.named_parameters(), model_1f1b.named_parameters(), strict=True
    ):
        if not p_seq.requires_grad:
            continue
        assert p_seq.grad is not None and p_pipe.grad is not None, name
        assert tp.allclose(p_pipe.grad, p_seq.grad, atol=1e-5, rtol=1e-4), name
        checked += 1
    assert checked > 0


def test_two_stage_1f1b_apo_zero_and_simpo_exact_gradient_parity() -> None:
    """2-Stage 1F1B APO-zero + SimPO matches sequential paired grad_accum to < 1e-5."""
    pairs = [
        PreferenceSample(
            chosen=TrainSample(token_ids=[1, 2, 3, 4, 5, 6, 7], loss_mask=[0, 0, 0, 1, 1, 1, 1]),
            rejected=TrainSample(token_ids=[1, 2, 3, 8, 9], loss_mask=[0, 0, 0, 1, 1]),
        ),
        PreferenceSample(
            chosen=TrainSample(token_ids=[4, 5, 6, 7, 8], loss_mask=[0, 0, 1, 1, 1]),
            rejected=TrainSample(token_ids=[4, 5, 10, 11, 12, 13], loss_mask=[0, 0, 1, 1, 1, 1]),
        ),
        PreferenceSample(
            chosen=TrainSample(token_ids=[2, 3, 14, 15, 16], loss_mask=[0, 0, 1, 1, 1]),
            rejected=TrainSample(token_ids=[2, 3, 17, 18, 19, 20], loss_mask=[0, 0, 1, 1, 1, 1]),
        ),
        PreferenceSample(
            chosen=TrainSample(token_ids=[6, 7, 21, 22, 23, 24], loss_mask=[0, 0, 1, 1, 1, 1]),
            rejected=TrainSample(token_ids=[6, 7, 25, 26], loss_mask=[0, 0, 1, 1]),
        ),
    ]
    # Two microbatches of 2 pairs each (B=4 sequences per microbatch).
    tb_mbs = [
        TensorBatch(collate_preferences_paired(pairs[0:2]), device="cpu"),
        TensorBatch(collate_preferences_paired(pairs[2:4]), device="cpu"),
    ]
    weights = [0.6, 0.4]

    # Precompute frozen ref logps with perturbed baseline so step-0 APO deltas are non-zero.
    model_seq = _make_hybrid_two_stage_model(seed=101, gc_stride=0)
    model_pipe = _make_hybrid_two_stage_model(seed=101, gc_stride=0)
    ref_list: list[tuple[tp.Tensor, tp.Tensor]] = []
    with tp.no_grad():
        for tb in tb_mbs:
            h = model_seq(tb, return_hidden=True, return_mtp=False)
            s_all, _, _ = sequence_logprobs_with_head(
                h, tb, model_seq.output_head_weight, ce_chunk_tokens=4
            )
            ref_list.append((s_all[:2].detach() - 0.5, s_all[2:].detach() + 0.3))

    for mode in ("apo_zero", "simpo"):
        for m in (model_seq, model_pipe):
            for p in m.parameters():
                p.grad = None

        # Sequential reference
        seq_losses = []
        for idx, (tb, w) in enumerate(zip(tb_mbs, weights, strict=True)):
            h = model_seq(tb, return_hidden=True, return_mtp=False)
            s_all, _, m_all = sequence_logprobs_with_head(
                h, tb, model_seq.output_head_weight, ce_chunk_tokens=4
            )
            if mode == "apo_zero":
                ref_c, ref_r = ref_list[idx]
                p_loss, _ = apo_zero_loss(s_all[:2], s_all[2:], ref_c, ref_r, beta=0.1)
                loss = p_loss + 0.05 * (-m_all[:2]).mean()
            else:
                p_loss, _ = simpo_loss(m_all[:2], m_all[2:], beta=2.0, gamma=0.5)
                loss = p_loss + 0.15 * (-m_all[:2]).mean()
            seq_losses.append(float(loss.detach()))
            (loss * w).backward()

        # 1F1B pipeline
        meta = {id(tb): (idx, w) for idx, (tb, w) in enumerate(zip(tb_mbs, weights, strict=True))}

        def _pref_loss_fn(
            h_s1: tp.Tensor, tb: TensorBatch, _meta=meta, _mode=mode
        ) -> tuple[tp.Tensor, tp.Tensor]:
            idx, w = _meta[id(tb)]
            s_all, _, m_all = sequence_logprobs_with_head(
                h_s1, tb, model_pipe.output_head_weight, ce_chunk_tokens=4
            )
            if _mode == "apo_zero":
                ref_c, ref_r = ref_list[idx]
                p_loss, _ = apo_zero_loss(s_all[:2], s_all[2:], ref_c, ref_r, beta=0.1)
                loss = p_loss + 0.05 * (-m_all[:2]).mean()
            else:
                p_loss, _ = simpo_loss(m_all[:2], m_all[2:], beta=2.0, gamma=0.5)
                loss = p_loss + 0.15 * (-m_all[:2]).mean()
            return loss * w, loss.detach()

        outs = run_two_stage_1f1b(
            model_pipe, tb_mbs, _pref_loss_fn, return_hidden=True, return_mtp=False
        )
        pipe_losses = [float(raw_det) for _, raw_det in outs]
        for sl, pl in zip(seq_losses, pipe_losses, strict=True):
            assert math.isclose(sl, pl, abs_tol=1e-5, rel_tol=1e-5), mode

        for (name, p_seq), (_, p_pipe) in zip(
            model_seq.named_parameters(), model_pipe.named_parameters(), strict=True
        ):
            if not p_seq.requires_grad:
                continue
            assert p_seq.grad is not None and p_pipe.grad is not None, (mode, name)
            assert tp.allclose(p_pipe.grad, p_seq.grad, atol=1e-5, rtol=1e-4), (mode, name)


@pytest.mark.parametrize("train_head", [False, True])
def test_chunked_linear_ce_exact_parity_with_bias_and_frozen_or_trainable_head(
    train_head: bool,
) -> None:
    """O(chunk) custom autograd _ChunkedLinearCrossEntropy matches unchunked F.linear+CE exactly."""
    tp.manual_seed(321)
    vocab, hidden_dim = 40, 12
    samples = [
        TrainSample(token_ids=[1, 2, 3, 4, 5, 6, 7], loss_mask=[0, 1, 1, 1, 1, 1, 1]),
        TrainSample(token_ids=[8, 9, 10, 11, 12], loss_mask=[0, 0, 1, 1, 1]),
    ]
    tb = TensorBatch(collate(samples), device="cpu")

    h_ref = tp.randn(2, 7, hidden_dim, requires_grad=True)
    w_ref = tp.randn(vocab, hidden_dim, requires_grad=train_head)
    b_ref = tp.randn(vocab, requires_grad=train_head)
    l_ref, _ = sft_loss(F.linear(h_ref, w_ref, b_ref), tb)
    l_ref.backward()

    h_got = h_ref.detach().clone().requires_grad_(True)
    w_got = w_ref.detach().clone().requires_grad_(train_head)
    b_got = b_ref.detach().clone().requires_grad_(train_head)
    l_got, _ = sft_loss_with_head(h_got, tb, w_got, head_bias=b_got, ce_chunk_tokens=3)
    l_got.backward()

    assert math.isclose(float(l_got.detach()), float(l_ref.detach()), abs_tol=1e-5)
    assert tp.allclose(h_got.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
    if train_head:
        assert w_got.grad is not None and w_ref.grad is not None
        assert b_got.grad is not None and b_ref.grad is not None
        assert tp.allclose(w_got.grad, w_ref.grad, atol=1e-5, rtol=1e-5)
        assert tp.allclose(b_got.grad, b_ref.grad, atol=1e-5, rtol=1e-5)
    else:
        assert w_got.grad is None and b_got.grad is None

    # Also verify sequence_logprobs_with_head with small chunk size
    h2_ref = h_ref.detach().clone().requires_grad_(True)
    w2_ref = w_ref.detach().clone().requires_grad_(train_head)
    s_ref, _, m_ref = sequence_logprobs(F.linear(h2_ref, w2_ref), tb.input_ids, tb.loss_mask)
    m_ref.sum().backward()

    h2_got = h_ref.detach().clone().requires_grad_(True)
    w2_got = w_ref.detach().clone().requires_grad_(train_head)
    s_got, _, m_got = sequence_logprobs_with_head(h2_got, tb, w2_got, ce_chunk_tokens=3)
    m_got.sum().backward()

    assert tp.allclose(s_got, s_ref, atol=1e-5, rtol=1e-5)
    assert tp.allclose(h2_got.grad, h2_ref.grad, atol=1e-5, rtol=1e-5)
    if train_head:
        assert tp.allclose(w2_got.grad, w2_ref.grad, atol=1e-5, rtol=1e-5)
