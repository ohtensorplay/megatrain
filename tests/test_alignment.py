# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for megaTrain reference-free and preference alignment objectives."""

from __future__ import annotations

import tensorplay as tp
import tensorplay.nn as nn

from megatrain.alignment import (
    ALIGNMENT_LOSS_TYPES,
    apo_down_loss,
    apo_zero_loss,
    dpo_loss,
    kto_loss,
    orpo_loss,
    preference_step,
    sequence_logprobs,
    simpo_loss,
)
from megatrain.batch import TrainSample
from megatrain.chat_data import PreferenceSample, collate_preferences


class _ToyLM(nn.Module):
    def __init__(self, vocab: int = 16, hidden: int = 8) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)
        self.head = nn.Linear(hidden, vocab)

    def forward(self, input_ids: tp.Tensor) -> tp.Tensor:
        return self.head(self.emb(input_ids))


def test_sequence_logprobs_sums_only_loss_masked_tokens() -> None:
    tp.manual_seed(42)
    b, seq_len, v = 2, 5, 8
    logits = tp.randn(b, seq_len, v, requires_grad=True)
    input_ids = tp.tensor([[1, 2, 3, 4, 5], [1, 2, 0, 0, 0]], dtype=tp.long)
    # Mask out prompt token (col 0) and padding tokens
    loss_mask = tp.tensor([[0, 1, 1, 1, 1], [0, 1, 0, 0, 0]], dtype=tp.float32)

    sum_logps, lengths, mean_logps = sequence_logprobs(logits, input_ids, loss_mask)
    assert sum_logps.shape == (b,)
    assert lengths.tolist() == [4.0, 1.0]
    assert tp.allclose(mean_logps, sum_logps / lengths)

    # Gradient flows cleanly through sum_logps
    loss = sum_logps.sum()
    loss.backward()
    assert logits.grad is not None
    assert bool(logits.grad.isfinite().all())


def test_dpo_loss_sigmoid_and_ipo() -> None:
    chosen = tp.tensor([-2.0, -1.5])
    rejected = tp.tensor([-4.0, -1.0])

    loss_sig, diag_sig = dpo_loss(chosen, rejected, beta=0.1, loss_type="sigmoid")
    assert float(loss_sig) > 0.0
    assert "reward_accuracy" in diag_sig
    assert "chosen_reward" in diag_sig

    loss_ipo, diag_ipo = dpo_loss(chosen, rejected, beta=0.1, loss_type="ipo")
    assert float(loss_ipo) > 0.0

    # With reference model log-probabilities
    ref_c = tp.tensor([-2.1, -1.6])
    ref_r = tp.tensor([-3.8, -1.1])
    loss_ref, _ = dpo_loss(
        chosen, rejected, ref_chosen_logps=ref_c, ref_rejected_logps=ref_r, beta=0.1
    )
    assert float(loss_ref) > 0.0


def test_orpo_loss_reference_free() -> None:
    chosen_sft = tp.tensor(1.25, requires_grad=True)
    chosen_mean_logp = tp.tensor([-0.5, -0.8], requires_grad=True)
    rejected_mean_logp = tp.tensor([-2.1, -1.9], requires_grad=True)

    loss, diag = orpo_loss(chosen_sft, chosen_mean_logp, rejected_mean_logp, lambda_or=0.1)
    assert float(loss) > float(chosen_sft)
    assert diag["reward_accuracy"].item() == 1.0

    loss.backward()
    assert chosen_sft.grad is not None
    assert chosen_mean_logp.grad is not None


def test_simpo_loss_with_target_margin() -> None:
    chosen_mean_logp = tp.tensor([-0.4, -0.6])
    rejected_mean_logp = tp.tensor([-1.8, -1.5])

    loss, diag = simpo_loss(chosen_mean_logp, rejected_mean_logp, beta=2.0, gamma=0.5)
    assert float(loss) > 0.0
    assert "reward_margin" in diag
    assert diag["reward_accuracy"].item() == 1.0


def test_kto_loss_unpaired_feedback() -> None:
    policy_logps = tp.tensor([-4.0, -12.0, -3.5, -15.0])
    policy_lens = tp.tensor([4.0, 6.0, 3.0, 5.0])
    desirable = tp.tensor([1.0, 0.0, 1.0, 0.0])

    loss, diag = kto_loss(policy_logps, policy_lens, desirable, beta=0.2)
    assert float(loss) > 0.0
    assert "loss_desirable" in diag
    assert "loss_undesirable" in diag


def test_preference_step_end_to_end() -> None:
    tp.manual_seed(42)
    model = _ToyLM(vocab=16, hidden=8)

    sample1 = PreferenceSample(
        chosen=TrainSample(token_ids=[1, 2, 3, 4], loss_mask=[0, 0, 1, 1]),
        rejected=TrainSample(token_ids=[1, 2, 5, 6], loss_mask=[0, 0, 1, 1]),
    )
    sample2 = PreferenceSample(
        chosen=TrainSample(token_ids=[1, 7, 8, 9], loss_mask=[0, 0, 1, 1]),
        rejected=TrainSample(token_ids=[1, 7, 10, 11], loss_mask=[0, 0, 1, 1]),
    )
    batch = collate_preferences([sample1, sample2])

    loss_orpo, diag_orpo = preference_step(model, batch, objective="orpo")
    assert float(loss_orpo) > 0.0
    loss_orpo.backward()

    loss_simpo, diag_simpo = preference_step(model, batch, objective="simpo")
    assert float(loss_simpo) > 0.0

    loss_dpo, diag_dpo = preference_step(model, batch, objective="dpo")
    assert float(loss_dpo) > 0.0


def test_sequence_logprobs_with_head_exact_parity_and_chunking() -> None:
    import tensorplay.nn.functional as F

    from megatrain.alignment import sequence_logprobs_with_head
    from megatrain.batch import collate
    from megatrain.losses import TensorBatch, sft_loss, sft_loss_with_head

    tp.manual_seed(123)
    vocab, hidden_dim = 32, 12
    samples = [
        TrainSample(token_ids=[1, 2, 3, 4, 5, 6], loss_mask=[0, 0, 1, 1, 1, 1]),
        TrainSample(token_ids=[7, 8, 9, 10], loss_mask=[0, 1, 1, 0]),
        TrainSample(token_ids=[11, 12, 13], loss_mask=[0, 0, 0]),
    ]
    tb = TensorBatch(collate(samples), device="cpu")
    assert tb.right_padded_only is True

    hidden_ref = tp.randn(3, 6, hidden_dim, requires_grad=True)
    head_ref = tp.randn(vocab, hidden_dim, requires_grad=True)
    logits_ref = F.linear(hidden_ref, head_ref)
    sum_ref, len_ref, mean_ref = sequence_logprobs(logits_ref, tb.input_ids, tb.loss_mask)
    (mean_ref.sum()).backward()

    hidden_got = hidden_ref.detach().clone().requires_grad_(True)
    head_got = head_ref.detach().clone().requires_grad_(True)
    sum_got, len_got, mean_got = sequence_logprobs_with_head(
        hidden_got, tb, head_got, ce_chunk_tokens=2
    )
    (mean_got.sum()).backward()

    assert tp.allclose(sum_got, sum_ref, atol=1e-5, rtol=1e-5)
    assert tp.allclose(len_got, len_ref, atol=1e-6)
    assert tp.allclose(mean_got, mean_ref, atol=1e-5, rtol=1e-5)
    assert tp.allclose(hidden_got.grad, hidden_ref.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(head_got.grad, head_ref.grad, atol=1e-5, rtol=1e-5)

    # Also verify active-token filtered sft_loss_with_head matches sft_loss
    h2_ref = hidden_ref.detach().clone().requires_grad_(True)
    w2_ref = head_ref.detach().clone().requires_grad_(True)
    l_ref, d_ref = sft_loss(F.linear(h2_ref, w2_ref), tb)
    l_ref.backward()

    h2_got = hidden_ref.detach().clone().requires_grad_(True)
    w2_got = head_ref.detach().clone().requires_grad_(True)
    l_got, d_got = sft_loss_with_head(h2_got, tb, w2_got, ce_chunk_tokens=2)
    l_got.backward()

    assert abs(float(l_got.detach()) - float(l_ref.detach())) <= 1e-5
    assert float(d_got["tokens"]) == float(d_ref["tokens"])
    assert tp.allclose(h2_got.grad, h2_ref.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(w2_got.grad, w2_ref.grad, atol=1e-5, rtol=1e-5)


def test_tensor_batch_right_padded_only_detection() -> None:
    from megatrain.batch import TrainBatch
    from megatrain.losses import TensorBatch

    # Valid pure right-padding
    tb_ok = TensorBatch(
        TrainBatch(
            input_ids=[[1, 2, 3, 0], [4, 5, 0, 0]],
            attention_mask=[[1, 1, 1, 0], [1, 1, 0, 0]],
            loss_mask=[[0, 1, 1, 0], [0, 1, 0, 0]],
            position_ids=[[0, 1, 2, 0], [0, 1, 0, 0]],
            cu_seqlens=[0, 3, 5],
            max_len=4,
        )
    )
    assert tb_ok.all_attended is False
    assert tb_ok.right_padded_only is True

    # Left-padding must NOT set right_padded_only
    tb_left = TensorBatch(
        TrainBatch(
            input_ids=[[0, 0, 1, 2]],
            attention_mask=[[0, 0, 1, 1]],
            loss_mask=[[0, 0, 0, 1]],
            position_ids=[[0, 0, 0, 1]],
            cu_seqlens=[0, 2],
            max_len=4,
        )
    )
    assert tb_left.right_padded_only is False

    # Loss mask non-zero on pad position must NOT set right_padded_only
    tb_bad_loss = TensorBatch(
        TrainBatch(
            input_ids=[[1, 2, 0, 0]],
            attention_mask=[[1, 1, 0, 0]],
            loss_mask=[[0, 1, 1, 0]],
            position_ids=[[0, 1, 0, 0]],
            cu_seqlens=[0, 2],
            max_len=4,
        )
    )
    assert tb_bad_loss.right_padded_only is False

    # Mismatched loss_mask width (e.g. dLLM PURL/ReMARL/TIPS canvas masks) must not raise
    tb_dllm = TensorBatch(
        TrainBatch(
            input_ids=[[1, 2, 3, 4, 5, 6]],
            attention_mask=[[1, 1, 1, 1, 1, 1]],
            loss_mask=[[1, 0, 1]],
            position_ids=[[0, 1, 2, 3, 4, 5]],
            cu_seqlens=[0, 6],
            max_len=6,
        )
    )
    assert tb_dllm.right_padded_only is False
    assert tb_dllm.active_targets() is None


def test_hybrid_qwen35_paired_simpo_exact_grad_parity() -> None:
    """Paired single-forward SimPO+NLL on hybrid GDN+FullAttn LoRA matches 2-pass exactly."""
    from mega_spec.geometry import CausalLMGeometry

    from megatrain.alignment import sequence_logprobs_with_head
    from megatrain.chat_data import collate_preferences_paired
    from megatrain.lora import LoraConfig, inject_lora
    from megatrain.losses import TensorBatch, sft_loss
    from megatrain.models.generic_causal_lm import GenericCausalLMForTraining

    tp.manual_seed(77)
    cfg = CausalLMGeometry(
        model_type="qwen3_5_text",
        vocab_size=48,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        layer_types=("linear_attention", "full_attention"),
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        attn_output_gate=True,
        qk_norm=True,
        offset_rms_norm=True,
    )
    model = GenericCausalLMForTraining(cfg, device="cpu", dtype=tp.float32)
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
    # Initialize lora_B non-zero so gradients flow through both A and B on step 0
    with tp.no_grad():
        for layer in lora_state.layers.values():
            layer.lora_B.copy_(tp.randn_like(layer.lora_B) * 0.05)

    model.enable_gradient_checkpointing(True, stride=1)
    model.train()

    # Unequal chosen/rejected lengths exercise right-padded causal fast path in both GDN & FullAttn
    pair1 = PreferenceSample(
        chosen=TrainSample(token_ids=[1, 2, 3, 4, 5, 6, 7], loss_mask=[0, 0, 0, 1, 1, 1, 1]),
        rejected=TrainSample(token_ids=[1, 2, 3, 8, 9], loss_mask=[0, 0, 0, 1, 1]),
    )
    pair2 = PreferenceSample(
        chosen=TrainSample(token_ids=[4, 5, 6, 7, 8], loss_mask=[0, 0, 1, 1, 1]),
        rejected=TrainSample(token_ids=[4, 5, 10, 11, 12, 13], loss_mask=[0, 0, 1, 1, 1, 1]),
    )

    # Reference: two separate B=1 forwards per pair with full logits + sft_loss
    ref_losses = []
    for p in (pair1, pair2):
        pb = collate_preferences([p])
        tb_c = TensorBatch(pb.chosen, device="cpu")
        tb_r = TensorBatch(pb.rejected, device="cpu")
        lc = model(tb_c, return_hidden=False, return_mtp=False)
        lr = model(tb_r, return_hidden=False, return_mtp=False)
        _, _, mc = sequence_logprobs(lc, tb_c.input_ids, tb_c.loss_mask)
        _, _, mr = sequence_logprobs(lr, tb_r.input_ids, tb_r.loss_mask)
        nll, _ = sft_loss(lc, tb_c)
        pl, _ = simpo_loss(mc, mr, beta=2.0, gamma=0.5)
        loss = pl + 0.15 * nll
        ref_losses.append(float(loss.detach()))
        (loss * 0.5).backward()

    ref_grads = {
        name: param.grad.clone()
        for name, param in model.named_parameters()
        if param.requires_grad and param.grad is not None
    }
    assert len(ref_grads) == len(lora_state.layers) * 2
    for param in model.parameters():
        param.grad = None

    # Optimized: single concatenated B=4 forward + active-token sequence_logprobs_with_head
    tb_pair = TensorBatch(collate_preferences_paired([pair1, pair2]), device="cpu")
    assert tb_pair.right_padded_only is True
    hidden = model(tb_pair, return_hidden=True, return_mtp=False)
    _, _, mean_all = sequence_logprobs_with_head(
        hidden, tb_pair, model.output_head_weight, ce_chunk_tokens=4
    )
    mean_c, mean_r = mean_all[:2], mean_all[2:]
    pl_opt, _ = simpo_loss(mean_c, mean_r, beta=2.0, gamma=0.5)
    loss_opt = pl_opt + 0.15 * (-mean_c).mean()
    loss_opt.backward()

    assert abs(float(loss_opt.detach()) - (sum(ref_losses) / 2.0)) <= 1e-5
    for name, ref_g in ref_grads.items():
        got_g = dict(model.named_parameters())[name].grad
        assert got_g is not None, name
        assert tp.allclose(got_g, ref_g, atol=1e-5, rtol=1e-4), name


def test_apo_zero_loss_gradient_signs_no_likelihood_displacement_and_zero_torch() -> None:
    import math
    import subprocess
    import sys

    import pytest

    import megatrain

    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, megatrain; "
            "from megatrain.alignment import apo_zero_loss, apo_down_loss; "
            "assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, f"Zero-torch probe failed: {probe.stderr}"
    assert "apo_zero" in ALIGNMENT_LOSS_TYPES
    assert "apo_down" in ALIGNMENT_LOSS_TYPES
    assert megatrain.apo_zero_loss is apo_zero_loss
    assert megatrain.apo_down_loss is apo_down_loss

    # Verify across positive, zero, and negative deltas that chosen ALWAYS moves UP
    # (dL/d_chosen < 0) and rejected ALWAYS moves DOWN (dL/d_rejected > 0) — zero
    # Likelihood Displacement regardless of margin or negative drift.
    chosen = tp.tensor([-10.0, -12.0, -15.0], dtype=tp.float32, requires_grad=True)
    rejected = tp.tensor([-14.0, -12.0, -11.0], dtype=tp.float32, requires_grad=True)
    ref_c = tp.tensor([-11.0, -12.0, -13.0], dtype=tp.float32)
    ref_r = tp.tensor([-12.0, -12.0, -13.0], dtype=tp.float32)

    beta = 0.1
    loss, diag = apo_zero_loss(chosen, rejected, ref_c, ref_r, beta=beta)
    expected_terms = [
        -(1.0 / (1.0 + math.exp(-beta * (c - rc)))) + (1.0 / (1.0 + math.exp(-beta * (r - rr))))
        for c, r, rc, rr in zip(
            [-10.0, -12.0, -15.0],
            [-14.0, -12.0, -11.0],
            [-11.0, -12.0, -13.0],
            [-12.0, -12.0, -13.0],
            strict=True,
        )
    ]
    assert math.isclose(float(loss.detach()), sum(expected_terms) / 3.0, abs_tol=1e-6)
    expected_keys = {
        "loss",
        "chosen_reward",
        "rejected_reward",
        "reward_margin",
        "reward_accuracy",
        "chosen_delta",
        "rejected_delta",
    }
    assert expected_keys <= set(diag)
    assert math.isclose(float(diag["chosen_delta"]), (1.0 + 0.0 - 2.0) / 3.0, abs_tol=1e-6)
    assert math.isclose(float(diag["rejected_delta"]), (-2.0 + 0.0 + 2.0) / 3.0, abs_tol=1e-6)
    assert math.isclose(float(diag["reward_accuracy"]), 1.0 / 3.0, abs_tol=1e-6)

    loss.backward()
    assert chosen.grad is not None and rejected.grad is not None
    assert all(g < 0.0 for g in chosen.grad.tolist()), f"chosen must move UP: {chosen.grad}"
    assert all(g > 0.0 for g in rejected.grad.tolist()), f"rejected must move DOWN: {rejected.grad}"

    # BF16 inputs must upcast cleanly to float32 without NaN or catastrophic cancellation.
    c_bf16 = tp.tensor([-250.0, -180.0], dtype=tp.bfloat16, requires_grad=True)
    r_bf16 = tp.tensor([-260.0, -175.0], dtype=tp.bfloat16, requires_grad=True)
    rc_bf16 = tp.tensor([-252.0, -180.0], dtype=tp.bfloat16)
    rr_bf16 = tp.tensor([-258.0, -176.0], dtype=tp.bfloat16)
    l_bf16, _ = apo_zero_loss(c_bf16, r_bf16, rc_bf16, rr_bf16, beta=0.1)
    assert math.isfinite(float(l_bf16.detach()))
    l_bf16.backward()
    assert c_bf16.grad is not None and bool(tp.isfinite(c_bf16.grad).all())
    assert r_bf16.grad is not None and bool(tp.isfinite(r_bf16.grad).all())

    with pytest.raises(ValueError, match="beta"):
        apo_zero_loss(chosen.detach(), rejected.detach(), ref_c, ref_r, beta=0.0)


def test_apo_down_loss_anchors_chosen_and_pushes_rejected_down() -> None:
    import math

    import pytest

    beta = 0.2
    # Case 1: At init (chosen_delta == 0, rejected_delta == 0):
    # dL/d_chosen == 0 (anchored!), dL/d_rejected > 0 (pushes rejected DOWN!).
    c0 = tp.tensor([-20.0], dtype=tp.float32, requires_grad=True)
    r0 = tp.tensor([-22.0], dtype=tp.float32, requires_grad=True)
    l0, d0 = apo_down_loss(c0, r0, tp.tensor([-20.0]), tp.tensor([-22.0]), beta=beta)
    assert math.isclose(float(l0.detach()), 0.0, abs_tol=1e-6)
    l0.backward()
    assert c0.grad is not None and r0.grad is not None
    assert math.isclose(float(c0.grad[0]), 0.0, abs_tol=1e-6)
    assert math.isclose(float(r0.grad[0]), 0.25 * beta, abs_tol=1e-6)
    assert {
        "chosen_reward",
        "rejected_reward",
        "reward_margin",
        "reward_accuracy",
        "chosen_delta",
        "rejected_delta",
    } <= set(d0)

    # Case 2: Margin holds (chosen anchored at 0, rejected already pushed down to -5):
    # rejected still pushed DOWN, and chosen stays gently anchored (|dL/d_c| < dL/d_r? Wait:
    # check exact derivative formula sigma'(r_w) - sigma'(r_w - r_l) and +sigma'(r_w - r_l) > 0).
    c1 = tp.tensor([-20.0], dtype=tp.float32, requires_grad=True)
    r1 = tp.tensor([-27.0], dtype=tp.float32, requires_grad=True)
    l1, d1 = apo_down_loss(c1, r1, tp.tensor([-20.0]), tp.tensor([-22.0]), beta=beta)
    expected_l1 = (1.0 / (1.0 + math.exp(0.0))) - (1.0 / (1.0 + math.exp(-beta * 5.0)))
    assert math.isclose(float(l1.detach()), expected_l1, abs_tol=1e-6)
    assert float(d1["reward_accuracy"]) == 1.0
    l1.backward()
    assert float(r1.grad[0]) > 0.0  # rejected strictly pushed DOWN

    # Case 3: Chosen slipped below rejected (chosen_delta=-4, rejected_delta=-1):
    # APO-down pulls chosen UP (grad < 0) while still pushing rejected DOWN (grad > 0).
    c2 = tp.tensor([-24.0], dtype=tp.float32, requires_grad=True)
    r2 = tp.tensor([-23.0], dtype=tp.float32, requires_grad=True)
    l2, _ = apo_down_loss(c2, r2, tp.tensor([-20.0]), tp.tensor([-22.0]), beta=beta)
    l2.backward()
    assert float(c2.grad[0]) < 0.0
    assert float(r2.grad[0]) > 0.0

    with pytest.raises(ValueError, match="beta"):
        apo_down_loss(c0.detach(), r0.detach(), tp.tensor([-20.0]), tp.tensor([-22.0]), beta=-0.1)


def test_preference_step_apo_zero_and_apo_down_parity_and_trajectory() -> None:
    import pytest

    tp.manual_seed(99)
    model = _ToyLM(vocab=16, hidden=8)
    s1 = PreferenceSample(
        chosen=TrainSample(token_ids=[1, 2, 3, 4, 5], loss_mask=[0, 0, 1, 1, 1]),
        rejected=TrainSample(token_ids=[1, 2, 6, 7], loss_mask=[0, 0, 1, 1]),
    )
    s2 = PreferenceSample(
        chosen=TrainSample(token_ids=[2, 3, 8, 9], loss_mask=[0, 0, 1, 1]),
        rejected=TrainSample(token_ids=[2, 3, 10, 11, 12], loss_mask=[0, 0, 1, 1, 1]),
    )
    batch = collate_preferences([s1, s2])

    with pytest.raises(ValueError, match="ref_chosen_logps"):
        preference_step(model, batch, objective="apo_zero")

    # Precompute frozen ref logps with zero extra model copy.
    from megatrain.losses import TensorBatch

    with tp.no_grad():
        tb_c = TensorBatch(batch.chosen)
        tb_r = TensorBatch(batch.rejected)
        ref_c, _, _ = sequence_logprobs(model(tb_c.input_ids), tb_c.input_ids, tb_c.loss_mask)
        ref_r, _, _ = sequence_logprobs(model(tb_r.input_ids), tb_r.input_ids, tb_r.loss_mask)

    # Check exact parity between preference_step and explicit two-pass apo_zero / apo_down.
    for obj, fn in (("apo_zero", apo_zero_loss), ("apo_down", apo_down_loss)):
        l_step, d_step = preference_step(
            model,
            batch,
            objective=obj,
            beta=0.1,
            ref_chosen_logps=ref_c,
            ref_rejected_logps=ref_r,
        )
        sc, _, _ = sequence_logprobs(model(tb_c.input_ids), tb_c.input_ids, tb_c.loss_mask)
        sr, _, _ = sequence_logprobs(model(tb_r.input_ids), tb_r.input_ids, tb_r.loss_mask)
        l_ref, d_ref = fn(sc, sr, ref_c, ref_r, beta=0.1)
        assert tp.allclose(l_step, l_ref, atol=1e-5, rtol=1e-5)
        assert tp.allclose(d_step["chosen_delta"], d_ref["chosen_delta"], atol=1e-5)
        assert tp.allclose(d_step["rejected_delta"], d_ref["rejected_delta"], atol=1e-5)

    # Run a few optimizer steps with APO-zero and verify NO Likelihood Displacement:
    # chosen_delta strictly rises (> 0) and rejected_delta strictly drops (< 0).
    opt = tp.optim.AdamW(list(model.parameters()), lr=5e-2)
    last_diag = {}
    for _ in range(5):
        opt.zero_grad()
        loss, last_diag = preference_step(
            model,
            batch,
            objective="apo_zero",
            beta=0.1,
            ref_chosen_logps=ref_c,
            ref_rejected_logps=ref_r,
        )
        loss.backward()
        opt.step()
    assert float(last_diag["chosen_delta"]) > 0.0
    assert float(last_diag["rejected_delta"]) < 0.0
    assert float(last_diag["reward_accuracy"]) == 1.0
