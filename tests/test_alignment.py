# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for megaTrain reference-free and preference alignment objectives."""

from __future__ import annotations

import tensorplay as tp
import tensorplay.nn as nn

from megatrain.alignment import (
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
