# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Reference-free and reference-based alignment losses for megaTrain.

Covers modern post-training preference objectives with zero PyTorch / HuggingFace
dependencies:
- :func:`dpo_loss`: Direct Preference Optimization (sigmoid, IPO, label smoothing).
- :func:`orpo_loss`: Odds Ratio Preference Optimization (monolithic, reference-free,
  combines chosen SFT cross-entropy with token-odds ratio penalty).
- :func:`simpo_loss`: Simple Preference Optimization (reference-free, length-normalized
  Bradley-Terry with target reward margin).
- :func:`kto_loss`: Kahneman-Tversky Optimization (unpaired binary desirable/undesirable
  feedback with prospect-theoretic weighting).
- :func:`sequence_logprobs`: extracts summed and length-normalized response log-probabilities
  from model logits, token ids, and loss masks.
"""

from __future__ import annotations

from typing import Any

import tensorplay as tp
import tensorplay.nn.functional as F

from .chat_data import PreferenceBatch
from .losses import TensorBatch, sft_loss, token_logprobs

ALIGNMENT_LOSS_TYPES = ("dpo", "orpo", "simpo", "kto")

__all__ = [
    "ALIGNMENT_LOSS_TYPES",
    "dpo_loss",
    "kto_loss",
    "orpo_loss",
    "preference_step",
    "sequence_logprobs",
    "simpo_loss",
]


def sequence_logprobs(
    logits: tp.Tensor,
    input_ids: tp.Tensor,
    loss_mask: tp.Tensor,
) -> tuple[tp.Tensor, tp.Tensor, tp.Tensor]:
    """Compute per-sequence response log-probabilities and token counts.

    Shift-by-one convention: position ``t`` predicts ``input_ids[t + 1]`` with
    mask ``loss_mask[t + 1]``.

    Args:
        logits: ``[B, L, vocab]`` model prediction logits.
        input_ids: ``[B, L]`` sequence token IDs.
        loss_mask: ``[B, L]`` binary/soft target mask where 1 indicates response token.

    Returns:
        ``(sum_logps, lengths, mean_logps)``, each of shape ``[B]``.
    """
    shift_logits = logits[:, :-1, :]
    shift_ids = input_ids[:, 1:]
    shift_mask = loss_mask[:, 1:].to(logits.dtype)

    logp_tokens = token_logprobs(shift_logits, shift_ids)
    sum_logps = (logp_tokens * shift_mask).sum(dim=-1)
    lengths = shift_mask.sum(dim=-1).clamp(min=1.0)
    mean_logps = sum_logps / lengths
    return sum_logps, lengths, mean_logps


def dpo_loss(
    chosen_logps: tp.Tensor,
    rejected_logps: tp.Tensor,
    *,
    ref_chosen_logps: tp.Tensor | None = None,
    ref_rejected_logps: tp.Tensor | None = None,
    beta: float = 0.1,
    loss_type: str = "sigmoid",
    label_smoothing: float = 0.0,
) -> tuple[tp.Tensor, dict[str, tp.Tensor]]:
    """Direct Preference Optimization loss.

    Args:
        chosen_logps: ``[B]`` policy log-probabilities of chosen responses.
        rejected_logps: ``[B]`` policy log-probabilities of rejected responses.
        ref_chosen_logps: ``[B]`` optional reference policy log-probs.
        ref_rejected_logps: ``[B]`` optional reference policy log-probs.
        beta: KL temperature penalty (typically 0.1).
        loss_type: ``"sigmoid"`` (standard BT) or ``"ipo"`` (conservative quadratic).
        label_smoothing: conservative label smoothing factor in ``[0, 0.5]``.

    Returns:
        ``(scalar_loss, diagnostics_dict)``.
    """
    if beta <= 0.0:
        raise ValueError(f"beta must be positive, got {beta}")
    if (ref_chosen_logps is None) != (ref_rejected_logps is None):
        raise ValueError("ref_chosen_logps and ref_rejected_logps must be provided together")
    if not 0.0 <= label_smoothing <= 0.5:
        raise ValueError("label_smoothing must be in [0.0, 0.5]")

    if ref_chosen_logps is not None:
        pi_diff = chosen_logps - rejected_logps
        ref_diff = ref_chosen_logps - ref_rejected_logps  # type: ignore[operator]
        logits = pi_diff - ref_diff
    else:
        logits = chosen_logps - rejected_logps

    scaled_logits = beta * logits

    if loss_type == "sigmoid":
        if label_smoothing > 0.0:
            loss = -(1.0 - label_smoothing) * F.logsigmoid(
                scaled_logits
            ) - label_smoothing * F.logsigmoid(-scaled_logits)
        else:
            loss = -F.logsigmoid(scaled_logits)
    elif loss_type == "ipo":
        loss = (logits - 1.0 / (2.0 * beta)) ** 2
    else:
        raise ValueError(f"unknown DPO loss_type: {loss_type!r}; choose 'sigmoid' or 'ipo'")

    mean_loss = loss.mean()
    accuracy = (logits > 0.0).to(logits.dtype).mean()

    chosen_ref = ref_chosen_logps if ref_chosen_logps is not None else 0.0
    rejected_ref = ref_rejected_logps if ref_rejected_logps is not None else 0.0

    diag = {
        "loss": mean_loss.detach(),
        "reward_margin": logits.detach().mean(),
        "reward_accuracy": accuracy.detach(),
        "chosen_reward": (beta * (chosen_logps - chosen_ref)).detach().mean(),
        "rejected_reward": (beta * (rejected_logps - rejected_ref)).detach().mean(),
    }
    return mean_loss, diag


def orpo_loss(
    chosen_sft_loss: tp.Tensor,
    chosen_mean_logps: tp.Tensor,
    rejected_mean_logps: tp.Tensor,
    *,
    lambda_or: float = 0.1,
) -> tuple[tp.Tensor, dict[str, tp.Tensor]]:
    """Odds Ratio Preference Optimization (reference-free).

    Combines SFT cross-entropy loss on chosen assistant responses with an
    odds-ratio penalty that suppresses rejected generation without needing a
    second frozen reference model:
    ``L_orpo = L_sft(chosen) + lambda_or * L_or``.

    Args:
        chosen_sft_loss: scalar SFT cross-entropy loss on chosen sequences.
        chosen_mean_logps: ``[B]`` length-normalized log-probs of chosen responses.
        rejected_mean_logps: ``[B]`` length-normalized log-probs of rejected responses.
        lambda_or: weight of odds-ratio penalty (typically 0.1).

    Returns:
        ``(total_loss, diagnostics_dict)``.
    """
    if lambda_or < 0.0:
        raise ValueError(f"lambda_or must be non-negative, got {lambda_or}")

    # log_odds(y) = avg_logp(y) - log(1 - exp(avg_logp(y)))
    # For numerical stability: clamp avg_logp <= -1e-7 so (1 - exp(p)) > 0
    c_logp = chosen_mean_logps.clamp(max=-1e-7)
    r_logp = rejected_mean_logps.clamp(max=-1e-7)

    log_odds_chosen = c_logp - tp.log1p(-tp.exp(c_logp).clamp(max=1.0 - 1e-7)).clamp(min=-20.0)
    log_odds_rejected = r_logp - tp.log1p(-tp.exp(r_logp).clamp(max=1.0 - 1e-7)).clamp(min=-20.0)

    log_odds_ratio = log_odds_chosen - log_odds_rejected
    or_loss = -F.logsigmoid(log_odds_ratio).mean()

    total_loss = chosen_sft_loss + lambda_or * or_loss
    accuracy = (log_odds_ratio > 0.0).to(log_odds_ratio.dtype).mean()

    diag = {
        "loss": total_loss.detach(),
        "sft_loss": chosen_sft_loss.detach(),
        "odds_ratio_loss": or_loss.detach(),
        "log_odds_ratio": log_odds_ratio.detach().mean(),
        "reward_accuracy": accuracy.detach(),
    }
    return total_loss, diag


def simpo_loss(
    chosen_mean_logps: tp.Tensor,
    rejected_mean_logps: tp.Tensor,
    *,
    beta: float = 2.0,
    gamma: float = 0.5,
    label_smoothing: float = 0.0,
) -> tuple[tp.Tensor, dict[str, tp.Tensor]]:
    """Simple Preference Optimization (reference-free Bradley-Terry with margin).

    Length-normalized reward with an explicit target margin:
    ``reward = beta * avg_logp``
    ``loss = -logsigmoid(reward_chosen - reward_rejected - gamma)``.

    Args:
        chosen_mean_logps: ``[B]`` length-normalized log-probs of chosen responses.
        rejected_mean_logps: ``[B]`` length-normalized log-probs of rejected responses.
        beta: scaling factor (typically 2.0 to 2.5).
        gamma: target reward margin (typically 0.5 to 1.4).
        label_smoothing: conservative label smoothing factor in ``[0, 0.5]``.

    Returns:
        ``(scalar_loss, diagnostics_dict)``.
    """
    if beta <= 0.0:
        raise ValueError(f"beta must be positive, got {beta}")
    if gamma < 0.0:
        raise ValueError(f"gamma must be non-negative, got {gamma}")

    margin = beta * (chosen_mean_logps - rejected_mean_logps) - gamma

    if label_smoothing > 0.0:
        loss = -(1.0 - label_smoothing) * F.logsigmoid(margin) - label_smoothing * F.logsigmoid(
            -margin
        )
    else:
        loss = -F.logsigmoid(margin)

    mean_loss = loss.mean()
    raw_spread = chosen_mean_logps - rejected_mean_logps
    accuracy = (raw_spread > 0.0).to(raw_spread.dtype).mean()

    diag = {
        "loss": mean_loss.detach(),
        "reward_margin": margin.detach().mean(),
        "reward_accuracy": accuracy.detach(),
        "chosen_reward": (beta * chosen_mean_logps).detach().mean(),
        "rejected_reward": (beta * rejected_mean_logps).detach().mean(),
    }
    return mean_loss, diag


def kto_loss(
    policy_logps: tp.Tensor,
    policy_lens: tp.Tensor,
    desirable: tp.Tensor,
    *,
    ref_logps: tp.Tensor | None = None,
    ref_lens: tp.Tensor | None = None,
    beta: float = 0.1,
    desirable_weight: float = 1.0,
    undesirable_weight: float = 1.0,
) -> tuple[tp.Tensor, dict[str, tp.Tensor]]:
    """Kahneman-Tversky Optimization for unpaired binary feedback.

    Applies prospect-theoretic value weighting to desirable vs undesirable samples:
    ``r(x, y) = avg_logp(x, y) - ref_avg_logp(x, y)``
    ``L_D = 1 - logsigmoid(beta * (r - z_ref))``
    ``L_U = 1 - logsigmoid(beta * (z_ref - r))``.

    Args:
        policy_logps: ``[B]`` summed log-probabilities of responses.
        policy_lens: ``[B]`` response token counts.
        desirable: ``[B]`` boolean / 0-1 tensor (1 if desirable, 0 if undesirable).
        ref_logps: ``[B]`` optional reference log-probabilities.
        ref_lens: ``[B]`` optional reference token counts.
        beta: KL / reward multiplier.
        desirable_weight: weight lambda_D for desirable examples.
        undesirable_weight: weight lambda_U for undesirable examples.

    Returns:
        ``(scalar_loss, diagnostics_dict)``.
    """
    if beta <= 0.0:
        raise ValueError(f"beta must be positive, got {beta}")

    p_norm = policy_logps / policy_lens.clamp(min=1.0)
    if ref_logps is not None:
        r_lens = (ref_lens if ref_lens is not None else policy_lens).clamp(min=1.0)
        ref_norm = ref_logps / r_lens
        implicit_reward = p_norm - ref_norm
    else:
        implicit_reward = p_norm

    z_ref = implicit_reward.detach().mean()

    d_mask = desirable.to(implicit_reward.dtype)
    u_mask = (1.0 - d_mask).to(implicit_reward.dtype)

    # Prospect-theoretic value function: 1 - sigmoid(beta * delta)
    loss_d = 1.0 - F.sigmoid(beta * (implicit_reward - z_ref))
    loss_u = 1.0 - F.sigmoid(beta * (z_ref - implicit_reward))

    d_count = d_mask.sum().clamp(min=1.0)
    u_count = u_mask.sum().clamp(min=1.0)

    weighted_d = (loss_d * d_mask).sum() / d_count
    weighted_u = (loss_u * u_mask).sum() / u_count

    total_loss = desirable_weight * weighted_d + undesirable_weight * weighted_u

    diag = {
        "loss": total_loss.detach(),
        "loss_desirable": weighted_d.detach(),
        "loss_undesirable": weighted_u.detach(),
        "implicit_reward": implicit_reward.detach().mean(),
    }
    return total_loss, diag


def preference_step(
    model: Any,
    batch: PreferenceBatch,
    *,
    objective: str = "orpo",
    beta: float = 0.1,
    lambda_or: float = 0.1,
    gamma: float = 0.5,
    device: str = "cpu",
) -> tuple[tp.Tensor, dict[str, tp.Tensor]]:
    """Execute a single forward pass and compute preference loss for a pair batch.

    Supported objectives: ``"orpo"``, ``"simpo"``, ``"dpo"``.
    """
    tb_c = TensorBatch(batch.chosen, device=device)
    tb_r = TensorBatch(batch.rejected, device=device)

    out_c = model(tb_c.input_ids)
    logits_c = out_c.logits if hasattr(out_c, "logits") else out_c
    sum_c, len_c, mean_c = sequence_logprobs(logits_c, tb_c.input_ids, tb_c.loss_mask)

    out_r = model(tb_r.input_ids)
    logits_r = out_r.logits if hasattr(out_r, "logits") else out_r
    sum_r, len_r, mean_r = sequence_logprobs(logits_r, tb_r.input_ids, tb_r.loss_mask)

    if objective == "orpo":
        sft, _ = sft_loss(logits_c, tb_c)
        return orpo_loss(sft, mean_c, mean_r, lambda_or=lambda_or)
    if objective == "simpo":
        return simpo_loss(mean_c, mean_r, beta=beta if beta != 0.1 else 2.0, gamma=gamma)
    if objective == "dpo":
        return dpo_loss(sum_c, sum_r, beta=beta)
    raise ValueError(
        f"unknown preference objective: {objective!r}; choose 'orpo', 'simpo', or 'dpo'"
    )
