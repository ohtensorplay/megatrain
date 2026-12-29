# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Reference-free and reference-based alignment losses for megaTrain.

Covers modern post-training preference objectives with pure TensorPlay
dependencies:
- :func:`dpo_loss`: Direct Preference Optimization (sigmoid, IPO, label smoothing).
- :func:`orpo_loss`: Odds Ratio Preference Optimization (monolithic, reference-free,
  combines chosen SFT cross-entropy with token-odds ratio penalty).
- :func:`simpo_loss`: Simple Preference Optimization (reference-free, length-normalized
  Bradley-Terry with target reward margin).
- :func:`kto_loss`: Kahneman-Tversky Optimization (unpaired binary desirable/undesirable
  feedback with prospect-theoretic weighting).
- :func:`apo_zero_loss`: Anchored Preference Optimization — APO-zero (D'Oosterlinck et al.
  2024; explicitly pushes chosen UP and rejected DOWN relative to reference, eliminating
  Likelihood Displacement).
- :func:`apo_down_loss`: Anchored Preference Optimization — APO-down (D'Oosterlinck et al.
  2024; keeps strong SFT chosen anchored while sharply pushing down rejected responses).
- :func:`sequence_logprobs`: extracts summed and length-normalized response log-probabilities
  from model logits, token ids, and loss masks.
"""

from __future__ import annotations

import inspect
from typing import Any

import tensorplay as tp
import tensorplay.nn.functional as F

from .chat_data import PreferenceBatch, concat_preference_batch
from .losses import (
    TensorBatch,
    _binary_mask,
    _linear_cross_entropy_on_device,
    token_logprobs,
)

ALIGNMENT_LOSS_TYPES = ("dpo", "orpo", "simpo", "kto", "apo_zero", "apo_down")

__all__ = [
    "ALIGNMENT_LOSS_TYPES",
    "apo_down_loss",
    "apo_zero_loss",
    "dpo_loss",
    "kto_loss",
    "orpo_loss",
    "preference_step",
    "sequence_logprobs",
    "sequence_logprobs_with_head",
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


def _upcast_apo_logps(
    chosen_logps: tp.Tensor,
    rejected_logps: tp.Tensor,
    ref_chosen_logps: tp.Tensor,
    ref_rejected_logps: tp.Tensor,
) -> tuple[tp.Tensor, tp.Tensor, tp.Tensor, tp.Tensor]:
    """Promote low-precision (BF16/FP16) log-probs to float32 to prevent cancellation."""
    c = (
        chosen_logps
        if chosen_logps.dtype in (tp.float32, tp.float64)
        else chosen_logps.to(tp.float32)
    )
    r = (
        rejected_logps
        if rejected_logps.dtype in (tp.float32, tp.float64)
        else rejected_logps.to(tp.float32)
    )
    ref_c = ref_chosen_logps if ref_chosen_logps.dtype == c.dtype else ref_chosen_logps.to(c.dtype)
    ref_r = (
        ref_rejected_logps
        if ref_rejected_logps.dtype == r.dtype
        else ref_rejected_logps.to(r.dtype)
    )
    return c, r, ref_c, ref_r


def apo_zero_loss(
    chosen_logps: tp.Tensor,
    rejected_logps: tp.Tensor,
    ref_chosen_logps: tp.Tensor,
    ref_rejected_logps: tp.Tensor,
    *,
    beta: float = 0.1,
) -> tuple[tp.Tensor, dict[str, tp.Tensor]]:
    """Anchored Preference Optimization — APO-zero (D'Oosterlinck et al. 2024).

    Explicitly pushes chosen log-probabilities UP and rejected log-probabilities
    DOWN relative to a frozen reference policy, eliminating SimPO/DPO Likelihood
    Displacement on literary prose:
    ``chosen_delta = chosen_logps - ref_chosen_logps``
    ``rejected_delta = rejected_logps - ref_rejected_logps``
    ``loss = (-sigmoid(beta * chosen_delta) + sigmoid(beta * rejected_delta)).mean()``.

    Args:
        chosen_logps: ``[B]`` policy log-probabilities of chosen responses.
        rejected_logps: ``[B]`` policy log-probabilities of rejected responses.
        ref_chosen_logps: ``[B]`` frozen reference log-probabilities of chosen responses.
        ref_rejected_logps: ``[B]`` frozen reference log-probabilities of rejected responses.
        beta: positive scaling temperature (typically 0.1).

    Returns:
        ``(scalar_loss, diagnostics_dict)``.
    """
    if beta <= 0.0:
        raise ValueError(f"beta must be positive, got {beta}")

    c, r, ref_c, ref_r = _upcast_apo_logps(
        chosen_logps, rejected_logps, ref_chosen_logps, ref_rejected_logps
    )
    chosen_delta = c - ref_c
    rejected_delta = r - ref_r
    chosen_reward = beta * chosen_delta
    rejected_reward = beta * rejected_delta
    reward_margin = chosen_reward - rejected_reward

    loss = -F.sigmoid(chosen_reward) + F.sigmoid(rejected_reward)
    mean_loss = loss.mean()
    accuracy = (reward_margin > 0.0).to(reward_margin.dtype).mean()

    diag = {
        "loss": mean_loss.detach(),
        "chosen_reward": chosen_reward.detach().mean(),
        "rejected_reward": rejected_reward.detach().mean(),
        "reward_margin": reward_margin.detach().mean(),
        "reward_accuracy": accuracy.detach(),
        "chosen_delta": chosen_delta.detach().mean(),
        "rejected_delta": rejected_delta.detach().mean(),
    }
    return mean_loss, diag


def apo_down_loss(
    chosen_logps: tp.Tensor,
    rejected_logps: tp.Tensor,
    ref_chosen_logps: tp.Tensor,
    ref_rejected_logps: tp.Tensor,
    *,
    beta: float = 0.1,
) -> tuple[tp.Tensor, dict[str, tp.Tensor]]:
    """Anchored Preference Optimization — APO-down (D'Oosterlinck et al. 2024).

    Anchors high-craft SFT chosen responses while sharply pushing down dispreferred
    rejected responses (D'Oosterlinck et al. 2024, Eq. 8):
    ``chosen_delta = chosen_logps - ref_chosen_logps``
    ``rejected_delta = rejected_logps - ref_rejected_logps``
    ``loss = (sigmoid(beta * chosen_delta)``
    ``- sigmoid(beta * (chosen_delta - rejected_delta))).mean()``.

    Args:
        chosen_logps: ``[B]`` policy log-probabilities of chosen responses.
        rejected_logps: ``[B]`` policy log-probabilities of rejected responses.
        ref_chosen_logps: ``[B]`` frozen reference log-probabilities of chosen responses.
        ref_rejected_logps: ``[B]`` frozen reference log-probabilities of rejected responses.
        beta: positive scaling temperature (typically 0.1).

    Returns:
        ``(scalar_loss, diagnostics_dict)``.
    """
    if beta <= 0.0:
        raise ValueError(f"beta must be positive, got {beta}")

    c, r, ref_c, ref_r = _upcast_apo_logps(
        chosen_logps, rejected_logps, ref_chosen_logps, ref_rejected_logps
    )
    chosen_delta = c - ref_c
    rejected_delta = r - ref_r
    chosen_reward = beta * chosen_delta
    rejected_reward = beta * rejected_delta
    reward_margin = chosen_reward - rejected_reward

    loss = F.sigmoid(chosen_reward) - F.sigmoid(reward_margin)
    mean_loss = loss.mean()
    accuracy = (reward_margin > 0.0).to(reward_margin.dtype).mean()

    diag = {
        "loss": mean_loss.detach(),
        "chosen_reward": chosen_reward.detach().mean(),
        "rejected_reward": rejected_reward.detach().mean(),
        "reward_margin": reward_margin.detach().mean(),
        "reward_accuracy": accuracy.detach(),
        "chosen_delta": chosen_delta.detach().mean(),
        "rejected_delta": rejected_delta.detach().mean(),
    }
    return mean_loss, diag


def sequence_logprobs_with_head(
    hidden: tp.Tensor,
    batch: TensorBatch,
    head_weight: tp.Tensor,
    *,
    head_bias: tp.Tensor | None = None,
    logit_scale: float = 1.0,
    final_logit_softcapping: float = 0.0,
    ce_chunk_tokens: int | None = 1024,
) -> tuple[tp.Tensor, tp.Tensor, tp.Tensor]:
    """Compute per-sequence response log-probs directly from hidden states without
    materializing ``[B, L, vocab]`` logits.

    Projects only active supervised tokens (``loss_mask[:, 1:] == 1``) through
    ``head_weight`` using chunked native ``F.linear_cross_entropy``, eliminating
    both prompt/pad projection waste and multi-GB full-vocabulary logits buffers.

    Returns:
        ``(sum_logps, lengths, mean_logps)``, each of shape ``[B]``.
    """
    bsz, seq_len, hidden_dim = int(hidden.shape[0]), int(hidden.shape[1]), int(hidden.shape[2])
    if seq_len <= 1:
        zero = hidden.sum() * 0.0
        zeros_b = tp.stack([zero for _ in range(bsz)], dim=0)
        ones_b = tp.ones((bsz,), dtype=zeros_b.dtype, device=zeros_b.device)
        return zeros_b, ones_b, zeros_b

    # Fall back cleanly when softcapping or non-binary masks require raw logits.
    active_info = (
        batch.active_targets(device=hidden.device)
        if final_logit_softcapping <= 0.0
        and _binary_mask(batch)
        and hasattr(batch, "active_targets")
        else None
    )
    if active_info is None:
        logits = F.linear(hidden, head_weight, head_bias)
        if logit_scale != 1.0:
            logits = logits * float(logit_scale)
        if final_logit_softcapping > 0.0:
            cap = float(final_logit_softcapping)
            logits = tp.tanh(logits / cap) * cap
        ids = (
            batch.input_ids.to(logits.device)
            if batch.input_ids.device != logits.device
            else batch.input_ids
        )
        mask = (
            batch.loss_mask.to(logits.device)
            if batch.loss_mask.device != logits.device
            else batch.loss_mask
        )
        return sequence_logprobs(logits, ids, mask)

    active_idx, active_ids, row_counts, total_rows = active_info
    n_active = int(active_idx.shape[0])
    if n_active == 0:
        zero = hidden.sum() * 0.0
        zeros_b = tp.stack([zero for _ in range(bsz)], dim=0)
        ones_b = tp.ones((bsz,), dtype=zeros_b.dtype, device=zeros_b.device)
        return zeros_b, ones_b, zeros_b

    dev_ctx = (
        tp.cuda.device(hidden.device) if getattr(hidden.device, "type", None) == "cuda" else None
    )
    if dev_ctx is not None:
        dev_ctx.__enter__()
    try:
        all_rows = hidden[:, :-1, :].reshape(-1, hidden_dim)
        if n_active < total_rows:
            rows = all_rows.index_select(0, active_idx)
            targets = active_ids
        else:
            rows = all_rows
            targets = batch.input_ids[:, 1:].reshape(-1)
            if targets.device != rows.device:
                targets = targets.to(rows.device)

        eff_bias = head_bias
        if logit_scale != 1.0:
            scale_f = float(logit_scale)
            rows = rows * scale_f
            if eff_bias is not None:
                eff_bias = eff_bias * scale_f

        token_ce = _linear_cross_entropy_on_device(
            rows,
            head_weight,
            targets,
            head_bias=eff_bias,
            ignore_index=-100,
            ce_chunk_tokens=ce_chunk_tokens,
        )
        neg_ce = -token_ce
        row_sums: list[tp.Tensor] = []
        pos = 0
        for cnt in row_counts:
            if cnt > 0:
                row_sums.append(neg_ce[pos : pos + cnt].sum())
                pos += cnt
            else:
                row_sums.append(neg_ce.sum() * 0.0)
        sum_logps = tp.stack(row_sums, dim=0)
        lengths = tp.tensor(
            [float(max(1, c)) for c in row_counts],
            dtype=sum_logps.dtype,
            device=sum_logps.device,
        )
        mean_logps = sum_logps / lengths
        return sum_logps, lengths, mean_logps
    finally:
        if dev_ctx is not None:
            dev_ctx.__exit__(None, None, None)


def _supports_hidden_head(model: Any) -> bool:
    if not hasattr(model, "output_head_weight"):
        return False
    fn = getattr(model, "forward", model)
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "return_hidden" in params


def preference_step(
    model: Any,
    batch: PreferenceBatch,
    *,
    objective: str = "orpo",
    beta: float = 0.1,
    lambda_or: float = 0.1,
    gamma: float = 0.5,
    ref_chosen_logps: tp.Tensor | None = None,
    ref_rejected_logps: tp.Tensor | None = None,
    device: str = "cpu",
    ce_chunk_tokens: int | None = 1024,
) -> tuple[tp.Tensor, dict[str, tp.Tensor]]:
    """Execute a single concatenated ``[chosen, rejected]`` forward pass and compute
    preference loss for a pair batch.

    When ``model`` supports ``return_hidden=True`` and ``output_head_weight`` (e.g.
    :class:`~megatrain.models.GenericCausalLMForTraining`), uses active-token
    filtered :func:`sequence_logprobs_with_head` to avoid materializing full
    ``[2*B, L, vocab]`` logits and derives chosen SFT-NLL with zero redundant CE
    passes.

    Supported objectives: ``"orpo"``, ``"simpo"``, ``"dpo"``, ``"apo_zero"``, ``"apo_down"``.
    """
    n_pairs = batch.size
    tb_pair = TensorBatch(concat_preference_batch(batch), device=device)

    if _supports_hidden_head(model):
        fn = getattr(model, "forward", model)
        params = inspect.signature(fn).parameters
        fwd_kwargs: dict[str, Any] = {"return_hidden": True}
        if "return_mtp" in params:
            fwd_kwargs["return_mtp"] = False
        hidden = model(tb_pair, **fwd_kwargs)
        hw = model.output_head_weight
        hw = hw() if callable(hw) else hw
        head_bias = getattr(getattr(model, "lm_head", None), "bias", None)
        cfg = getattr(model, "config", None)
        logit_scale = float(getattr(cfg, "logit_scale", 1.0) or 1.0)
        softcap = float(getattr(cfg, "final_logit_softcapping", 0.0) or 0.0)
        sum_all, _, mean_all = sequence_logprobs_with_head(
            hidden,
            tb_pair,
            hw,
            head_bias=head_bias,
            logit_scale=logit_scale,
            final_logit_softcapping=softcap,
            ce_chunk_tokens=ce_chunk_tokens,
        )
    else:
        fn = getattr(model, "forward", model)
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            params = {}
        fwd_kwargs = {}
        if "return_mtp" in params:
            fwd_kwargs["return_mtp"] = False
        if "return_hidden" in params:
            fwd_kwargs["return_hidden"] = False
        out = model(tb_pair, **fwd_kwargs) if fwd_kwargs else model(tb_pair.input_ids)
        logits = out.logits if hasattr(out, "logits") else out
        sum_all, _, mean_all = sequence_logprobs(logits, tb_pair.input_ids, tb_pair.loss_mask)

    sum_c, sum_r = sum_all[:n_pairs], sum_all[n_pairs:]
    mean_c, mean_r = mean_all[:n_pairs], mean_all[n_pairs:]

    if objective == "orpo":
        if tb_pair._active_target_row_counts_host is not None:
            chosen_tokens = float(max(1, sum(tb_pair._active_target_row_counts_host[:n_pairs])))
            sft = -sum_c.sum() / chosen_tokens
        else:
            raw_tok_c = tb_pair.loss_mask[:n_pairs, 1:].to(sum_c.dtype).sum().clamp(min=1.0)
            sft = -sum_c.sum() / raw_tok_c
        return orpo_loss(sft, mean_c, mean_r, lambda_or=lambda_or)
    if objective == "simpo":
        return simpo_loss(mean_c, mean_r, beta=beta if beta != 0.1 else 2.0, gamma=gamma)
    if objective == "dpo":
        return dpo_loss(
            sum_c,
            sum_r,
            ref_chosen_logps=ref_chosen_logps,
            ref_rejected_logps=ref_rejected_logps,
            beta=beta,
        )
    if objective in ("apo_zero", "apo_down"):
        if ref_chosen_logps is None or ref_rejected_logps is None:
            raise ValueError(
                f"objective={objective!r} requires ref_chosen_logps and ref_rejected_logps"
            )
        fn_apo = apo_zero_loss if objective == "apo_zero" else apo_down_loss
        return fn_apo(sum_c, sum_r, ref_chosen_logps, ref_rejected_logps, beta=beta)
    raise ValueError(
        f"unknown preference objective: {objective!r}; "
        "choose 'orpo', 'simpo', 'dpo', 'apo_zero', or 'apo_down'"
    )
