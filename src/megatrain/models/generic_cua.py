# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Differentiable Computer-Use Agent (CUA 2.0) training entrypoint for megaTrain.

Reuses the Day-0 multimodal SSOT backbone (:class:`GenericMultimodalLMForTraining`)
and pure-stdlib coordinate contracts from ``megainfer.contracts.cua`` with zero
serving-runtime or desktop-driver imports.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import tensorplay as tp
import tensorplay.nn.functional as F
from megainfer.contracts.cua import (
    CoordinateSpaceSpec,
    CUAAction,
    CUAActionSpaceSpec,
    CUAConfigError,
    CUADeploymentParityBundle,
    CUASafetyPolicy,
    CUAToolProfile,
    ScreenGeometry,
)

from megatrain.cua_data import CUABatch
from megatrain.models.generic_multimodal import GenericMultimodalLMForTraining

GenericCUAForTraining = GenericMultimodalLMForTraining


def cua_coord_spec_manifest_payload(spec: CoordinateSpaceSpec) -> dict[str, Any]:
    """Serialize :class:`CoordinateSpaceSpec` with SHA-256 digest for checkpoint manifests."""
    spec.validate()
    return {"cua_coord_spec": spec.to_dict()}


def verify_cua_coord_spec_manifest(manifest: Mapping[str, Any]) -> CoordinateSpaceSpec:
    """Reconstruct and cryptographically verify ``cua_coord_spec`` from a manifest."""
    raw = manifest.get("cua_coord_spec")
    if not isinstance(raw, Mapping):
        raise CUAConfigError("checkpoint manifest is missing 'cua_coord_spec'")
    return CoordinateSpaceSpec.from_dict(raw)


def cua_sft_loss(
    logits: tp.Tensor,
    batch: CUABatch,
    *,
    apply_sample_weights: bool = True,
) -> tuple[tp.Tensor, dict[str, tp.Tensor]]:
    """Shifted next-token cross-entropy for interleaved multimodal CUA episodes.

    * Strictly trains only on ``batch.loss_mask[:, 1:] == 1`` (assistant tokens);
      prompt tokens, text/AXTree observations, visual placeholder tokens, and
      padding are excluded.
    * Applies ``batch.coord_weight_mask[:, 1:]`` so coordinate/grounding tokens
      can be upweighted without affecting non-coordinate tokens.
    """
    if logits.dim() != 3:
        raise ValueError(f"expected logits [B, T, V], got shape {tuple(logits.shape)}")
    bsz, seq_len, vocab = logits.shape
    if seq_len < 2:
        raise ValueError("cua_sft_loss requires sequence length >= 2")

    shift_logits = logits[:, :-1, :].reshape(-1, vocab).float()
    shift_targets = batch.input_ids[:, 1:].reshape(-1).long()
    shift_mask = batch.loss_mask[:, 1:].float()
    shift_coord_w = batch.coord_weight_mask[:, 1:].float()

    effective_w = shift_mask * shift_coord_w
    if apply_sample_weights:
        effective_w = effective_w * batch.weights.float().reshape(bsz, 1)

    per_tok_nll = F.cross_entropy(shift_logits, shift_targets, reduction="none").reshape(
        bsz, seq_len - 1
    )
    denom = effective_w.sum().clamp(min=1.0)
    loss = (per_tok_nll * effective_w).sum() / denom

    trainable_tokens = shift_mask.sum()
    visual_tokens = batch.modality_mask.float().sum()
    return loss, {
        "cua/sft_loss": loss.detach(),
        "cua/trainable_tokens": trainable_tokens.detach(),
        "cua/visual_tokens": visual_tokens.detach(),
        "cua/weight_sum": denom.detach(),
    }


__all__ = [
    "CUAAction",
    "CUAActionSpaceSpec",
    "CUAConfigError",
    "CUADeploymentParityBundle",
    "CUASafetyPolicy",
    "CUAToolProfile",
    "CoordinateSpaceSpec",
    "GenericCUAForTraining",
    "ScreenGeometry",
    "cua_coord_spec_manifest_payload",
    "cua_sft_loss",
    "verify_cua_coord_spec_manifest",
]
