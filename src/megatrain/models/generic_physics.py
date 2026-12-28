# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Differentiable General Physics & Neural Operator training entrypoints for megaTrain.

Reuses the pure-TensorPlay SSOT modules from ``megainfer.contracts.physics_modules``
with zero serving-runtime imports and zero duplicated model definitions.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import tensorplay as tp
from megainfer.contracts.physics import (
    NeuralOperatorGeometry,
    PhysicalFieldSpec,
    PhysicsConfigError,
    PhysicsNormStats,
    PhysicsWorldModelGeometry,
)
from megainfer.contracts.physics_modules import (
    PhysicsAttentionBlock,
    PhysicsGroundedWorldModel,
    UniversalNeuralOperator,
)

from megatrain.adapters import BatchAdapter
from megatrain.physics_data import PhysicsFieldBatch

GenericNeuralOperatorForTraining = UniversalNeuralOperator
GenericPhysicsWorldModelForTraining = PhysicsGroundedWorldModel


def physics_stats_manifest_payload(
    stats: Mapping[str, PhysicsNormStats] | PhysicsNormStats,
) -> dict[str, Any]:
    """Serialize per-domain physics norm stats with SHA-256 digests for checkpoints."""
    items = (
        {stats.domain_id: stats}
        if isinstance(stats, PhysicsNormStats)
        else {str(k): v for k, v in stats.items()}
    )
    out: dict[str, Any] = {}
    for key in sorted(items):
        entry = items[key]
        entry.validate()
        out[key] = entry.to_dict()
    return {"physics_norm_stats": out}


def verify_physics_stats_manifest(
    manifest: Mapping[str, Any],
) -> dict[str, PhysicsNormStats]:
    """Reconstruct and verify physics norm stats stored in a checkpoint manifest."""
    raw_map = manifest.get("physics_norm_stats")
    if raw_map is None and isinstance(manifest.get("extra"), Mapping):
        raw_map = manifest["extra"].get("physics_norm_stats")
    if not isinstance(raw_map, Mapping):
        raise PhysicsConfigError("checkpoint manifest is missing 'physics_norm_stats'")
    verified: dict[str, PhysicsNormStats] = {}
    for key, payload in raw_map.items():
        if not isinstance(payload, Mapping):
            raise PhysicsConfigError(f"invalid physics norm stats payload for {key!r}")
        rebuilt = PhysicsNormStats.from_dict(payload)
        expected_digest = payload.get("digest")
        if expected_digest is not None and str(expected_digest) != rebuilt.digest():
            raise PhysicsConfigError(f"physics norm stats digest mismatch for domain {key!r}")
        verified[str(key)] = rebuilt
    return verified


def physics_field_loss(
    pred: tp.Tensor,
    batch: PhysicsFieldBatch,
    *,
    rel_l2_weight: float = 1.0,
    mse_weight: float = 0.0,
    boundary_weight: float = 0.0,
    eps: float = 1e-6,
) -> tuple[tp.Tensor, dict[str, tp.Tensor]]:
    """Masked scientific field loss strictly accumulated in float32/float64.

    Compatible directly with :meth:`megatrain.BaseTrainer.train_step` when paired
    with :class:`PhysicsFieldBatchAdapter` and :func:`physics_operator_forward`.
    """
    dev = pred.device
    work_dtype = tp.float64 if pred.dtype == tp.float64 else tp.float32
    p = pred if pred.dtype == work_dtype else pred.to(work_dtype)
    tgt = (
        batch.target_fields
        if batch.target_fields.device == dev and batch.target_fields.dtype == work_dtype
        else batch.target_fields.to(device=dev, dtype=work_dtype)
    )
    p_valid = (
        batch.point_mask
        if batch.point_mask.device == dev and batch.point_mask.dtype == work_dtype
        else batch.point_mask.to(device=dev, dtype=work_dtype)
    )
    pm = p_valid.unsqueeze(-1)
    diff = (p - tgt) * pm
    diff_sq_pt = diff.square().sum(dim=-1)  # [B, N]
    diff_sq_per_sample = diff_sq_pt.sum(dim=-1)  # [B]
    err_norm = diff_sq_per_sample.sqrt()

    with tp.no_grad():
        tgt_masked = tgt * pm
        ref_norm = tgt_masked.square().sum(dim=(1, 2)).sqrt().clamp(min=eps)
        pm_sum = p_valid.sum()
        n_channels = max(1, int(pred.shape[-1]))
        denom_pts = (pm_sum * n_channels).clamp(min=1.0)
        active_ratio = pm_sum / max(1, p_valid.numel())

    rel_l2_per_sample = err_norm / ref_norm

    if batch.weights is not None:
        w = (
            batch.weights
            if batch.weights.device == dev and batch.weights.dtype == work_dtype
            else batch.weights.to(device=dev, dtype=work_dtype)
        )
        rel_l2 = (rel_l2_per_sample * w).sum() / w.sum().clamp(min=eps)
    else:
        rel_l2 = rel_l2_per_sample.mean()

    rel_w = float(rel_l2_weight)
    total = rel_l2 if rel_w == 1.0 else rel_w * rel_l2

    if boundary_weight > 0.0 and batch.boundary_mask is not None:
        b_valid = (
            batch.boundary_mask
            if batch.boundary_mask.device == dev and batch.boundary_mask.dtype == work_dtype
            else batch.boundary_mask.to(device=dev, dtype=work_dtype)
        )
        with tp.no_grad():
            bm = b_valid * p_valid
            b_denom = (bm.sum() * n_channels).clamp(min=1.0)
            b_sq = b_valid.square()
            bw = float(boundary_weight) / b_denom
            w_pt = (float(mse_weight) / denom_pts) + bw * b_sq if mse_weight > 0.0 else bw * b_sq
            mse = diff_sq_per_sample.detach().sum() / denom_pts
            boundary_mse = (diff_sq_pt.detach() * b_sq).sum() / b_denom
        total = total + (diff_sq_pt * w_pt).sum()
    else:
        mse = diff_sq_per_sample.sum() / denom_pts
        if mse_weight > 0.0:
            total = total + float(mse_weight) * mse
        boundary_mse = tp.zeros((), device=dev, dtype=work_dtype)

    return total, {
        "physics/rel_l2": rel_l2.detach(),
        "physics/mse": mse.detach(),
        "physics/boundary_mse": boundary_mse.detach(),
        "physics/active_point_ratio": active_ratio.detach(),
    }


def physics_operator_forward(
    model: UniversalNeuralOperator,
    batch: PhysicsFieldBatch,
) -> tp.Tensor:
    """Default ``forward_fn`` connecting ``BaseTrainer`` to ``UniversalNeuralOperator``."""
    return model(
        batch.coords,
        batch.features,
        point_mask=batch.point_mask,
        physics_prompt=batch.physics_prompt,
        t=batch.t,
    )


class PhysicsFieldBatchAdapter(BatchAdapter):
    """``BatchAdapter`` enabling :class:`PhysicsFieldBatch` inside :class:`BaseTrainer`."""

    def __init__(self, *, non_blocking: bool = False) -> None:
        self.non_blocking = bool(non_blocking)

    def batch_size(self, batch: PhysicsFieldBatch) -> int:
        return int(batch.coords.shape[0])

    def slice(self, batch: PhysicsFieldBatch, start: int, stop: int) -> PhysicsFieldBatch:
        return PhysicsFieldBatch(
            coords=batch.coords[start:stop],
            features=batch.features[start:stop],
            target_fields=batch.target_fields[start:stop],
            point_mask=batch.point_mask[start:stop],
            boundary_mask=(
                batch.boundary_mask[start:stop] if batch.boundary_mask is not None else None
            ),
            physics_prompt=(
                batch.physics_prompt[start:stop] if batch.physics_prompt is not None else None
            ),
            t=batch.t[start:stop] if batch.t is not None else None,
            weights=batch.weights[start:stop] if batch.weights is not None else None,
            domain_ids=batch.domain_ids[start:stop],
            point_counts=batch.point_counts[start:stop],
        )

    def to_device(self, batch: PhysicsFieldBatch, device: str) -> PhysicsFieldBatch:
        target = tp.device(device)
        if (
            batch.coords.device == target
            and batch.features.device == target
            and batch.target_fields.device == target
            and batch.point_mask.device == target
            and (batch.boundary_mask is None or batch.boundary_mask.device == target)
            and (batch.physics_prompt is None or batch.physics_prompt.device == target)
            and (batch.t is None or batch.t.device == target)
            and (batch.weights is None or batch.weights.device == target)
        ):
            return batch
        nb = self.non_blocking
        return PhysicsFieldBatch(
            coords=(
                batch.coords
                if batch.coords.device == target
                else batch.coords.to(target, non_blocking=nb)
            ),
            features=(
                batch.features
                if batch.features.device == target
                else batch.features.to(target, non_blocking=nb)
            ),
            target_fields=(
                batch.target_fields
                if batch.target_fields.device == target
                else batch.target_fields.to(target, non_blocking=nb)
            ),
            point_mask=(
                batch.point_mask
                if batch.point_mask.device == target
                else batch.point_mask.to(target, non_blocking=nb)
            ),
            boundary_mask=(
                None
                if batch.boundary_mask is None
                else (
                    batch.boundary_mask
                    if batch.boundary_mask.device == target
                    else batch.boundary_mask.to(target, non_blocking=nb)
                )
            ),
            physics_prompt=(
                None
                if batch.physics_prompt is None
                else (
                    batch.physics_prompt
                    if batch.physics_prompt.device == target
                    else batch.physics_prompt.to(target, non_blocking=nb)
                )
            ),
            t=(
                None
                if batch.t is None
                else (batch.t if batch.t.device == target else batch.t.to(target, non_blocking=nb))
            ),
            weights=(
                None
                if batch.weights is None
                else (
                    batch.weights
                    if batch.weights.device == target
                    else batch.weights.to(target, non_blocking=nb)
                )
            ),
            domain_ids=batch.domain_ids,
            point_counts=batch.point_counts,
        )

    def loss_weight(self, micro_batch: PhysicsFieldBatch) -> float:
        if micro_batch.weights is not None:
            return float(micro_batch.weights.float().sum().item())
        return float(self.batch_size(micro_batch))


__all__ = [
    "GenericNeuralOperatorForTraining",
    "GenericPhysicsWorldModelForTraining",
    "NeuralOperatorGeometry",
    "PhysicalFieldSpec",
    "PhysicsAttentionBlock",
    "PhysicsFieldBatchAdapter",
    "PhysicsGroundedWorldModel",
    "PhysicsNormStats",
    "PhysicsWorldModelGeometry",
    "UniversalNeuralOperator",
    "physics_field_loss",
    "physics_operator_forward",
    "physics_stats_manifest_payload",
    "verify_physics_stats_manifest",
]
