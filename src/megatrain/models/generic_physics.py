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
    work_dtype = tp.float64 if pred.dtype == tp.float64 else tp.float32
    p = pred.to(work_dtype)
    tgt = batch.target_fields.to(device=pred.device, dtype=work_dtype)
    pm = batch.point_mask.to(device=pred.device, dtype=work_dtype).unsqueeze(-1)
    diff = (p - tgt) * pm
    tgt_masked = tgt * pm

    err_norm = diff.square().sum(dim=(1, 2)).sqrt()
    ref_norm = tgt_masked.square().sum(dim=(1, 2)).sqrt().clamp(min=eps)
    rel_l2_per_sample = err_norm / ref_norm

    if batch.weights is not None:
        w = batch.weights.to(device=pred.device, dtype=work_dtype)
        rel_l2 = (rel_l2_per_sample * w).sum() / w.sum().clamp(min=eps)
    else:
        rel_l2 = rel_l2_per_sample.mean()

    denom_pts = (pm.sum() * max(1, int(pred.shape[-1]))).clamp(min=1.0)
    mse = diff.square().sum() / denom_pts

    total = float(rel_l2_weight) * rel_l2
    if mse_weight > 0.0:
        total = total + float(mse_weight) * mse

    boundary_mse = tp.zeros((), device=pred.device, dtype=work_dtype)
    if boundary_weight > 0.0 and batch.boundary_mask is not None:
        b_valid = batch.boundary_mask.to(device=pred.device, dtype=work_dtype)
        p_valid = batch.point_mask.to(device=pred.device, dtype=work_dtype)
        bm = (b_valid * p_valid).unsqueeze(-1)
        b_diff = (p - tgt) * bm
        b_denom = (bm.sum() * max(1, int(pred.shape[-1]))).clamp(min=1.0)
        boundary_mse = b_diff.square().sum() / b_denom
        total = total + float(boundary_weight) * boundary_mse

    return total, {
        "physics/rel_l2": rel_l2.detach(),
        "physics/mse": mse.detach(),
        "physics/boundary_mse": boundary_mse.detach(),
        "physics/active_point_ratio": batch.point_mask.float().mean().detach(),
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
        nb = self.non_blocking
        return PhysicsFieldBatch(
            coords=batch.coords.to(device, non_blocking=nb),
            features=batch.features.to(device, non_blocking=nb),
            target_fields=batch.target_fields.to(device, non_blocking=nb),
            point_mask=batch.point_mask.to(device, non_blocking=nb),
            boundary_mask=(
                batch.boundary_mask.to(device, non_blocking=nb)
                if batch.boundary_mask is not None
                else None
            ),
            physics_prompt=(
                batch.physics_prompt.to(device, non_blocking=nb)
                if batch.physics_prompt is not None
                else None
            ),
            t=batch.t.to(device, non_blocking=nb) if batch.t is not None else None,
            weights=(
                batch.weights.to(device, non_blocking=nb) if batch.weights is not None else None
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
