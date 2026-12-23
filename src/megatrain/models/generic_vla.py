# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Differentiable VLA & World-Model training entrypoints for megaTrain.

Reuses the pure-TensorPlay SSOT modules from ``megainfer.contracts.embodied_modules``
with zero serving-runtime imports and zero duplicated model definitions.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import tensorplay as tp
from megainfer.contracts.embodied import (
    ActionSpaceSpec,
    EmbodiedConfigError,
    EmbodimentNormStats,
    JEPAGeometry,
    LocomotionPolicyGeometry,
    ProprioSpec,
    VLAGeometry,
    WorldModelGeometry,
)
from megainfer.contracts.embodied_modules import (
    ActionConditionedJEPA,
    ActionFlowExpert,
    AsymmetricActorCritic,
    EmpiricalNormalization,
    LatentCEMPlanner,
    UniversalVLAModel,
    UniversalWorldModel,
)

from megatrain.embodied_data import ActionChunkBatch

GenericVLAForTraining = UniversalVLAModel
GenericWorldModelForTraining = UniversalWorldModel
GenericJEPAForTraining = ActionConditionedJEPA


def embodiment_stats_manifest_payload(
    stats: Mapping[str, EmbodimentNormStats] | EmbodimentNormStats,
) -> dict[str, Any]:
    """Serialize per-embodiment norm stats with SHA-256 digests for checkpoint manifests."""
    items = (
        {stats.embodiment_id: stats}
        if isinstance(stats, EmbodimentNormStats)
        else {str(k): v for k, v in stats.items()}
    )
    out: dict[str, Any] = {}
    for key in sorted(items):
        entry = items[key]
        entry.validate()
        out[key] = entry.to_dict()
    return {"embodiment_norm_stats": out}


def verify_embodiment_stats_manifest(
    manifest: Mapping[str, Any],
) -> dict[str, EmbodimentNormStats]:
    """Reconstruct and cryptographically verify norm stats stored in a checkpoint manifest."""
    raw_map = manifest.get("embodiment_norm_stats")
    if not isinstance(raw_map, Mapping):
        raise EmbodiedConfigError("checkpoint manifest is missing 'embodiment_norm_stats'")
    verified: dict[str, EmbodimentNormStats] = {}
    for key, payload in raw_map.items():
        if not isinstance(payload, Mapping):
            raise EmbodiedConfigError(f"invalid norm stats payload for {key!r}")
        verified[str(key)] = EmbodimentNormStats.from_dict(payload)
    return verified


def vla_flow_loss(
    model: UniversalVLAModel,
    batch: ActionChunkBatch,
    *,
    noise: tp.Tensor | None = None,
    sigmas: tp.Tensor | None = None,
) -> tuple[tp.Tensor, dict[str, tp.Tensor]]:
    """Compute masked Rectified-Flow VLA training loss + scalar diagnostics."""
    loss = model.vla_loss(
        batch.actions,
        proprio=batch.proprio,
        pixel_values=batch.pixel_values,
        text_context=batch.text_context,
        embodiment_idx=batch.embodiment_idx,
        action_mask=batch.action_mask,
        noise=noise,
        sigmas=sigmas,
    )
    active_ratio = batch.action_mask.float().mean()
    return loss, {
        "vla/flow_mse": loss.detach(),
        "vla/active_action_ratio": active_ratio.detach(),
    }


def world_model_flow_loss(
    model: UniversalWorldModel,
    *,
    context_latents: tp.Tensor,
    actions: tp.Tensor,
    target_latents: tp.Tensor,
    target_reward: tp.Tensor | None = None,
    target_done: tp.Tensor | None = None,
    reward_weight: float = 0.5,
    done_weight: float = 0.5,
) -> tuple[tp.Tensor, dict[str, tp.Tensor]]:
    """Compute joint World-Model flow dynamics + reward/done loss + diagnostics."""
    loss = model.world_model_loss(
        context_latents,
        actions,
        target_latents,
        target_reward=target_reward,
        target_done=target_done,
        reward_weight=reward_weight,
        done_weight=done_weight,
    )
    return loss, {"world_model/total_loss": loss.detach()}


def jepa_world_model_loss(
    model: ActionConditionedJEPA,
    *,
    z_seq: tp.Tensor,
    actions: tp.Tensor,
    states: tp.Tensor | None = None,
    rollout_steps: int | None = None,
    rollout_weight: float = 1.0,
    target_reward: tp.Tensor | None = None,
    target_done: tp.Tensor | None = None,
) -> tuple[tp.Tensor, dict[str, tp.Tensor]]:
    """Compute V-JEPA 2-AC teacher-forcing + multi-step rollout latent L1 loss."""
    return model.jepa_loss(
        z_seq,
        actions,
        states=states,
        rollout_steps=rollout_steps,
        rollout_weight=rollout_weight,
        target_reward=target_reward,
        target_done=target_done,
    )


__all__ = [
    "ActionConditionedJEPA",
    "ActionFlowExpert",
    "ActionSpaceSpec",
    "AsymmetricActorCritic",
    "EmbodimentNormStats",
    "EmpiricalNormalization",
    "GenericJEPAForTraining",
    "GenericVLAForTraining",
    "GenericWorldModelForTraining",
    "JEPAGeometry",
    "LatentCEMPlanner",
    "LocomotionPolicyGeometry",
    "ProprioSpec",
    "UniversalVLAModel",
    "UniversalWorldModel",
    "VLAGeometry",
    "WorldModelGeometry",
    "embodiment_stats_manifest_payload",
    "jepa_world_model_loss",
    "verify_embodiment_stats_manifest",
    "vla_flow_loss",
    "world_model_flow_loss",
]
