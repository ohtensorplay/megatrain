# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""First-party TensorPlay model implementations used by training.

Imports are lazy: a model family may depend on an optional serving package, and
importing the family must not be required just to reach another one.
"""

from __future__ import annotations

import importlib

_EXPORTS = {
    "ActionConditionedJEPA": ".generic_vla",
    "ActionFlowExpert": ".generic_vla",
    "ActionSpaceSpec": ".generic_vla",
    "AsymmetricActorCritic": ".generic_vla",
    "AutoencoderKLGeometry": ".generic_diffusion",
    "BlockDiffusionLMGeometry": ".generic_diffusion",
    "CUAAction": ".generic_cua",
    "CUAActionSpaceSpec": ".generic_cua",
    "CUADeploymentVerificationBundle": ".generic_cua",
    "CUASafetyPolicy": ".generic_cua",
    "CUAToolProfile": ".generic_cua",
    "CausalLMGeometry": ".generic_causal_lm",
    "CoordinateSpaceSpec": ".generic_cua",
    "DiffusionSchedulerSpec": ".generic_diffusion",
    "DiTGeometry": ".generic_diffusion",
    "AvatarGeometry": ".generic_diffusion",
    "EmbodimentNormStats": ".generic_vla",
    "EmpiricalNormalization": ".generic_vla",
    "GenericAutoencoderKL": ".generic_diffusion",
    "GenericBlockDiffusionLMForTraining": ".generic_diffusion",
    "GenericCUAForTraining": ".generic_cua",
    "GenericCausalLMConfig": ".generic_causal_lm",
    "GenericCausalLMForTraining": ".generic_causal_lm",
    "GenericDiTForTraining": ".generic_diffusion",
    "GenericAvatarForTraining": ".generic_diffusion",
    "GenericJEPAForTraining": ".generic_vla",
    "GenericMultimodalLMForTraining": ".generic_multimodal",
    "GenericNeuralOperatorForTraining": ".generic_physics",
    "GenericPhysicsWorldModelForTraining": ".generic_physics",
    "GenericTrainingGatedDeltaNet": ".generic_causal_lm",
    "GenericUNet2DForTraining": ".generic_diffusion",
    "GenericVLAForTraining": ".generic_vla",
    "GenericWorldModelForTraining": ".generic_vla",
    "JEPAGeometry": ".generic_vla",
    "LatentCEMPlanner": ".generic_vla",
    "LocomotionPolicyGeometry": ".generic_vla",
    "MHCResidual": ".mhc",
    "MTPConfigError": ".mtp",
    "MTPDecoderLayer": ".mtp",
    "MTPOutput": ".mtp",
    "ManifestCausalLMForTraining": ".generic_causal_lm",
    "MiniCPM4Config": ".minicpm4",
    "MiniCPM4ForCausalLM": ".minicpm4",
    "MultiTokenPredictionHead": ".mtp",
    "MultimodalGeometry": ".generic_multimodal",
    "NeuralOperatorGeometry": ".generic_physics",
    "PhysicalFieldSpec": ".generic_physics",
    "PhysicsAttentionBlock": ".generic_physics",
    "PhysicsFieldBatchAdapter": ".generic_physics",
    "PhysicsGroundedWorldModel": ".generic_physics",
    "PhysicsNormStats": ".generic_physics",
    "PhysicsWorldModelGeometry": ".generic_physics",
    "PortableRotaryCache": ".generic_causal_lm",
    "ProprioSpec": ".generic_vla",
    "Qwen4ForCausalLM": ".qwen4",
    "Qwen4ForTraining": ".qwen4",
    "Qwen4PLEEmbedding": ".qwen4",
    "Qwen4PerLayerLexicalEmbedding": ".qwen4",
    "Qwen4TextConfig": ".qwen4",
    "RotaryCache": ".generic_causal_lm",
    "ScreenGeometry": ".generic_cua",
    "UNet2DGeometry": ".generic_diffusion",
    "UnifiedDiffusionScheduler": ".generic_diffusion",
    "UniversalAutoencoderKL": ".generic_diffusion",
    "UniversalNeuralOperator": ".generic_physics",
    "UniversalUNet2D": ".generic_diffusion",
    "UniversalVLAModel": ".generic_vla",
    "UniversalWorldModel": ".generic_vla",
    "VLAGeometry": ".generic_vla",
    "WorldModelGeometry": ".generic_vla",
    "cua_coord_spec_manifest_payload": ".generic_cua",
    "cua_sft_loss": ".generic_cua",
    "embodiment_stats_manifest_payload": ".generic_vla",
    "jepa_world_model_loss": ".generic_vla",
    "load_mtp_weights": ".mtp",
    "physics_field_loss": ".generic_physics",
    "physics_operator_forward": ".generic_physics",
    "physics_stats_manifest_payload": ".generic_physics",
    "verify_cua_coord_spec_manifest": ".generic_cua",
    "verify_embodiment_stats_manifest": ".generic_vla",
    "verify_physics_stats_manifest": ".generic_physics",
    "vla_flow_loss": ".generic_vla",
    "world_model_flow_loss": ".generic_vla",
}


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(module, __name__), name)


def __dir__() -> list[str]:
    return sorted(__all__)


__all__ = sorted(_EXPORTS)
