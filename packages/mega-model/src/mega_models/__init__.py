# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Modular pure-TensorPlay model definitions shared across Mega runtimes.

Subpackages:
- ``mega_models.llm``: Rotary embeddings, FP8 blockwise dequantization, GatedDeltaNet, KimiDeltaAttention, GatedRMSNorm
- ``mega_models.vision``: UniversalVisionTower (incl. 5D Conv3d ViT), UniversalAudioTower
- ``mega_models.diffusion``: DiT, UNet2D, AutoencoderKL, BlockDiffusionLM, Avatar, diffusion caches
- ``mega_models.embodied``: VLA, WorldModel, AsymmetricActorCritic, JEPA, LatentCEMPlanner
- ``mega_models.physics``: NeuralOperator, PhysicsGroundedWorldModel
- ``mega_models.cua``: CUA geometry and action parsing helpers
"""

from __future__ import annotations

__all__ = [
    "cua",
    "diffusion",
    "embodied",
    "llm",
    "physics",
    "vision",
]
