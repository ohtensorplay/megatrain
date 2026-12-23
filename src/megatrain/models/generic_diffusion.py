# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Differentiable Diffusion (DiT / dLLM) & Talking Avatar training entrypoints.

Reuses the pure-TensorPlay SSOT modules from ``megainfer.contracts.diffusion_modules``
with zero serving-runtime imports and zero code duplication.
"""

from __future__ import annotations

from megainfer.contracts.diffusion import (
    AvatarGeometry,
    BlockDiffusionLMGeometry,
    DiTGeometry,
)
from megainfer.contracts.diffusion_modules import (
    AvatarFlowModel,
    UniversalBlockDiffusionLM,
    UniversalDiTModel,
)

GenericDiTForTraining = UniversalDiTModel
GenericBlockDiffusionLMForTraining = UniversalBlockDiffusionLM
GenericAvatarForTraining = AvatarFlowModel

__all__ = [
    "BlockDiffusionLMGeometry",
    "DiTGeometry",
    "AvatarFlowModel",
    "AvatarGeometry",
    "GenericBlockDiffusionLMForTraining",
    "GenericDiTForTraining",
    "GenericAvatarForTraining",
    "UniversalBlockDiffusionLM",
    "UniversalDiTModel",
]
