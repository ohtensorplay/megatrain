# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Differentiable Diffusion (DiT / dLLM) & Talking Avatar training entrypoints.

Reuses the pure-TensorPlay SSOT modules from ``megainfer.contracts.diffusion_modules``
with zero serving-runtime imports and zero code duplication.
"""

from __future__ import annotations

from megainfer.contracts.diffusion import (
    AutoencoderKLGeometry,
    AvatarGeometry,
    BlockDiffusionLMGeometry,
    DiffusionSchedulerSpec,
    DiTGeometry,
    UNet2DGeometry,
)
from megainfer.contracts.diffusion_modules import (
    AvatarFlowModel,
    UnifiedDiffusionScheduler,
    UniversalAutoencoderKL,
    UniversalBlockDiffusionLM,
    UniversalDiTModel,
    UniversalUNet2D,
)

GenericDiTForTraining = UniversalDiTModel
GenericBlockDiffusionLMForTraining = UniversalBlockDiffusionLM
GenericAvatarForTraining = AvatarFlowModel
GenericUNet2DForTraining = UniversalUNet2D
GenericAutoencoderKL = UniversalAutoencoderKL

__all__ = [
    "AutoencoderKLGeometry",
    "AvatarFlowModel",
    "AvatarGeometry",
    "BlockDiffusionLMGeometry",
    "DiffusionSchedulerSpec",
    "DiTGeometry",
    "GenericAutoencoderKL",
    "GenericAvatarForTraining",
    "GenericBlockDiffusionLMForTraining",
    "GenericDiTForTraining",
    "GenericUNet2DForTraining",
    "UNet2DGeometry",
    "UnifiedDiffusionScheduler",
    "UniversalAutoencoderKL",
    "UniversalBlockDiffusionLM",
    "UniversalDiTModel",
    "UniversalUNet2D",
]
