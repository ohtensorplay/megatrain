# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Differentiable Diffusion (DiT / dLLM) & Talking Avatar training entrypoints.

Reuses the pure-TensorPlay modules from ``mega_models.diffusion`` and specs
from ``mega_spec.diffusion`` with zero serving-runtime imports.
"""

from __future__ import annotations

from mega_models.diffusion import (
    AvatarFlowModel,
    UnifiedDiffusionScheduler,
    UniversalAutoencoderKL,
    UniversalBlockDiffusionLM,
    UniversalDiTModel,
    UniversalUNet2D,
)
from mega_spec.diffusion import (
    AutoencoderKLGeometry,
    AvatarGeometry,
    BlockDiffusionLMGeometry,
    DiffusionSchedulerSpec,
    DiTGeometry,
    UNet2DGeometry,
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
