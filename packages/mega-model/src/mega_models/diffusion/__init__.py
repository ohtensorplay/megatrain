# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Pure-TensorPlay Diffusion, UNet2D, AutoencoderKL, dLLM, and Avatar modules.

TensorPlay-backed model classes are imported lazily so ``mega_models.diffusion.cache``
configuration objects remain zero-GPU / zero-tensorplay on cold import.
"""

from __future__ import annotations

import importlib

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AvatarChunk": ("mega_models.diffusion.dit", "AvatarChunk"),
    "AvatarFlowModel": ("mega_models.diffusion.dit", "AvatarFlowModel"),
    "FlowSampleOutput": ("mega_models.diffusion.dit", "FlowSampleOutput"),
    "UniversalBlockDiffusionLM": ("mega_models.diffusion.dit", "UniversalBlockDiffusionLM"),
    "UniversalDiTModel": ("mega_models.diffusion.dit", "UniversalDiTModel"),
    "UnifiedDiffusionScheduler": ("mega_models.diffusion.latent", "UnifiedDiffusionScheduler"),
    "UniversalAutoencoderKL": ("mega_models.diffusion.latent", "UniversalAutoencoderKL"),
    "UniversalUNet2D": ("mega_models.diffusion.latent", "UniversalUNet2D"),
}


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    return getattr(importlib.import_module(mod_name), attr_name)


__all__ = sorted(_LAZY_EXPORTS)
