# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""First-party TensorPlay model implementations used by training.

Imports are lazy: a model family may depend on an optional serving package, and
importing the family must not be required just to reach another one.
"""

from __future__ import annotations

import importlib

_EXPORTS = {
    "BlockDiffusionLMGeometry": ".generic_diffusion",
    "CausalLMGeometry": ".generic_causal_lm",
    "DiTGeometry": ".generic_diffusion",
    "AvatarGeometry": ".generic_diffusion",
    "GenericBlockDiffusionLMForTraining": ".generic_diffusion",
    "GenericCausalLMConfig": ".generic_causal_lm",
    "GenericCausalLMForTraining": ".generic_causal_lm",
    "GenericDiTForTraining": ".generic_diffusion",
    "GenericAvatarForTraining": ".generic_diffusion",
    "GenericMultimodalLMForTraining": ".generic_multimodal",
    "ManifestCausalLMForTraining": ".generic_causal_lm",
    "MiniCPM4Config": ".minicpm4",
    "MiniCPM4ForCausalLM": ".minicpm4",
    "MultimodalGeometry": ".generic_multimodal",
    "PortableRotaryCache": ".generic_causal_lm",
    "Qwen4ForCausalLM": ".qwen4",
    "Qwen4TextConfig": ".qwen4",
    "RotaryCache": ".generic_causal_lm",
}


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(module, __name__), name)


def __dir__() -> list[str]:
    return sorted(__all__)


__all__ = sorted(_EXPORTS)
