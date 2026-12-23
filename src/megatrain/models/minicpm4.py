# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""MiniCPM4 training adapter — zero-duplication specialization of ``GenericCausalLMForTraining``.

All model geometry, rotary cache, attention, MLP, and weight loading live in
:mod:`megainfer.contracts` and :mod:`megatrain.models.generic_causal_lm`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import tensorplay as tp
from megainfer.contracts.geometry import CausalLMGeometry as MiniCPM4Config
from megainfer.contracts.rotary import RotaryCache as TrainingRotary

from megatrain.models.generic_causal_lm import (
    GenericCausalLMForTraining,
    load_generic_weights,
)


class MiniCPM4Error(RuntimeError):
    """Raised for an invalid MiniCPM4 checkpoint for training."""


class MiniCPM4ForCausalLM(GenericCausalLMForTraining):
    """Thin typed alias over :class:`GenericCausalLMForTraining` for MiniCPM4."""

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        *,
        device: Any = "cuda",
        dtype: Any = tp.bfloat16,
    ) -> tuple[MiniCPM4ForCausalLM, dict[str, int]]:
        config = MiniCPM4Config.from_path(model_path)
        if config.model_type != "minicpm":
            raise MiniCPM4Error("checkpoint is not a MiniCPMForCausalLM model")
        model = cls(config, device=device, dtype=dtype)
        return model, load_weights(model, model_path)


def load_weights(model: MiniCPM4ForCausalLM, model_path: str | Path) -> dict[str, int]:
    """Load a MiniCPM4 safetensors checkpoint via the unified generic loader."""
    try:
        return load_generic_weights(model, model_path)
    except RuntimeError as exc:
        raise MiniCPM4Error(str(exc)) from exc


__all__ = [
    "MiniCPM4Config",
    "MiniCPM4Error",
    "MiniCPM4ForCausalLM",
    "TrainingRotary",
    "load_weights",
]
