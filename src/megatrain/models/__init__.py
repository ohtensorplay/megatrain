# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""First-party TensorPlay model implementations used by training.

Imports are lazy: a model family may depend on an optional serving package, and
importing the family must not be required just to reach another one.
"""

from __future__ import annotations

import importlib

_EXPORTS = {
    "MiniCPM4Config": ".minicpm4",
    "MiniCPM4ForCausalLM": ".minicpm4",
    "Qwen4ForCausalLM": ".qwen4",
    "Qwen4TextConfig": ".qwen4",
}


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(module, __name__), name)


def __dir__() -> list[str]:
    return sorted(__all__)


__all__ = sorted(_EXPORTS)
