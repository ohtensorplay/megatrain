# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""LoRA variants for TensorPlay training.

Layout:
    base          -- canonical LoRA: config, injection, freeze, adapter export/load
    init_svd      -- base-immutable orthogonal SVD subspace init (MiLoRA-Zero / PiSSA-Zero)
    adapter_merge -- post-hoc multi-LoRA adapter merging (Linear / TIES / DARE-TIES)
    qlora         -- frozen NF4 base + bf16 LoRA (QLoRA variant)
    dora          -- magnitude/direction decomposition (DoRA variant)
    variants      -- rsLoRA scaling helper and LoRA+ dual learning rates
"""

from .adapter_merge import VALID_MERGE_METHODS, merge_lora_adapters
from .base import (
    LoraConfig,
    LoRAError,
    LoRALinear,
    LoRAState,
    inject_lora,
    load_lora,
    verify_adapter_scaling,
)
from .dora import DoRAConfig, DoRALinear, DoRAState, inject_dora
from .init_svd import VALID_INIT_METHODS, compute_top_right_singular_basis, init_lora_a_svd
from .merge import merge_adapter_into_checkpoint, merge_lora
from .qlora import (
    NF4Linear,
    QLoRAConfig,
    QLoRAError,
    dequantize_nf4,
    inject_qlora,
    quantize_nf4,
)
from .quant_base import (
    FrozenFP8Linear,
    FrozenInt4Linear,
    inject_quant_lora,
    quantize_linears_w4a16,
)
from .variants import lora_plus_optimizer, rslora_scaling

__all__ = [
    "DoRAConfig",
    "DoRALinear",
    "DoRAState",
    "FrozenFP8Linear",
    "FrozenInt4Linear",
    "LoRAError",
    "LoRALinear",
    "LoRAState",
    "LoraConfig",
    "NF4Linear",
    "QLoRAConfig",
    "QLoRAError",
    "VALID_INIT_METHODS",
    "VALID_MERGE_METHODS",
    "compute_top_right_singular_basis",
    "dequantize_nf4",
    "init_lora_a_svd",
    "inject_dora",
    "inject_lora",
    "inject_qlora",
    "inject_quant_lora",
    "load_lora",
    "lora_plus_optimizer",
    "merge_adapter_into_checkpoint",
    "merge_lora",
    "merge_lora_adapters",
    "quantize_linears_w4a16",
    "quantize_nf4",
    "rslora_scaling",
    "verify_adapter_scaling",
]
