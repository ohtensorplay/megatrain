# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""DoRA (Weight-Decomposed Low-Rank Adaptation) training variant.

The pretrained weight plus its low-rank update is decomposed into a trainable
per-output-row magnitude and a normalized direction. The magnitude is
initialized from the base weight row norm and ``lora_B`` starts at zero, so
injection introduces zero perturbation at step zero.

Export writes standard ``adapter_config.json`` + ``adapter_model.safetensors``
containing ``lora_A``, ``lora_B``, and ``lora_magnitude_vector`` entries.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from tensorplay.nn import init as nn_init

from .base import LoRAError, _is_linear_like


@dataclass(frozen=True, slots=True)
class DoRAConfig:
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    use_rslora: bool = False
    init_method: str = "kaiming"
    milora_top_k: int = 64
    init_seed: int = 42

    def __post_init__(self) -> None:
        if self.r < 1:
            raise LoRAError("DoRA rank must be positive")
        if self.lora_alpha < 1:
            raise LoRAError("lora_alpha must be positive")
        if not 0.0 <= self.lora_dropout < 1.0:
            raise LoRAError("lora_dropout must be in [0, 1)")
        if not self.target_modules:
            raise LoRAError("target_modules must not be empty")
        if self.init_method not in ("kaiming", "milora_zero", "pissa_zero"):
            raise LoRAError(
                f"unsupported init_method {self.init_method!r}; "
                "expected 'kaiming', 'milora_zero', or 'pissa_zero'"
            )
        if self.milora_top_k < 1:
            raise LoRAError("milora_top_k must be positive")
        object.__setattr__(self, "target_modules", tuple(self.target_modules))

    @property
    def scaling(self) -> float:
        if self.use_rslora:
            return self.lora_alpha / math.sqrt(self.r)
        return self.lora_alpha / self.r


class DoRALinear(nn.Module):
    """One DoRA-wrapped linear layer (magnitude + normalized direction)."""

    def __init__(self, base: nn.Linear, config: DoRAConfig, *, layer_index: int = 0) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False
        in_features = int(base.weight.shape[1])
        out_features = int(base.weight.shape[0])
        dtype = base.weight.dtype
        self.lora_A = nn.Parameter(
            tp.zeros((config.r, in_features), dtype=dtype, device=base.weight.device),
            requires_grad=True,
        )
        self.lora_B = nn.Parameter(
            tp.zeros((out_features, config.r), dtype=dtype, device=base.weight.device),
            requires_grad=True,
        )
        if config.init_method == "kaiming":
            nn_init.kaiming_uniform_(self.lora_A.data, a=5**0.5)
        else:
            from .init_svd import init_lora_a_svd

            self.lora_A.data = init_lora_a_svd(
                base.weight,
                config.r,
                method=config.init_method,
                top_k=config.milora_top_k,
                seed=config.init_seed + layer_index,
            )
        nn_init.zeros_(self.lora_B.data)
        w_f32 = base.weight.detach().to(tp.float32)
        base_norm_sq = (w_f32 * w_f32).sum(dim=1)
        self.register_buffer("_base_weight_norm_sq", base_norm_sq, persistent=False)
        self.magnitude = nn.Parameter(base_norm_sq.sqrt().to(dtype), requires_grad=True)
        self.dropout = nn.Dropout(config.lora_dropout) if config.lora_dropout > 0 else None
        self.scaling = config.scaling

    def _direction_norm(self) -> Any:
        # Exact low-rank identity avoiding O(out * in) FP32 dense materialization:
        # ||W + s * B @ A||_2^2 = ||W||_2^2 + 2s * sum_k B[:,k] (A W^T)[k,:]
        #                       + s^2 * sum_k (B (A A^T))[:,k] B[:,k]
        with tp.no_grad():
            a_det = self.lora_A.detach()
            b_f = self.lora_B.detach().to(tp.float32)
            base_w = self.base.weight.detach()
            aw = F.linear(a_det.to(base_w.dtype), base_w).to(tp.float32)  # [r, out]
            a_f = a_det.to(tp.float32)
            aa_t = a_f @ a_f.t()  # [r, r]
            s = float(self.scaling)
            cross = (b_f * aw.t()).sum(dim=1)
            delta_sq = ((b_f @ aa_t) * b_f).sum(dim=1)
            norm_sq = (
                self._base_weight_norm_sq.to(device=b_f.device, dtype=tp.float32)
                + (2.0 * s) * cross
                + (s * s) * delta_sq
            )
            return norm_sq.clamp(min=1.0e-12).sqrt().to(self.magnitude.dtype)

    def forward(self, x: Any) -> Any:
        base_out = self.base(x)
        source = self.dropout(x) if self.dropout is not None else x
        source = source.to(self.lora_A.dtype)
        delta = F.linear(F.linear(source, self.lora_A), self.lora_B) * self.scaling
        scale = self.magnitude / self._direction_norm()
        result = scale * (base_out + delta)
        if self.training and self.dropout is not None:
            correction = self.base(source - x)
            result = result + (scale - 1.0) * correction
        return result


class DoRAState:
    """Injected DoRA layers plus standard adapter export."""

    def __init__(self, config: DoRAConfig, layers: dict[str, DoRALinear]) -> None:
        self.config = config
        self.layers = layers
        self.packed_moes: dict[str, Any] = {}

    @property
    def parameter_count(self) -> int:
        layer_cnt = sum(
            int(p.numel())
            for layer in self.layers.values()
            for p in layer.parameters()
            if p.requires_grad
        )
        moe_cnt = sum(
            int(p.numel())
            for moe in self.packed_moes.values()
            for grp in moe.packed_adapter_param_groups()
            for p in grp
        )
        return layer_cnt + moe_cnt

    def state_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, layer in self.layers.items():
            out[f"{name}.lora_A.default.weight"] = layer.lora_A.data
            out[f"{name}.lora_B.default.weight"] = layer.lora_B.data
            out[f"{name}.lora_magnitude_vector.default.weight"] = layer.magnitude.data
        for prefix, moe in self.packed_moes.items():
            out.update(moe.export_packed_adapter_state(prefix))
        return out

    def export(self, directory: str | Path) -> None:
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        config = self.config
        manifest = {
            "peft_type": "LORA",
            "r": config.r,
            "lora_alpha": config.lora_alpha,
            "lora_dropout": config.lora_dropout,
            "bias": "none",
            "task_type": "CAUSAL_LM",
            "target_modules": list(config.target_modules),
            "use_rslora": config.use_rslora,
            "init_method": config.init_method,
            "milora_top_k": config.milora_top_k,
            "use_dora": True,
        }
        (root / "adapter_config.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        tp.save(self.state_dict(), root / "adapter_model.safetensors")


def inject_dora(model: nn.Module, config: DoRAConfig | None = None) -> DoRAState:
    config = config or DoRAConfig()
    targets = set(config.target_modules)
    replaced: dict[str, DoRALinear] = {}
    layer_idx = 0
    for name, module in list(model.named_modules()):
        if name.rsplit(".", 1)[-1] not in targets:
            continue
        if not _is_linear_like(module) or isinstance(module, DoRALinear):
            continue
        parent = model
        parts = name.split(".")
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], DoRALinear(module, config, layer_index=layer_idx))
        replaced[name] = getattr(parent, parts[-1])
        layer_idx += 1
    if not replaced:
        raise LoRAError(f"no DoRA target modules found for {sorted(targets)}")
    for parameter in model.parameters():
        parameter.requires_grad = False
    for layer in replaced.values():
        layer.lora_A.requires_grad = True
        layer.lora_B.requires_grad = True
        layer.magnitude.requires_grad = True
    return DoRAState(config=config, layers=replaced)


__all__ = ["DoRAConfig", "DoRALinear", "DoRAState", "inject_dora"]
