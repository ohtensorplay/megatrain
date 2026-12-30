# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""LoRA training layers for TensorPlay.

The injected layers keep the names of the original linear projections and
export standard ``adapter_config.json`` + ``adapter_model.safetensors``
artifacts directly loadable by ``MegaInfer`` and ``megaRL.AdapterRegistry``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from tensorplay.nn import init as nn_init


class LoRAError(RuntimeError):
    """Raised for an invalid LoRA configuration or weight export."""


@dataclass(frozen=True, slots=True)
class LoraConfig:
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
    # Rank-stabilized scaling (rsLoRA): scale by alpha / sqrt(r) instead of alpha / r.
    use_rslora: bool = False
    # Base-immutable LoRA A initialization: "kaiming" | "milora_zero" | "pissa_zero".
    init_method: str = "kaiming"
    milora_top_k: int = 64
    init_seed: int = 42

    def __post_init__(self) -> None:
        if self.r < 1:
            raise LoRAError("lora rank must be positive")
        if self.lora_alpha <= 0:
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

    @property
    def scaling(self) -> float:
        if self.use_rslora:
            return self.lora_alpha / math.sqrt(self.r)
        return self.lora_alpha / self.r


class LoRALinear(nn.Module):
    """A frozen linear layer with trainable low-rank A/B factors."""

    def __init__(self, base: nn.Linear, config: LoraConfig, *, layer_index: int = 0) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False
        in_features, out_features = int(base.weight.shape[1]), int(base.weight.shape[0])
        weight_dtype = base.weight.dtype
        self.lora_A = nn.Parameter(
            tp.zeros((config.r, in_features), dtype=weight_dtype, device=base.weight.device),
            requires_grad=True,
        )
        self.lora_B = nn.Parameter(
            tp.zeros((out_features, config.r), dtype=weight_dtype, device=base.weight.device),
            requires_grad=True,
        )
        # B stays zero under all init_methods so W_0 is never mutated and
        # Step-0 delta == 0 (Step-1 base_kl == 0.0000).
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
        self.dropout = nn.Dropout(config.lora_dropout) if config.lora_dropout > 0 else None
        self.scaling = config.scaling
        self._merged = False

    def forward(self, x: Any) -> Any:
        result = self.base(x)
        if self._merged:
            return result
        source = self.dropout(x) if self.dropout is not None else x
        if source.dtype != self.lora_A.dtype:
            source = source.to(self.lora_A.dtype)
        low_rank = F.linear(source, self.lora_A)
        if self.scaling != 1.0:
            low_rank = low_rank * self.scaling
        return result + F.linear(low_rank, self.lora_B)


@dataclass(slots=True)
class LoRAState:
    config: LoraConfig
    layers: dict[str, LoRALinear] = field(default_factory=dict)
    packed_moes: dict[str, Any] = field(default_factory=dict)
    model: nn.Module | None = field(default=None, repr=False)
    _is_merged: bool = field(default=False, init=False, repr=False)

    @property
    def parameter_count(self) -> int:
        layer_cnt = sum(
            int(layer.lora_A.numel()) + int(layer.lora_B.numel()) for layer in self.layers.values()
        )
        moe_cnt = sum(
            int(p.numel())
            for moe in self.packed_moes.values()
            for grp in moe.packed_adapter_param_groups()
            for p in grp
        )
        return layer_cnt + moe_cnt

    def state_dict(self) -> dict[str, Any]:
        """Standard adapter weight names: ``<path>.lora_A.default.weight``."""
        out: dict[str, Any] = {}
        for name, layer in self.layers.items():
            out[f"{name}.lora_A.default.weight"] = layer.lora_A.data
            out[f"{name}.lora_B.default.weight"] = layer.lora_B.data
        for prefix, moe in self.packed_moes.items():
            out.update(moe.export_packed_adapter_state(prefix))
        return out

    def export(self, directory: str | Path) -> None:
        """Write standard ``adapter_config.json`` + ``adapter_model.safetensors``."""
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
        }
        (root / "adapter_config.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        tp.save(self.state_dict(), root / "adapter_model.safetensors")

    @contextmanager
    def merged(self, *, exact_restore: bool = True) -> Iterator[LoRAState]:
        """Temporarily merge LoRA deltas in-place for zero-overhead rollout or probing.

        When ``self.model`` is bound, each dense ``LoRALinear`` is also unwrapped
        to its underlying ``nn.Linear`` inside the context so inference graphs and
        decode kernels avoid LoRA wrapper launches. On exit (including on
        exception), weights and ``LoRALinear`` wrappers are cleanly restored.

        Args:
            exact_restore: When ``True`` (default), snapshots each base weight on
                CPU before merging and restores it bit-for-bit on exit. When
                ``False``, avoids extra host memory and subtracts ``scaling * B @ A``
                back in float32 on exit.
        """
        if self._is_merged:
            yield self
            return

        entries: list[tuple[Any | None, str | None, LoRALinear, tp.Tensor | None]] = []
        self._is_merged = True
        try:
            with tp.no_grad():
                for name, mod in self.layers.items():
                    base = mod.base
                    if not isinstance(base, nn.Linear):
                        continue
                    base_w = base.weight.detach()
                    saved_cpu = base_w.to("cpu").clone() if exact_restore else None
                    dev = base_w.device
                    w_f32 = base_w.to(tp.float32)
                    a_f32 = mod.lora_A.detach().to(device=dev, dtype=tp.float32)
                    b_f32 = mod.lora_B.detach().to(device=dev, dtype=tp.float32)
                    merged_w = w_f32 + (b_f32 @ a_f32) * float(mod.scaling)
                    base.weight.data.copy_(merged_w.to(base_w.dtype).contiguous())

                    parent: Any | None = None
                    attr: str | None = None
                    if self.model is not None:
                        parts = name.split(".")
                        cand: Any = self.model
                        for part in parts[:-1]:
                            cand = getattr(cand, part)
                        if getattr(cand, parts[-1], None) is mod:
                            parent = cand
                            attr = parts[-1]
                            setattr(parent, attr, base)
                    if parent is None:
                        mod._merged = True
                    entries.append((parent, attr, mod, saved_cpu))
            yield self
        finally:
            with tp.no_grad():
                for parent, attr, mod, saved_cpu in reversed(entries):
                    base_w = mod.base.weight
                    if saved_cpu is not None:
                        base_w.data.copy_(
                            saved_cpu.to(device=base_w.device, dtype=base_w.dtype).contiguous()
                        )
                    else:
                        dev = base_w.device
                        w_f32 = base_w.detach().to(tp.float32)
                        a_f32 = mod.lora_A.detach().to(device=dev, dtype=tp.float32)
                        b_f32 = mod.lora_B.detach().to(device=dev, dtype=tp.float32)
                        restored = w_f32 - (b_f32 @ a_f32) * float(mod.scaling)
                        base_w.data.copy_(restored.to(base_w.dtype).contiguous())
                    if parent is not None and attr is not None:
                        setattr(parent, attr, mod)
                    mod._merged = False
            self._is_merged = False


def _is_linear_like(module: Any) -> bool:
    """Accept ``nn.Linear`` and frozen quantized linears with a weight view."""
    if isinstance(module, nn.Linear):
        return True
    return (
        hasattr(module, "in_features")
        and hasattr(module, "out_features")
        and hasattr(module, "weight")
        and callable(module)
    )


def inject_lora(model: nn.Module, config: LoraConfig) -> LoRAState:
    """Replace ``config.target_modules`` linears in-place and freeze the base."""
    targets = set(config.target_modules)
    replaced: dict[str, LoRALinear] = {}
    layer_idx = 0
    for name, module in list(model.named_modules()):
        if name.rsplit(".", 1)[-1] not in targets:
            continue
        if not _is_linear_like(module) or isinstance(module, LoRALinear):
            continue
        parent = model
        parts = name.split(".")
        for part in parts[:-1]:
            parent = getattr(parent, part)
        wrapped = LoRALinear(module, config, layer_index=layer_idx)
        setattr(parent, parts[-1], wrapped)
        replaced[name] = wrapped
        layer_idx += 1
    if not replaced:
        raise LoRAError(f"no target modules found for {sorted(targets)}")
    for parameter in model.parameters():
        parameter.requires_grad = False
    for layer in replaced.values():
        layer.lora_A.requires_grad = True
        layer.lora_B.requires_grad = True
    return LoRAState(config=config, layers=replaced, model=model)


def _read_adapter_manifest(directory: str | Path) -> tuple[Path, dict[str, Any]]:
    root = Path(directory)
    cfg_path = root / "adapter_config.json"
    if not cfg_path.is_file():
        raise LoRAError(f"missing adapter_config.json in {root}")
    manifest = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise LoRAError(f"invalid adapter_config.json in {root}: expected JSON object")
    if "r" not in manifest or "lora_alpha" not in manifest:
        raise LoRAError(f"adapter_config.json in {root} must define both 'r' and 'lora_alpha'")
    return cfg_path, manifest


def _config_from_manifest(manifest: Mapping[str, Any]) -> LoraConfig:
    raw_alpha = manifest["lora_alpha"]
    alpha_f = float(raw_alpha)
    lora_alpha: int | float = int(alpha_f) if alpha_f.is_integer() else alpha_f
    saved_init = str(manifest.get("init_method", "kaiming"))
    saved_top_k = int(manifest.get("milora_top_k", 64))
    valid_inits = ("kaiming", "milora_zero", "pissa_zero")
    raw_targets = manifest.get("target_modules", ())
    targets = (raw_targets,) if isinstance(raw_targets, str) else tuple(str(m) for m in raw_targets)
    return LoraConfig(
        r=int(manifest["r"]),
        lora_alpha=lora_alpha,  # type: ignore[arg-type]
        lora_dropout=float(manifest.get("lora_dropout", 0.0)),
        target_modules=targets,
        use_rslora=bool(manifest.get("use_rslora", False)),
        init_method=saved_init if saved_init in valid_inits else "kaiming",
        milora_top_k=saved_top_k,
    )


def verify_adapter_scaling(
    state: LoRAState,
    directory: str | Path,
    *,
    tol: float = 1e-6,
) -> float:
    """Verify every injected LoRA layer matches the exact scaling in ``adapter_config.json``.

    Args:
        state: Active :class:`LoRAState` whose layers and config are checked.
        directory: Adapter directory containing ``adapter_config.json``.
        tol: Maximum permitted absolute deviation from expected scaling (default ``1e-6``).

    Returns:
        The expected scaling factor from ``adapter_config.json``.

    Raises:
        LoRAError: If ``adapter_config.json`` is invalid, no layers are present,
            or any ``LoRALinear.scaling`` (or ``state.config.scaling``) deviates
            from the manifest scaling by more than ``tol``.
    """
    cfg_path, manifest = _read_adapter_manifest(directory)
    r = int(manifest["r"])
    lora_alpha = float(manifest["lora_alpha"])
    if r < 1 or lora_alpha <= 0.0:
        raise LoRAError(f"invalid scaling parameters in {cfg_path}: r={r}, lora_alpha={lora_alpha}")
    use_rslora = bool(manifest.get("use_rslora", False))
    expected = lora_alpha / math.sqrt(r) if use_rslora else lora_alpha / float(r)

    if not state.layers:
        raise LoRAError(f"cannot verify scaling against {cfg_path}: LoRAState has no layers")

    cfg_scaling = float(state.config.scaling)
    if abs(cfg_scaling - expected) > tol:
        raise LoRAError(
            f"adapter config scaling mismatch against {cfg_path}: "
            f"state.config.scaling={cfg_scaling:.8f} vs expected={expected:.8f} "
            f"(r={r}, lora_alpha={lora_alpha}, use_rslora={use_rslora})"
        )

    for name, layer in state.layers.items():
        actual = float(layer.scaling)
        if abs(actual - expected) > tol:
            raise LoRAError(
                f"adapter scaling mismatch on layer {name!r} against {cfg_path}: "
                f"actual={actual:.8f} vs expected={expected:.8f} "
                f"(r={r}, lora_alpha={lora_alpha}, use_rslora={use_rslora})"
            )
    return float(expected)


def load_lora(
    model: nn.Module,
    directory: str | Path,
    *,
    strict_scaling: bool = True,
) -> LoRAState:
    """Load an exported adapter into ``model`` strictly from ``adapter_config.json``.

    Automatically reads ``r``, ``lora_alpha``, ``use_rslora``, ``target_modules``,
    and ``init_method`` from ``adapter_config.json`` and injects (or reuses
    matching pre-injected) ``LoRALinear`` layers with exact scaling.

    Args:
        model: Base model (or model already wrapped with matching ``LoRALinear`` layers).
        directory: Adapter directory containing ``adapter_config.json`` and
            ``adapter_model.safetensors``.
        strict_scaling: When ``True`` (default), verifies every ``LoRALinear.scaling``
            matches ``adapter_config.json`` within ``1e-6`` via
            :func:`verify_adapter_scaling`.
    """
    root = Path(directory)
    _, manifest = _read_adapter_manifest(root)
    config = _config_from_manifest(manifest)

    st_path = root / "adapter_model.safetensors"
    if not st_path.is_file():
        raise LoRAError(f"missing adapter_model.safetensors in {root}")

    targets = set(config.target_modules)
    existing: dict[str, LoRALinear] = {
        name: mod
        for name, mod in model.named_modules()
        if isinstance(mod, LoRALinear) and name.rsplit(".", 1)[-1] in targets
    }

    if existing:
        for name, layer in existing.items():
            actual_r = int(layer.lora_A.shape[0])
            if actual_r != config.r:
                raise LoRAError(
                    f"pre-injected LoRA rank mismatch on {name!r}: "
                    f"model has r={actual_r}, adapter_config.json has r={config.r}"
                )
        state = LoRAState(config=config, layers=existing, model=model)
        if strict_scaling:
            verify_adapter_scaling(state, root)
    else:
        # Skip expensive SVD init before immediately overwriting A/B with saved weights.
        inject_cfg = (
            LoraConfig(
                r=config.r,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                target_modules=config.target_modules,
                use_rslora=config.use_rslora,
                init_method="kaiming",
                milora_top_k=config.milora_top_k,
            )
            if config.init_method != "kaiming"
            else config
        )
        state = inject_lora(model, inject_cfg)
        state.config = config
        if strict_scaling:
            verify_adapter_scaling(state, root)

    weights = tp.load(st_path, map_location="cpu")
    _assign(state, weights, strict=True)
    return state


def _assign(state: LoRAState, weights: Mapping[str, Any], *, strict: bool) -> None:
    missing: list[str] = []
    for name, layer in state.layers.items():
        for factor in ("A", "B"):
            key = f"{name}.lora_{factor}.default.weight"
            value = weights.get(key)
            if value is None:
                missing.append(key)
                continue
            target = layer.lora_A if factor == "A" else layer.lora_B
            target.data = value.to(device=target.device, dtype=target.dtype)
    if strict and missing:
        raise LoRAError(f"adapter is missing {len(missing)} tensors: {missing[:4]}")


__all__ = [
    "LoRAError",
    "LoRALinear",
    "LoRAState",
    "LoraConfig",
    "inject_lora",
    "load_lora",
    "verify_adapter_scaling",
]
