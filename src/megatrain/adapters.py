# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Modality-agnostic batch adapters, frozen auxiliary specs, and native EMA for megaTrain.

Decouples :class:`megatrain.BaseTrainer` from token-only ``input_ids``/``loss_mask``
assumptions so vision, latent diffusion (UNet2D / DiT), multimodal, embodied, and
distillation workloads reuse the exact same optimizer, AMP, compile, parallelism,
and SHA-256 MEGA checkpoint machinery.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import tensorplay as tp
from tensorplay.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn


@runtime_checkable
class BatchAdapter(Protocol):
    """Protocol teaching ``BaseTrainer`` how to size, slice, move, and weight any batch."""

    def batch_size(self, batch: Any) -> int: ...

    def slice(self, batch: Any, start: int, stop: int) -> Any: ...

    def to_device(self, batch: Any, device: str) -> Any: ...

    def loss_weight(self, micro_batch: Any) -> float: ...


class DictBatchAdapter:
    """Adapter for arbitrary ``dict[str, Any]`` batches (vision, diffusion, multimodal).

    * ``batch_size`` inspects ``batch_size_key`` (or the first tensor/list entry).
    * ``slice`` slices every tensor or list/tuple whose length along dim-0 matches
      the batch size; scalars and global metadata pass through unchanged.
    * ``to_device`` moves ``tp.Tensor`` values to ``device`` (respecting ``non_blocking``).
    * ``loss_weight`` returns ``weight_key`` sum when provided, otherwise the
      microbatch row count so gradient accumulation is exact across uneven shards.
    """

    def __init__(
        self,
        *,
        batch_size_key: str | None = None,
        weight_key: str | None = None,
        non_blocking: bool = False,
    ) -> None:
        self.batch_size_key = batch_size_key
        self.weight_key = weight_key
        self.non_blocking = non_blocking
        self._device_cache: dict[Any, Any] = {}

    def batch_size(self, batch: Mapping[str, Any]) -> int:
        if self.batch_size_key is not None:
            val = batch[self.batch_size_key]
            return int(val.shape[0]) if hasattr(val, "shape") else len(val)
        for val in batch.values():
            shape = getattr(val, "shape", None)
            if shape is not None and len(shape) > 0:
                return int(shape[0])
            if isinstance(val, (list, tuple)):
                return len(val)
        raise ValueError("DictBatchAdapter could not infer batch_size from empty/scalar dict")

    def slice(self, batch: Mapping[str, Any], start: int, stop: int) -> dict[str, Any]:
        total = self.batch_size(batch)
        out: dict[str, Any] = {}
        for key, val in batch.items():
            shape = getattr(val, "shape", None)
            if (
                shape is not None
                and len(shape) > 0
                and int(shape[0]) == total
                or isinstance(val, list)
                and len(val) == total
                or isinstance(val, tuple)
                and len(val) == total
            ):
                out[key] = val[start:stop]
            else:
                out[key] = val
        return out

    def to_device(self, batch: Mapping[str, Any], device: Any) -> dict[str, Any]:
        if isinstance(device, tp.device):
            target = device
        else:
            target = self._device_cache.get(device)
            if target is None:
                target = tp.device(device)
                self._device_cache[device] = target
        tensor_cls = tp.Tensor
        for val in batch.values():
            if isinstance(val, tensor_cls) and val.device != target:
                nb = self.non_blocking
                return {
                    key: (
                        v.to(target, non_blocking=nb)
                        if isinstance(v, tensor_cls) and v.device != target
                        else v
                    )
                    for key, v in batch.items()
                }
        return batch if isinstance(batch, dict) else dict(batch)

    def loss_weight(self, micro_batch: Mapping[str, Any]) -> float:
        if self.weight_key is not None and self.weight_key in micro_batch:
            w = micro_batch[self.weight_key]
            if isinstance(w, tp.Tensor):
                return float(w.float().sum().item())
            return float(w)
        return float(self.batch_size(micro_batch))


@dataclass(frozen=True, slots=True)
class AuxModuleSpec:
    """Declaration of a frozen auxiliary module (e.g. SD-VAE, DINOv2, WRN) on ``BaseTrainer``.

    Auxiliary modules are excluded from the optimizer, gradient clipping, EMA,
    and FSDP/DDP parameter reduction, while receiving automatic device placement,
    eval-mode locking, and optional per-method ``tp.compile``.
    """

    module: Any
    force_eval: bool = True
    move_to_device: bool = True
    compile_methods: tuple[str, ...] = ()


class EMAHelper:
    """First-class EMA shadow wrapper backed by ``tensorplay.optim.swa_utils.AveragedModel``.

    Uses TensorPlay's native ``_foreach_lerp_`` multi-tensor EMA kernel when
    available, keeps shadow parameters in eval/no-grad mode, copies buffers, and
    integrates cleanly with ``BaseTrainer`` MEGA SHA-256 checkpoints.
    """

    def __init__(
        self,
        model: tp.nn.Module,
        *,
        decay: float = 0.999,
        warmup_steps: int = 0,
        device: Any | None = None,
    ) -> None:
        if not 0.0 <= decay <= 1.0:
            raise ValueError(f"ema_decay must be in [0, 1], got {decay}")
        if warmup_steps < 0:
            raise ValueError(f"ema_warmup_steps must be >= 0, got {warmup_steps}")
        self.decay = float(decay)
        self.warmup_steps = int(warmup_steps)
        self._updates = 0
        self._ema_primed = False
        self._averaged = AveragedModel(
            model,
            device=device,
            multi_avg_fn=get_ema_multi_avg_fn(self.decay),
            use_buffers=False,
        )
        self._averaged.module.eval().requires_grad_(False)

    @property
    def module(self) -> tp.nn.Module:
        return self._averaged.module

    @tp.no_grad()
    def update(self, model: tp.nn.Module) -> None:
        self._updates += 1
        if self._updates <= self.warmup_steps:
            for ep, mp in zip(self.module.parameters(), model.parameters(), strict=True):
                ep.copy_(mp.detach().to(device=ep.device, dtype=ep.dtype))
            self._averaged.n_averaged.fill_(self._updates)
            self._ema_primed = True
        else:
            # Ensure EMA applies lerp immediately rather than overwriting on step 1
            if not self._ema_primed:
                self._averaged.n_averaged.fill_(1)
                self._ema_primed = True
            self._averaged.update_parameters(model)
        for eb, mb in zip(self.module.buffers(), model.buffers(), strict=True):
            eb.copy_(mb.detach().to(device=eb.device, dtype=eb.dtype))

    def state_dict(self) -> dict[str, Any]:
        return {
            "module": self.module.state_dict(),
            "updates": self._updates,
            "decay": self.decay,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if "module" in state and isinstance(state["module"], Mapping):
            self.module.load_state_dict(state["module"])
            self._updates = int(state.get("updates", 0))
            self._averaged.n_averaged.fill_(max(self._updates, 1))
        else:
            # Backward-compatible load of raw model state_dict
            self.module.load_state_dict(dict(state))
            self._averaged.n_averaged.fill_(1)
        self._ema_primed = True


def prepare_aux_module(spec: AuxModuleSpec | Any, device: str) -> Any:
    """Normalize an auxiliary module or ``AuxModuleSpec`` for frozen use on ``device``."""

    if not isinstance(spec, AuxModuleSpec):
        spec = AuxModuleSpec(module=spec)
    mod = spec.module
    if spec.move_to_device and hasattr(mod, "to"):
        mod = mod.to(device)
    if spec.force_eval:
        if hasattr(mod, "eval"):
            mod.eval()
        if hasattr(mod, "requires_grad_"):
            mod.requires_grad_(False)
    for method_name in spec.compile_methods:
        fn = getattr(mod, method_name)
        setattr(mod, method_name, tp.compile(fn))
    return mod


def clone_module_for_eval(model: tp.nn.Module) -> tp.nn.Module:
    return copy.deepcopy(model).eval().requires_grad_(False)


__all__ = [
    "AuxModuleSpec",
    "BatchAdapter",
    "DictBatchAdapter",
    "EMAHelper",
    "clone_module_for_eval",
    "prepare_aux_module",
]
