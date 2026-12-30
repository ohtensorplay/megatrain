# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Canonical training-step executor shared by megaTrain and megaRL.

Centralizes AMP autocast, ``GradScaler``, microbatch gradient accumulation with
``no_sync``, global gradient clipping, optimizer/scheduler stepping, EMA shadow
updates, and deferred CUDA scalar synchronization so downstream trainers never
duplicate the step loop.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import tensorplay as tp


def as_float(value: Any) -> float:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "flatten"):
        value = value.flatten()[0]
    if hasattr(value, "item"):
        return float(value.item())
    return float(value)


def materialize_scalars(pending: list[tuple[str, Any]]) -> dict[str, float]:
    """Read a batch of scalar tensors with at most one device-to-host transfer."""
    metrics: dict[str, float] = {}
    cuda_keys: list[str] = []
    cuda_vals: list[tp.Tensor] = []
    for key, value in pending:
        if isinstance(value, tp.Tensor):
            t = value.detach()
            if t.device.type == "cuda":
                cuda_keys.append(key)
                cuda_vals.append(t.reshape(1).to(tp.float32))
            else:
                metrics[key] = float(t.reshape(1)[0].item())
        else:
            metrics[key] = float(value)
    if cuda_keys:
        by_dev: dict[Any, tuple[list[str], list[tp.Tensor]]] = {}
        for key, val in zip(cuda_keys, cuda_vals, strict=True):
            dev = val.device
            if dev not in by_dev:
                by_dev[dev] = ([], [])
            by_dev[dev][0].append(key)
            by_dev[dev][1].append(val)
        for keys_d, vals_d in by_dev.values():
            packed = vals_d[0] if len(vals_d) == 1 else tp.cat(vals_d, dim=0)
            host_vals = packed.to("cpu").tolist()
            for key, host_val in zip(keys_d, host_vals, strict=True):
                metrics[key] = float(host_val)
    return metrics


class StepMetrics(dict):
    """Dict of step metrics that defers CUDA scalar readback until first access."""

    __slots__ = ("_pending", "_materialized")

    def __init__(self, eager: dict[str, float], pending: list[tuple[str, Any]]) -> None:
        super().__init__(eager)
        self._pending = pending
        self._materialized = not pending

    def _materialize(self) -> None:
        if not self._materialized:
            self._materialized = True
            self.update(materialize_scalars(self._pending))
            self._pending = []

    def __getitem__(self, key: str) -> float:
        if not self._materialized and not super().__contains__(key):
            self._materialize()
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        if not self._materialized and not super().__contains__(key):
            self._materialize()
        return super().get(key, default)

    def __contains__(self, key: object) -> bool:
        if super().__contains__(key):
            return True
        if not self._materialized:
            self._materialize()
            return super().__contains__(key)
        return False

    def __len__(self) -> int:
        if not self._materialized:
            self._materialize()
        return super().__len__()

    def __iter__(self):
        self._materialize()
        return super().__iter__()

    def keys(self):
        self._materialize()
        return super().keys()

    def values(self):
        self._materialize()
        return super().values()

    def items(self):
        self._materialize()
        return super().items()

    def copy(self) -> dict[str, float]:
        self._materialize()
        return dict(self)

    def __repr__(self) -> str:
        self._materialize()
        return super().__repr__()

    def __eq__(self, other: object) -> bool:
        self._materialize()
        return super().__eq__(other)


@dataclass(slots=True)
class MicroBatchItem:
    """One microbatch unit fed into :meth:`StepExecutor.execute_microbatches`."""

    start: int
    stop: int
    payload: Any
    weight: float
    trimmed_len: int | None = None


class StepExecutor:
    """Canonical microbatch forward/backward/optimizer executor.

    Shared by :class:`megatrain.BaseTrainer` and downstream RL trainers
    (``megaRL.TensorPlayTrainer``). Encapsulates AMP autocast, ``GradScaler``,
    DDP/FSDP ``no_sync`` boundaries, global gradient norm clipping, optimizer &
    scheduler stepping, EMA shadow updates, and deferred CUDA scalar sync.
    """

    def __init__(
        self,
        *,
        policy: Any,
        optimizer: Any,
        device: str,
        amp: bool = False,
        amp_dtype: str = "float16",
        max_grad_norm: float | None = None,
        scheduler: Any | None = None,
        ema: Any | None = None,
        forward_fn: Callable[[Any], Any] | None = None,
        no_sync_fn: Callable[[], Any] | None = None,
        fp8_config: Any | None = None,
    ) -> None:
        self.policy = policy
        self.optimizer = optimizer
        self.device = device
        self.device_type = "cuda" if str(device).startswith("cuda") else str(device)
        self.max_grad_norm = max_grad_norm
        self.scheduler = scheduler
        self.ema = ema
        self.forward_fn = forward_fn or (lambda payload: self.policy(payload))
        self.no_sync_fn = no_sync_fn or self._default_no_sync

        self.fp8_config = fp8_config
        self.fp8_enabled = bool(fp8_config is not None and getattr(fp8_config, "enabled", True))
        if self.fp8_enabled:
            from .fp8_training import hardware_fp8_supported

            self.fp8_hardware_native = hardware_fp8_supported(device)
            self.fp8_block_size = int(getattr(fp8_config, "block_size", 128))
        else:
            self.fp8_hardware_native = False
            self.fp8_block_size = 0

        self.amp_enabled = bool(amp) and self.device_type != "cpu"
        self.amp_dtype = getattr(tp, amp_dtype) if self.amp_enabled else None
        self.scaler_enabled = self.amp_enabled and amp_dtype == "float16"
        self.scaler = tp.amp.GradScaler(self.device_type, enabled=self.scaler_enabled)

        self._opt_params = [
            param for group in self.optimizer.param_groups for param in group["params"]
        ]
        self._grads_cleared = False
        self.step_count = 0

    def _default_no_sync(self):
        cm = getattr(self.policy, "no_sync", None)
        return cm() if cm is not None else nullcontext()

    def zero_grad_if_needed(self, *, force: bool = False) -> None:
        if not force and self._grads_cleared and all(p.grad is None for p in self._opt_params):
            self._grads_cleared = False
            return
        self.optimizer.zero_grad(set_to_none=True)
        self._grads_cleared = False

    def forward_with_amp(
        self,
        payload: Any,
        *,
        forward_override: Callable[[Any], Any] | None = None,
    ) -> Any:
        fn = forward_override if forward_override is not None else self.forward_fn
        if self.amp_enabled:
            with tp.amp.autocast(self.device_type, dtype=self.amp_dtype, enabled=True):
                return fn(payload)
        return fn(payload)

    @staticmethod
    def slice_aux(
        aux: Mapping[str, Any],
        *,
        start: int,
        stop: int,
        batch_size: int,
        single_micro: bool,
        full_len: int | None = None,
        cur_len: int | None = None,
    ) -> dict[str, Any]:
        """Slice batch-aligned tensors in ``aux`` (and optionally trim sequence axis)."""
        sliced_out: dict[str, Any] = {}
        for key, value in aux.items():
            shape = getattr(value, "shape", None)
            if shape is not None and len(shape) > 0 and int(shape[0]) == batch_size:
                item = value if single_micro else value[start:stop]
                if (
                    full_len is not None
                    and cur_len is not None
                    and len(shape) >= 2
                    and int(shape[1]) == full_len
                    and cur_len < full_len
                ):
                    item = item[:, :cur_len]
                sliced_out[key] = item
            else:
                sliced_out[key] = value
        return sliced_out

    def finalize_step(self, *, dry_run: bool = False, mark_cleared: bool = False) -> Any | None:
        """Unscale, clip gradients, step optimizer/scheduler/EMA, and increment step count."""
        if self.scaler_enabled:
            self.scaler.unscale_(self.optimizer)
        grad_norm = None
        if self.max_grad_norm is not None:
            params = self._opt_params
            expected = sum(len(group["params"]) for group in self.optimizer.param_groups)
            if len(params) != expected:
                params = [
                    param for group in self.optimizer.param_groups for param in group["params"]
                ]
                self._opt_params = params
            grad_norm = tp.nn.utils.clip_grad_norm_(params, self.max_grad_norm)
        if not dry_run:
            if self.scaler_enabled:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            if self.ema is not None:
                self.ema.update(self.policy)
            self.optimizer.zero_grad(set_to_none=True)
            self._grads_cleared = mark_cleared
            self.step_count += 1
        return grad_norm

    def execute_single(
        self,
        payload: Any,
        *,
        loss_fn: Callable[..., tuple[Any, Mapping[str, Any]]],
        loss_kwargs: Mapping[str, Any] | None = None,
        aux: Mapping[str, Any] | None = None,
        forward_override: Callable[[Any], Any] | None = None,
        dry_run: bool = False,
        defer_cuda_sync: bool = True,
    ) -> dict[str, float]:
        """Fast single-microbatch step without slicing or loss-weight scaling overhead."""
        self.zero_grad_if_needed()
        output = self.forward_with_amp(payload, forward_override=forward_override)
        if loss_kwargs or aux:
            fn_kwargs = dict(loss_kwargs) if loss_kwargs else {}
            if aux:
                fn_kwargs.update(aux)
            loss, diag = loss_fn(output, payload, **fn_kwargs)
        else:
            loss, diag = loss_fn(output, payload)
        (self.scaler.scale(loss) if self.scaler_enabled else loss).backward()
        grad_norm = self.finalize_step(dry_run=dry_run, mark_cleared=True)

        loss_det = loss.detach() if hasattr(loss, "detach") else loss
        if defer_cuda_sync and self.device_type == "cuda":
            eager: dict[str, float] = {"train/step": float(self.step_count)}
            if self.scaler_enabled:
                eager["train/scale"] = float(self.scaler.get_scale())
            pending: list[tuple[str, Any]] = [("train/loss", loss_det)]
            if diag:
                for key, value in diag.items():
                    pending.append(
                        (f"train/{key}", value.detach() if hasattr(value, "detach") else value)
                    )
            if grad_norm is not None:
                pending.append(
                    (
                        "train/grad_norm",
                        grad_norm.detach() if hasattr(grad_norm, "detach") else grad_norm,
                    )
                )
            return StepMetrics(eager, pending)

        if not diag and grad_norm is None:
            metrics: dict[str, float] = {
                "train/loss": as_float(loss_det),
                "train/step": float(self.step_count),
            }
        else:
            pending_vals: list[tuple[str, Any]] = [("train/loss", loss_det)]
            for key, value in diag.items():
                pending_vals.append((f"train/{key}", value))
            if grad_norm is not None:
                pending_vals.append(("train/grad_norm", grad_norm))
            metrics = materialize_scalars(pending_vals)
            metrics["train/step"] = float(self.step_count)
        if self.scaler_enabled:
            metrics["train/scale"] = float(self.scaler.get_scale())
        return metrics

    def execute_microbatches(
        self,
        items: Iterable[MicroBatchItem],
        *,
        loss_fn: Callable[..., tuple[Any, Mapping[str, Any]]],
        loss_kwargs: Mapping[str, Any] | None = None,
        aux: Mapping[str, Any] | None = None,
        batch_size: int = 1,
        full_len: int | None = None,
        forward_override: Callable[[Any], Any] | None = None,
        dry_run: bool = False,
        on_device_accum: bool = False,
        release_micro_refs: bool = False,
        use_device_context: bool = True,
    ) -> dict[str, float]:
        """Run gradient accumulation over microbatches and perform one optimizer step."""
        micro_list = list(items)
        if not micro_list:
            raise ValueError("execute_microbatches requires at least one microbatch")
        single_micro = len(micro_list) == 1
        base_kwargs = dict(loss_kwargs or {})
        extra = dict(aux or {})

        self.zero_grad_if_needed(force=True)
        dev_cm = (
            tp.cuda.device(self.device)
            if use_device_context and self.device_type == "cuda"
            else nullcontext()
        )

        loss_terms: list[tuple[Any, float]] = []
        diag_terms: dict[str, list[tuple[Any, float]]] = {}
        loss_acc_t: Any = None
        diag_acc_t: dict[str, Any] = {}

        for index, item in enumerate(micro_list):
            output = self.forward_with_amp(item.payload, forward_override=forward_override)
            if extra:
                fn_kwargs = dict(base_kwargs)
                fn_kwargs.update(
                    self.slice_aux(
                        extra,
                        start=item.start,
                        stop=item.stop,
                        batch_size=batch_size,
                        single_micro=single_micro,
                        full_len=full_len,
                        cur_len=item.trimmed_len,
                    )
                )
            else:
                fn_kwargs = base_kwargs

            accumulation_cm = self.no_sync_fn() if index < len(micro_list) - 1 else nullcontext()
            weight = float(item.weight)
            with dev_cm, accumulation_cm:
                loss, diag = loss_fn(output, item.payload, **fn_kwargs)
                weighted = loss if weight == 1.0 else loss * weight
                (self.scaler.scale(weighted) if self.scaler_enabled else weighted).backward()

            if on_device_accum:
                with tp.no_grad():
                    l_det = loss.detach().to(tp.float32) if hasattr(loss, "detach") else float(loss)
                    l_term = l_det * weight
                    loss_acc_t = l_term if loss_acc_t is None else (loss_acc_t + l_term)
                    for key, value in diag.items():
                        v_det = (
                            value.detach().to(tp.float32)
                            if hasattr(value, "detach")
                            else float(value)
                        )
                        v_term = v_det * weight
                        prev = diag_acc_t.get(key)
                        diag_acc_t[key] = v_term if prev is None else (prev + v_term)
            else:
                loss_terms.append((loss.detach() if hasattr(loss, "detach") else loss, weight))
                for key, value in diag.items():
                    v_det = value.detach() if hasattr(value, "detach") else value
                    diag_terms.setdefault(key, []).append((v_det, weight))

            if release_micro_refs:
                del output, loss, weighted, diag, fn_kwargs

        grad_norm = self.finalize_step(dry_run=dry_run, mark_cleared=False)

        if on_device_accum:
            pending_dev: list[tuple[str, Any]] = [
                ("train/loss", loss_acc_t if loss_acc_t is not None else 0.0)
            ]
            for key, val in diag_acc_t.items():
                pending_dev.append((f"train/{key}", val))
            if grad_norm is not None:
                pending_dev.append(("train/grad_norm", grad_norm))
            metrics = materialize_scalars(pending_dev)
        elif single_micro and loss_terms[0][1] == 1.0:
            pending_single: list[tuple[str, Any]] = [("train/loss", loss_terms[0][0])]
            for key, entries in diag_terms.items():
                pending_single.append((f"train/{key}", entries[0][0]))
            if grad_norm is not None:
                pending_single.append(("train/grad_norm", grad_norm))
            metrics = materialize_scalars(pending_single)
        else:
            metrics = {}
            for key, entries in diag_terms.items():
                metrics[f"train/{key}"] = sum(as_float(v) * w for v, w in entries)
            metrics["train/loss"] = sum(as_float(v) * w for v, w in loss_terms)
            if grad_norm is not None:
                metrics["train/grad_norm"] = as_float(grad_norm)

        metrics["train/step"] = float(self.step_count)
        if self.scaler_enabled:
            metrics["train/scale"] = float(self.scaler.get_scale())
        return metrics


__all__ = [
    "MicroBatchItem",
    "StepExecutor",
    "StepMetrics",
    "as_float",
    "materialize_scalars",
]
