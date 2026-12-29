# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""First-class CNN, Swin Transformer, and ViT training support via ``tensorplay.vision``.

Connects ``tensorplay.vision.models`` (ResNet, ConvNeXt, Swin v1/v2, ViT,
MobileNet, EfficientNet, etc.) directly into :class:`megatrain.BaseTrainer`
(``TrainRuntime``) with zero boilerplate and full reuse of ``StepExecutor``,
``ParallelPlan``, AMP, EMA, and DCP checkpointing.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import tensorplay as tp
import tensorplay.nn.functional as F

from .adapters import BatchAdapter


@dataclass(slots=True)
class VisionBatch:
    """Typed image classification / dense-vision training batch."""

    images: tp.Tensor
    targets: tp.Tensor
    sample_weights: tp.Tensor | None = None

    @property
    def size(self) -> int:
        return int(self.images.shape[0])


class VisionBatchAdapter:
    """``BatchAdapter`` for :class:`VisionBatch`, ``(images, targets)`` tuples, or dicts."""

    def __init__(self, *, non_blocking: bool = False) -> None:
        self.non_blocking = bool(non_blocking)

    @staticmethod
    def _coerce(batch: Any) -> VisionBatch:
        if isinstance(batch, VisionBatch):
            return batch
        if isinstance(batch, Mapping):
            images = batch.get("images")
            if images is None:
                images = batch["pixel_values"]
            targets = batch.get("targets")
            if targets is None:
                targets = batch["labels"]
            return VisionBatch(
                images=images,
                targets=targets,
                sample_weights=batch.get("sample_weights"),
            )
        if isinstance(batch, (tuple, list)) and len(batch) >= 2:
            weights = batch[2] if len(batch) >= 3 else None
            return VisionBatch(images=batch[0], targets=batch[1], sample_weights=weights)
        raise TypeError(
            "VisionBatchAdapter expects VisionBatch, (images, targets), or dict with "
            "images/pixel_values and targets/labels"
        )

    def batch_size(self, batch: Any) -> int:
        return self._coerce(batch).size

    def slice(self, batch: Any, start: int, stop: int) -> VisionBatch:
        vb = self._coerce(batch)
        return VisionBatch(
            images=vb.images[start:stop],
            targets=vb.targets[start:stop],
            sample_weights=(
                vb.sample_weights[start:stop] if vb.sample_weights is not None else None
            ),
        )

    def to_device(self, batch: Any, device: Any) -> VisionBatch:
        vb = self._coerce(batch)
        target_dev = device if isinstance(device, tp.device) else tp.device(device)
        images = (
            vb.images.to(target_dev, non_blocking=self.non_blocking)
            if vb.images.device != target_dev
            else vb.images
        )
        targets = (
            vb.targets.to(target_dev, non_blocking=self.non_blocking)
            if vb.targets.device != target_dev
            else vb.targets
        )
        weights = vb.sample_weights
        if weights is not None and weights.device != target_dev:
            weights = weights.to(target_dev, non_blocking=self.non_blocking)
        return VisionBatch(images=images, targets=targets, sample_weights=weights)

    def loss_weight(self, micro_batch: Any) -> float:
        vb = self._coerce(micro_batch)
        if vb.sample_weights is not None:
            return float(vb.sample_weights.float().sum().item())
        return float(vb.size)


assert isinstance(VisionBatchAdapter(), BatchAdapter)


def vision_classification_loss(
    logits: tp.Tensor,
    batch: VisionBatch,
    *,
    label_smoothing: float = 0.0,
) -> tuple[tp.Tensor, dict[str, tp.Tensor]]:
    """Standard cross-entropy classification loss with top-1 accuracy diagnostic."""
    targets = batch.targets.to(dtype=tp.int64)
    if batch.sample_weights is not None:
        per_sample = F.cross_entropy(
            logits.float(),
            targets,
            reduction="none",
            label_smoothing=label_smoothing,
        )
        weights = batch.sample_weights.to(device=per_sample.device, dtype=per_sample.dtype)
        loss = (per_sample * weights).sum() / weights.sum().clamp(min=1e-12)
    else:
        loss = F.cross_entropy(
            logits.float(),
            targets,
            label_smoothing=label_smoothing,
        )
    with tp.no_grad():
        preds = logits.argmax(dim=-1)
        top1 = (preds == targets).to(tp.float32).mean()
    return loss, {"top1": top1}


def build_vision_model(
    arch: str,
    *,
    num_classes: int = 1000,
    weights: Any = None,
    **kwargs: Any,
) -> tp.nn.Module:
    """Construct a CNN, Swin Transformer, or ViT backbone from ``tensorplay.vision.models``."""
    from tensorplay.vision import models as vision_models

    builder = getattr(vision_models, arch, None)
    if not callable(builder):
        raise ValueError(
            f"unknown tensorplay.vision model {arch!r}; available builders can be queried "
            "via tensorplay.vision.models.list_models()"
        )
    call_kwargs = dict(kwargs)
    if weights is not None:
        call_kwargs["weights"] = weights
    if num_classes is not None:
        call_kwargs.setdefault("num_classes", num_classes)
    return builder(**call_kwargs)


def vision_forward(model: tp.nn.Module, batch: VisionBatch) -> tp.Tensor:
    """Canonical forward hook for ``BaseTrainer`` / ``TrainRuntime`` vision models."""
    out = model(batch.images)
    if isinstance(out, Mapping) and "out" in out:
        return out["out"]
    return out


__all__ = [
    "VisionBatch",
    "VisionBatchAdapter",
    "build_vision_model",
    "vision_classification_loss",
    "vision_forward",
]
