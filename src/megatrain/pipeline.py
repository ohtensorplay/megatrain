# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Pipeline-parallel driver for a traced model.

A pipeline run owns one *stage* of the model on each rank. The model is split
once, at annotated module boundaries, and each rank then replays its slice with
a schedule that overlaps forward and backward microbatches (1F1B by default).

The entry point is :class:`PipelineRunner`::

    runner = PipelineRunner(
        model,
        split_spec={"blocks.0": SplitPoint.END},
        example_args=(input_ids,),
        n_microbatches=4,
        device="cuda:0",
    )
    runner.zero_grad()
    runner.step(input_ids, target=batch, loss_fn=loss_fn)
    optimizer.step()

Only the last stage computes the loss; earlier stages send activations to the
next rank and receive gradients from it. Parameters are plain local tensors, so
a data-parallel wrapper can still be applied around the stage if needed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import tensorplay as tp
from tensorplay.distributed.pipelining import Schedule1F1B, pipeline
from tensorplay.distributed.pipelining.microbatch import TensorChunkSpec


class StageTransfer(tp.autograd.Function):
    """Differentiable point-to-point activation transfer between local pipeline stages."""

    @staticmethod
    def forward(ctx: Any, tensor: tp.Tensor, dst_device: Any) -> tp.Tensor:
        ctx.src_device = tensor.device
        dst = tp.device(dst_device)
        if tensor.device == dst:
            return tensor
        src = tensor if tensor.is_contiguous() else tensor.contiguous()
        return src.to(dst)

    @staticmethod
    def backward(ctx: Any, grad_output: tp.Tensor) -> tuple[tp.Tensor | None, None]:
        if grad_output is None:
            return None, None
        if grad_output.device == ctx.src_device:
            return grad_output, None
        grad_src = grad_output if grad_output.is_contiguous() else grad_output.contiguous()
        moved = grad_src.to(ctx.src_device)
        # Keep active CUDA device aligned with the upstream stage during backward
        # (including activation-checkpoint recompute on earlier stages).
        if getattr(ctx.src_device, "type", None) == "cuda":
            tp.cuda.set_device(ctx.src_device)
        return moved, None


@dataclass(frozen=True, slots=True)
class StagePlacement:
    """N-stage local device placement for single-process pipeline execution.

    Partitions ``num_layers`` contiguous transformer layers across ``devices``
    (length ``S >= 2``) at layer cutpoints ``boundaries`` (strictly increasing,
    length ``S - 1``). Embeddings live on ``devices[0]``; final norm and readout
    head live on ``devices[-1]`` so loss computation stays local to the final stage.
    """

    devices: tuple[tp.device, ...]
    boundaries: tuple[int, ...]

    def __post_init__(self) -> None:
        devs = tuple(tp.device(d) for d in self.devices)
        cuts = tuple(int(c) for c in self.boundaries)
        if len(devs) < 2:
            raise ValueError(f"StagePlacement requires >= 2 devices, got {len(devs)}")
        if len(cuts) != len(devs) - 1:
            raise ValueError(
                f"expected {len(devs) - 1} stage boundaries for {len(devs)} devices, "
                f"got {len(cuts)}"
            )
        if any(cuts[i] <= 0 or (i > 0 and cuts[i] <= cuts[i - 1]) for i in range(len(cuts))):
            raise ValueError(f"stage boundaries must be strictly positive and increasing: {cuts}")
        object.__setattr__(self, "devices", devs)
        object.__setattr__(self, "boundaries", cuts)

    @classmethod
    def balanced(
        cls,
        num_layers: int,
        devices: Sequence[Any],
        *,
        boundaries: Sequence[int] | None = None,
    ) -> StagePlacement:
        """Build a memory-balanced placement across ``devices``.

        When ``boundaries`` is omitted, splits ``num_layers`` evenly across stages
        with +1 layer shifted away from the final stage (when ``num_layers >= 2 * S``)
        to reserve extra activation headroom for the vocabulary readout & fused CE.
        """
        devs = tuple(tp.device(d) for d in devices)
        n_stages = len(devs)
        if n_stages < 2:
            raise ValueError(f"StagePlacement.balanced requires >= 2 devices, got {n_stages}")
        if num_layers < n_stages:
            raise ValueError(f"num_layers={num_layers} must be >= num_stages={n_stages}")
        if boundaries is not None:
            cuts = tuple(int(c) for c in boundaries)
            if cuts[-1] >= num_layers:
                raise ValueError(f"last boundary {cuts[-1]} must be < num_layers={num_layers}")
            return cls(devs, cuts)
        base, rem = divmod(num_layers, n_stages)
        counts = [base + (1 if i < rem else 0) for i in range(n_stages)]
        if rem == 0 and num_layers >= 2 * n_stages and counts[-1] > 1:
            counts[0] += 1
            counts[-1] -= 1
        acc = 0
        cuts_list: list[int] = []
        for cnt in counts[:-1]:
            acc += cnt
            cuts_list.append(acc)
        return cls(devs, tuple(cuts_list))

    @property
    def num_stages(self) -> int:
        return len(self.devices)

    @property
    def input_device(self) -> tp.device:
        return self.devices[0]

    @property
    def output_device(self) -> tp.device:
        return self.devices[-1]

    def stage_for_layer(self, layer_idx: int) -> int:
        for stage_idx, cut in enumerate(self.boundaries):
            if layer_idx < cut:
                return stage_idx
        return len(self.devices) - 1

    def device_for_layer(self, layer_idx: int) -> tp.device:
        return self.devices[self.stage_for_layer(layer_idx)]

    @staticmethod
    def device_context(device: Any) -> Any:
        """Context manager activating ``device`` when it is a CUDA device."""
        dev = tp.device(device)
        if dev.type == "cuda":
            return tp.cuda.device(dev)
        return nullcontext()

    @staticmethod
    def move(tensor: tp.Tensor, dst_device: Any) -> tp.Tensor:
        """Non-differentiable cross-device move safe for non-contiguous slices (e.g. MetaX C550)."""
        dst = tp.device(dst_device)
        if tensor.device == dst:
            return tensor
        src = tensor if tensor.is_contiguous() else tensor.contiguous()
        return src.to(dst)

    @staticmethod
    def transfer(tensor: tp.Tensor, dst_device: Any) -> tp.Tensor:
        dst = tp.device(dst_device)
        if tensor.device == dst:
            return tensor
        return StageTransfer.apply(tensor, dst)


class PipelineRunner:
    """One rank's stage of a pipeline-parallel model plus its schedule."""

    def __init__(
        self,
        model: Any,
        *,
        split_spec: dict[str, Any],
        example_args: tuple[Any, ...],
        n_microbatches: int,
        device: Any = None,
        group: Any = None,
        loss_fn: Callable[..., Any] | None = None,
        schedule: str = "1f1b",
    ) -> None:
        if n_microbatches < 1:
            raise ValueError("n_microbatches must be >= 1")
        import tensorplay.distributed as dist

        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("PipelineRunner requires an initialized process group")
        self.group = group if group is not None else dist.group.WORLD
        self.rank = dist.get_rank(self.group)
        self.world = dist.get_world_size(self.group)
        self.pipe = pipeline(model, mb_args=tuple(example_args), split_spec=split_spec)
        if self.pipe.num_stages != self.world:
            raise ValueError(
                f"the split produced {self.pipe.num_stages} stages but the group has "
                f"{self.world} ranks; add or remove split points"
            )
        self.stage = self.pipe.build_stage(self.rank, device=device, group=self.group)
        if schedule != "1f1b":
            raise ValueError(f"unknown pipeline schedule: {schedule!r}")
        self.loss_fn = loss_fn
        self.schedule = Schedule1F1B(
            self.stage,
            n_microbatches,
            loss_fn=loss_fn,
            args_chunk_spec=(TensorChunkSpec(0),),
        )
        self.n_microbatches = n_microbatches

    @property
    def modules(self):
        return self.stage.submod

    def parameters(self):
        return self.stage.submod.parameters()

    def named_parameters(self):
        return self.stage.submod.named_parameters()

    def zero_grad(self, set_to_none: bool = True) -> None:
        for parameter in self.parameters():
            parameter.grad = None if set_to_none else tp.zeros_like(parameter)

    def train(self) -> PipelineRunner:
        self.stage.submod.train()
        return self

    def eval(self) -> PipelineRunner:
        self.stage.submod.eval()
        return self

    def step(
        self,
        *args: Any,
        target: Any = None,
        loss_fn: Callable[..., Any] | None = None,
        loss_kwargs: dict[str, Any] | None = None,
        return_outputs: bool = False,
    ) -> Any:
        """Run one forward/backward pass over the microbatches.

        ``loss_fn(output, target, **loss_kwargs)`` is called on the last stage
        only and must return a scalar loss or a ``(loss, diagnostics)`` pair.
        Earlier stages ignore it.
        """
        if loss_fn is not None and loss_fn is not self.loss_fn:
            raise ValueError(
                "the loss function is fixed when the schedule is built; pass it "
                "to PipelineRunner(loss_fn=...)"
            )
        return self.schedule.step(
            *args,
            target=target,
            loss_kwargs=loss_kwargs,
            return_outputs=return_outputs,
        )


__all__ = ["PipelineRunner", "StagePlacement", "StageTransfer"]
