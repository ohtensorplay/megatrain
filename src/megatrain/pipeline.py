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

from collections.abc import Callable
from typing import Any

import tensorplay as tp
from tensorplay.distributed.pipelining import Schedule1F1B, pipeline
from tensorplay.distributed.pipelining.microbatch import TensorChunkSpec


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


__all__ = ["PipelineRunner"]
