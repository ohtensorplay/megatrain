# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for N-stage 1F1B, Interleaved 1F1B, and DualPipe bidirectional schedules."""

from __future__ import annotations

import gc

import pytest
import tensorplay as tp
import tensorplay.nn as nn

from megatrain import (
    ParallelPlan,
    build_pipeline_schedule_plan,
    run_dualpipe,
    run_interleaved_1f1b,
    run_n_stage_1f1b,
)


def _devices() -> list[str]:
    return ["cpu", "cuda"] if tp.cuda.is_available() else ["cpu"]


class _StageBlock(nn.Module):
    def __init__(self, dim: int, device: str) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim, device=device)
        self.fc2 = nn.Linear(dim, dim, device=device)

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        return x + 0.25 * self.fc2(tp.relu(self.fc1(x)))


def _make_stages(num_stages: int, dim: int, device: str, seed: int) -> list[_StageBlock]:
    tp.manual_seed(seed)
    return [_StageBlock(dim, device) for _ in range(num_stages)]


def _sequential_baseline(
    stages: list[_StageBlock],
    microbatches: list[tuple[tp.Tensor, tp.Tensor]],
) -> tuple[list[float], list[tp.Tensor]]:
    for st in stages:
        st.zero_grad()
    losses: list[float] = []
    n_mb = len(microbatches)
    for x, target in microbatches:
        h = x
        for st in stages:
            h = st(h)
        loss = (h - target).pow(2).mean() / n_mb
        loss.backward()
        losses.append(float(loss.detach().item()))
    grads = [p.grad.detach().clone() for st in stages for p in st.parameters()]
    return losses, grads


def test_schedule_plan_builders_and_parallel_plan() -> None:
    for name in ("gpipe", "1f1b", "dualpipe"):
        plan = build_pipeline_schedule_plan(name, num_stages=4, n_microbatches=6)
        f_steps = [s for s in plan if s.phase == "F"]
        b_steps = [s for s in plan if s.phase == "B"]
        assert len(f_steps) == 24
        assert len(b_steps) == 24
    inter = build_pipeline_schedule_plan(
        "interleaved_1f1b", num_stages=2, n_microbatches=6, chunks_per_stage=2
    )
    assert len([s for s in inter if s.phase == "F"]) == 24
    assert len([s for s in inter if s.phase == "B"]) == 24
    dual = build_pipeline_schedule_plan("dualpipe", num_stages=4, n_microbatches=6)
    dirs = {s.direction for s in dual}
    assert dirs == {0, 1}
    assert ParallelPlan(pp=4, pp_schedule="dualpipe").pp_schedule == "dualpipe"
    assert ParallelPlan(pp=4, pp_schedule="interleaved_1f1b").pp_schedule == "interleaved_1f1b"


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("schedule", ["1f1b", "interleaved_1f1b", "dualpipe"])
def test_multistage_pipeline_schedules_exact_gradients(device: str, schedule: str) -> None:
    dim = 16
    n_stages = 4
    n_mb = 6
    tp.manual_seed(123)
    mbs = [
        (
            tp.randn((2, dim), device=device, dtype=tp.float32),
            tp.randn((2, dim), device=device, dtype=tp.float32),
        )
        for _ in range(n_mb)
    ]

    ref_stages = _make_stages(n_stages, dim, device, seed=99)
    ref_losses, ref_grads = _sequential_baseline(ref_stages, mbs)

    pipe_stages = _make_stages(n_stages, dim, device, seed=99)
    for st in pipe_stages:
        st.zero_grad()

    def _stage0(mb: tuple[tp.Tensor, tp.Tensor]) -> tp.Tensor:
        return pipe_stages[0](mb[0])

    callables = [_stage0, *pipe_stages[1:]]

    def _loss_fn(out: tp.Tensor, mb: tuple[tp.Tensor, tp.Tensor]) -> tuple[tp.Tensor, int]:
        loss = (out - mb[1]).pow(2).mean() / n_mb
        return loss, int(out.shape[0])

    if schedule == "1f1b":
        results, stats = run_n_stage_1f1b(callables, mbs, _loss_fn, devices=[device] * n_stages)
    elif schedule == "interleaved_1f1b":
        results, stats = run_interleaved_1f1b(
            callables,
            mbs,
            _loss_fn,
            num_stages=2,
            chunks_per_stage=2,
            devices=[device, device],
        )
    else:
        results, stats = run_dualpipe(callables, mbs, _loss_fn, devices=[device] * n_stages)

    assert len(results) == n_mb
    # Peak live activations must stay strictly below full GPipe (n_mb * n_stages = 24).
    assert stats["peak_live_activations"] < n_mb * n_stages

    for idx, (loss_t, _) in enumerate(results):
        assert abs(float(loss_t.item()) - ref_losses[idx]) < 1e-5

    pipe_grads = [p.grad.detach().clone() for st in pipe_stages for p in st.parameters()]
    for g_pipe, g_ref in zip(pipe_grads, ref_grads, strict=True):
        assert float((g_pipe - g_ref).abs().max().item()) < 1e-4

    if device == "cuda":
        del ref_stages, pipe_stages, mbs, ref_grads, pipe_grads
        gc.collect()
        tp.cuda.empty_cache()
