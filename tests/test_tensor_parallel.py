# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Single-rank tensor-parallel wiring.

A one-rank TP group must be a no-op: the shard is the whole weight, the
collectives are skipped, and the model has to produce the same activations and
gradients as the unmodified reference. That is the only part of the TP layer
that can be checked without a second process; multi-rank numerical agreement is
covered by the launcher-based checks.
"""

from __future__ import annotations

import copy

import pytest
import tensorplay as tp

try:
    from tensorplay.nn.parallel import apply_tensor_parallel, tp_sharded_parameter_names
except ImportError as exc:
    pytest.skip(f"tensor_parallel not available in tensorplay: {exc}", allow_module_level=True)


class Block(tp.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv = tp.nn.Linear(8, 24)
        self.proj = tp.nn.Linear(8, 8)
        self.fc1 = tp.nn.Linear(8, 16)
        self.fc2 = tp.nn.Linear(16, 8)

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        return x + self.proj(q) + self.fc2(self.fc1(k + v))


class Model(tp.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.tok = tp.nn.Embedding(32, 8)
        self.block = Block()

    def forward(self, ids):
        return self.block(self.tok(ids))


PLAN = {
    "tok": "vocab",
    "block.qkv": ("qkv", 4),
    "block.proj": "row",
    "block.fc1": "column",
    "block.fc2": "row",
}


def _run(model, ids):
    model.zero_grad(set_to_none=True)
    out = model(ids)
    loss = out.square().mean()
    loss.backward()
    grads = {
        name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None
    }
    return out.detach(), loss.detach(), grads


def test_single_rank_tp_matches_reference() -> None:
    tp.manual_seed(0)
    reference = Model()
    sharded = copy.deepcopy(reference)
    ids = tp.randint(0, 32, (4, 6))

    expected_out, expected_loss, expected_grads = _run(reference, ids)
    apply_tensor_parallel(sharded, group=None, plan=PLAN)
    actual_out, actual_loss, actual_grads = _run(sharded, ids)

    assert tp.allclose(actual_out, expected_out, atol=1e-5)
    assert abs(float(actual_loss) - float(expected_loss)) < 1e-6
    assert set(actual_grads) == set(expected_grads)
    for name, expected in expected_grads.items():
        actual = actual_grads[name]
        assert actual.shape == expected.shape, name
        assert tp.allclose(actual, expected, atol=1e-6), name


def test_single_rank_sequence_parallel_matches_reference() -> None:
    tp.manual_seed(1)
    reference = Model()
    sharded = copy.deepcopy(reference)
    ids = tp.randint(0, 32, (4, 6))

    expected_out, expected_loss, expected_grads = _run(reference, ids)
    apply_tensor_parallel(sharded, group=None, plan=PLAN, sequence_parallel=True)
    actual_out, actual_loss, actual_grads = _run(sharded, ids)

    assert tp.allclose(actual_out, expected_out, atol=1e-5)
    assert abs(float(actual_loss) - float(expected_loss)) < 1e-6
    for name, expected in expected_grads.items():
        assert tp.allclose(actual_grads[name], expected, atol=1e-6), name


def test_sharded_parameter_names_cover_tp_modules() -> None:
    tp.manual_seed(0)
    model = Model()
    apply_tensor_parallel(model, group=None, plan=PLAN)
    names = tp_sharded_parameter_names(model)
    assert names == {
        "tok.weight",
        "block.qkv.weight",
        "block.qkv.bias",
        "block.proj.weight",
        "block.fc1.weight",
        "block.fc1.bias",
        "block.fc2.weight",
    }
