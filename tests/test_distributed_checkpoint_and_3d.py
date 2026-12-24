# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for megaTrain async/sharded checkpointing, 2D/3D meshes, and PipelineRunner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import tensorplay as tp
import tensorplay.nn as nn

from megatrain import BaseTrainer, PipelineRunner, TrainerConfig, TrainSample, collate


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)])
        self.head = nn.Linear(hidden, vocab, bias=False)

    def tp_plan(self) -> dict[str, str]:
        return {"layers.0": "column", "layers.1": "row"}

    def forward(self, input_ids: tp.Tensor) -> tp.Tensor:
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.head(x)


def test_async_checkpoint_is_race_free_and_tamper_evident(tmp_path: Path) -> None:
    model = _TinyLM()
    trainer = BaseTrainer(
        model,
        TrainerConfig(
            device="cpu",
            learning_rate=1e-2,
            amp=False,
            checkpoint_dir=str(tmp_path),
            async_checkpoint=True,
        ),
    )
    batch = collate([TrainSample([1, 2, 3, 4], [0, 1, 1, 1])])
    trainer.train_step(batch)
    snap_w = model.head.weight.detach().clone()

    ckpt = trainer.save_checkpoint(tmp_path / "step-1", tag="async")
    # Immediately mutate model weights with a second step while async save runs.
    trainer.train_step(batch)
    assert float((model.head.weight - snap_w).abs().max().item()) > 0.0

    trainer.wait_for_checkpoint()
    assert (ckpt / "manifest.json").is_file()

    # Reload into a fresh trainer and verify it matches step 1 (pre-mutation).
    restored = _TinyLM()
    trainer2 = BaseTrainer(restored, TrainerConfig(device="cpu", learning_rate=1e-2, amp=False))
    meta = trainer2.load_checkpoint(tmp_path / "LATEST")
    assert meta["step"] == 1
    assert meta["tag"] == "async"
    assert float((restored.head.weight - snap_w).abs().max().item()) == 0.0


def test_sharded_format2_checkpoint_multi_rank_roundtrip(tmp_path: Path, monkeypatch) -> None:
    model_r0 = _TinyLM()
    model_r1 = _TinyLM()
    t0 = BaseTrainer(model_r0, TrainerConfig(device="cpu", learning_rate=1e-2, amp=False))
    t1 = BaseTrainer(model_r1, TrainerConfig(device="cpu", learning_rate=1e-2, amp=False))
    batch = collate([TrainSample([1, 2, 3, 4], [0, 1, 1, 1])])
    t0.train_step(batch)
    t1.train_step(batch)
    w0 = model_r0.head.weight.detach().clone()
    w1 = model_r1.head.weight.detach().clone()

    ckpt_dir = tmp_path / "step-sharded"
    # Rank 1 writes its shard first, then rank 0 writes its shard + format-2 manifest.
    monkeypatch.setattr(BaseTrainer, "_dist_rank_world", staticmethod(lambda: (1, 2)))
    t1.save_checkpoint(ckpt_dir, sharded=True)
    monkeypatch.setattr(BaseTrainer, "_dist_rank_world", staticmethod(lambda: (0, 2)))
    t0.save_checkpoint(ckpt_dir, sharded=True, tag="sharded")

    manifest = json.loads((ckpt_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format"] == 2
    assert manifest["world_size"] == 2
    assert set(manifest["rank_files"].keys()) == {"0", "1"}

    # Restore rank 0 and rank 1 independently and confirm each gets its exact shard.
    m0_new, m1_new = _TinyLM(), _TinyLM()
    r0 = BaseTrainer(m0_new, TrainerConfig(device="cpu", amp=False))
    r1 = BaseTrainer(m1_new, TrainerConfig(device="cpu", amp=False))
    monkeypatch.setattr(BaseTrainer, "_dist_rank_world", staticmethod(lambda: (0, 2)))
    r0.load_checkpoint(ckpt_dir)
    monkeypatch.setattr(BaseTrainer, "_dist_rank_world", staticmethod(lambda: (1, 2)))
    r1.load_checkpoint(ckpt_dir)

    assert float((m0_new.head.weight - w0).abs().max().item()) == 0.0
    assert float((m1_new.head.weight - w1).abs().max().item()) == 0.0

    # World size mismatch must be rejected fail-closed.
    monkeypatch.setattr(BaseTrainer, "_dist_rank_world", staticmethod(lambda: (0, 4)))
    with pytest.raises(ValueError, match="world_size"):
        r0.load_checkpoint(ckpt_dir)


def test_composable_tp_fsdp_and_3d_tp_cp_dp_mesh_wiring(monkeypatch) -> None:
    import tensorplay.distributed as dist
    import tensorplay.distributed.device_mesh as dm
    import tensorplay.distributed.fsdp as fsdp_mod
    import tensorplay.nn.parallel as par

    for attr in ("apply_tensor_parallel", "DistributedDataParallel"):
        if not hasattr(par, attr):
            pytest.skip(f"tensorplay.nn.parallel.{attr} not in installed wheel")

    class _FakeSubMesh:
        def __init__(self, name: str) -> None:
            self.name = name

        def get_group(self):
            return f"group:{self.name}"

    class _FakeMesh:
        def __init__(self, shape, names) -> None:
            self.shape = shape
            self.names = names

        def __getitem__(self, name: str):
            return _FakeSubMesh(name)

    recorded: list[tuple] = []
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(tp.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        dm,
        "init_device_mesh",
        lambda dev, shape, mesh_dim_names=None: (
            recorded.append(("mesh", shape, mesh_dim_names)) or _FakeMesh(shape, mesh_dim_names)
        ),
    )
    monkeypatch.setattr(
        par,
        "apply_tensor_parallel",
        lambda policy, tp_group, plan, sequence_parallel=False: recorded.append(
            ("tp", tp_group, sorted(plan.keys()), sequence_parallel)
        ),
    )
    monkeypatch.setattr(
        fsdp_mod,
        "fully_shard",
        lambda mod, mesh=None: recorded.append(("fsdp", type(mod).__name__, mesh.name)) or mod,
    )
    monkeypatch.setattr(
        par,
        "DistributedDataParallel",
        lambda mod, **kw: recorded.append(("ddp", kw.get("process_group"))) or mod,
    )

    # 1. 2D TP x FSDP on world=4, tp=2
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 4)
    m_2d = _TinyLM()
    BaseTrainer(
        m_2d,
        TrainerConfig(device="cpu", amp=False, parallel="tp-fsdp", parallel_tp_size=2),
    )
    assert ("mesh", (2, 2), ("dp", "tp")) in recorded
    assert ("tp", "group:tp", ["layers.0", "layers.1"], False) in recorded
    assert ("fsdp", "_TinyLM", "dp") in recorded

    # 2. 3D DP x CP x TP on world=8, tp=2, cp=2 -> dp=2
    recorded.clear()
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 8)
    m_3d = _TinyLM()
    BaseTrainer(
        m_3d,
        TrainerConfig(
            device="cpu",
            amp=False,
            parallel="tp-cp-dp",
            parallel_tp_size=2,
            parallel_cp_size=2,
        ),
    )
    assert ("mesh", (2, 2, 2), ("dp", "cp", "tp")) in recorded
    assert m_3d.cp_group == "group:cp"
    assert m_3d.cp_size == 2
    assert m_3d.cp_dp_size == 2
    assert ("ddp", "group:dp") in recorded


def test_pipeline_runner_validation_and_step(monkeypatch) -> None:
    import tensorplay.distributed as dist

    import megatrain.pipeline as pipe_mod

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)

    class _FakeStage:
        def __init__(self, mod) -> None:
            self.submod = mod

    class _FakePipe:
        num_stages = 2

        def __init__(self, mod) -> None:
            self._mod = mod

        def build_stage(self, rank, device=None, group=None):
            return _FakeStage(self._mod)

    class _FakeSched:
        def __init__(self, stage, n_mb, loss_fn=None, args_chunk_spec=None) -> None:
            self.n_mb = n_mb
            self.calls = 0

        def step(self, *args, **kwargs):
            self.calls += 1
            return "stage-ok"

    monkeypatch.setattr(pipe_mod, "pipeline", lambda mod, mb_args, split_spec: _FakePipe(mod))
    monkeypatch.setattr(pipe_mod, "Schedule1F1B", _FakeSched)

    m = _TinyLM()
    runner = PipelineRunner(
        m,
        split_spec={"layers.0": "END"},
        example_args=(tp.tensor([[1, 2]]),),
        n_microbatches=2,
        group="fake-pp",
    )
    runner.zero_grad()
    assert runner.step(tp.tensor([[1, 2]])) == "stage-ok"
    assert runner.schedule.calls == 1


def test_ddp_checkpoint_unwraps_module_prefix(tmp_path) -> None:
    class _FakeDDP(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.module = inner

        def forward(self, *args, **kwargs):
            return self.module(*args, **kwargs)

    inner = _TinyLM()
    wrapped = _FakeDDP(inner)
    trainer = BaseTrainer(
        wrapped,
        TrainerConfig(
            device="cpu",
            amp=False,
            checkpoint_dir=str(tmp_path),
            sharded_checkpoint=True,
        ),
    )
    step_dir = tmp_path / "step-ddp"
    trainer.save_checkpoint(step_dir, sharded=True)

    fresh = _TinyLM()
    reloader = BaseTrainer(fresh, TrainerConfig(device="cpu", amp=False))
    reloader.load_checkpoint(step_dir)
    for k, v in inner.state_dict().items():
        assert not k.startswith("module.")
        assert float((fresh.state_dict()[k] - v).abs().max().item()) == 0.0


def test_base_trainer_moves_cpu_policy_before_parallel_wrap(monkeypatch) -> None:
    seen_devices: list[str] = []

    class _MockPolicy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(tp.zeros((4, 4)))
            self.moved_to: str | None = None

        def to(self, device):
            self.moved_to = str(device)
            return self

    policy = _MockPolicy()

    def _fake_build(self, mod):
        seen_devices.append(str(getattr(mod, "moved_to", None)))
        return mod

    monkeypatch.setattr(BaseTrainer, "_build_parallel_policy", _fake_build)
    BaseTrainer(policy, TrainerConfig(device="cuda:0", amp=False, parallel="none"))
    assert seen_devices == ["cuda:0"]
