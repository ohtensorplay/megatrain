# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for megaTrain continuous-field physics training & domain parallelism."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import tensorplay as tp

from megatrain import BaseTrainer, TrainerConfig
from megatrain.models import (
    GenericNeuralOperatorForTraining,
    NeuralOperatorGeometry,
    PhysicsFieldBatchAdapter,
    physics_field_loss,
    physics_operator_forward,
    physics_stats_manifest_payload,
    verify_physics_stats_manifest,
)
from megatrain.physics_data import (
    PhysicsFieldSample,
    collate_physics_fields,
    compute_physics_norm_stats,
    load_physics_jsonl,
)


def _make_samples() -> list[PhysicsFieldSample]:
    s0 = PhysicsFieldSample(
        coords=[[0.1 * i, 0.2 * i, 0.3 * i] for i in range(10)],
        features=[[1.0 + 0.1 * i, -0.5 * i, 0.2] for i in range(10)],
        target_fields=[[2.0 + 0.1 * i, -1.0 + 0.05 * i] for i in range(10)],
        boundary_mask=[1.0 if i in (0, 9) else 0.0 for i in range(10)],
        physics_prompt=[1.0, 0.5, 0.25, 0.1],
        t=0.25,
        domain_id="cfd_airfoil",
    )
    s1 = PhysicsFieldSample(
        coords=[[0.15 * i, -0.1 * i, 0.05 * i] for i in range(14)],
        features=[[0.5 + 0.05 * i, 0.3 * i, -0.4] for i in range(14)],
        target_fields=[[1.5 - 0.02 * i, 0.8 + 0.03 * i] for i in range(14)],
        boundary_mask=[1.0 if i in (0, 13) else 0.0 for i in range(14)],
        physics_prompt=[0.8, 0.2, 0.1, 0.9],
        t=0.5,
        domain_id="cfd_airfoil",
    )
    return [s0, s1]


def test_physics_data_collation_norm_and_jsonl(tmp_path: Path):
    samples = _make_samples()
    stats = compute_physics_norm_stats(samples, domain_id="cfd_airfoil")
    payload = physics_stats_manifest_payload(stats)
    verified = verify_physics_stats_manifest(payload)
    assert verified["cfd_airfoil"].digest() == stats.digest()

    batch = collate_physics_fields(samples, norm_stats=stats, align_points=8)
    assert batch.coords.shape == (2, 16, 3)
    assert batch.features.shape == (2, 16, 3)
    assert batch.target_fields.shape == (2, 16, 2)
    assert batch.point_mask.shape == (2, 16)
    assert float(batch.point_mask[0].sum().item()) == 10.0
    assert float(batch.point_mask[1].sum().item()) == 14.0
    assert batch.boundary_mask is not None
    assert batch.physics_prompt is not None and batch.physics_prompt.shape == (2, 4)

    jsonl_path = tmp_path / "physics.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for s in samples:
            fh.write(
                json.dumps(
                    {
                        "coords": s.coords,
                        "features": s.features,
                        "target_fields": s.target_fields,
                        "domain_id": s.domain_id,
                        "boundary_mask": s.boundary_mask,
                        "physics_prompt": s.physics_prompt,
                        "t": s.t,
                    }
                )
                + "\n"
            )
    loaded = load_physics_jsonl(jsonl_path)
    assert len(loaded) == 2
    assert len(loaded[1].coords) == 14


def test_base_trainer_physics_operator_step_and_checkpoint(tmp_path: Path):
    if not hasattr(tp.nn.functional, "physics_attention"):
        pytest.skip("tensorplay.nn.functional.physics_attention not in installed wheel")
    tp.manual_seed(123)
    samples = _make_samples()
    stats = compute_physics_norm_stats(samples, domain_id="cfd_airfoil")
    batch = collate_physics_fields(samples, norm_stats=stats)

    geom = NeuralOperatorGeometry(
        coord_dim=3,
        in_channels=3,
        out_channels=2,
        hidden_dim=32,
        num_layers=2,
        num_heads=4,
        num_slices=8,
        use_physics_prompt=True,
        physics_prompt_dim=4,
        time_conditioned=True,
    )
    model = GenericNeuralOperatorForTraining(geom)
    ckpt_dir = tmp_path / "physics_ckpt"
    trainer = BaseTrainer(
        model,
        TrainerConfig(
            device="cpu",
            learning_rate=1e-3,
            gradient_accumulation_steps=2,
            max_grad_norm=1.0,
            ema_decay=0.99,
            checkpoint_dir=str(ckpt_dir),
            seed=123,
        ),
        forward_fn=physics_operator_forward,
        batch_adapter=PhysicsFieldBatchAdapter(),
    )

    m1 = trainer.train_step(
        batch,
        loss_fn=physics_field_loss,
        loss_kwargs={"rel_l2_weight": 1.0, "mse_weight": 0.1, "boundary_weight": 0.2},
    )
    assert m1["train/physics/rel_l2"] > 0.0
    assert m1["train/physics/boundary_mse"] >= 0.0
    assert m1["train/grad_norm"] >= 0.0

    ckpt_path = trainer.save_checkpoint(
        ckpt_dir / "step-1", extra=physics_stats_manifest_payload(stats)
    )
    state = trainer.load_checkpoint(ckpt_path)
    verified = verify_physics_stats_manifest(state)
    assert verified["cfd_airfoil"].digest() == stats.digest()


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_base_trainer_physics_operator_cuda_amp_bf16():
    tp.manual_seed(7)
    samples = _make_samples()
    batch = collate_physics_fields(samples, align_points=16)
    geom = NeuralOperatorGeometry(
        coord_dim=3,
        in_channels=3,
        out_channels=2,
        hidden_dim=32,
        num_layers=2,
        num_heads=4,
        num_slices=16,
        use_physics_prompt=True,
        physics_prompt_dim=4,
        time_conditioned=True,
        fp32_slice_reduce=True,
    )
    model = GenericNeuralOperatorForTraining(geom)
    trainer = BaseTrainer(
        model,
        TrainerConfig(
            device="cuda",
            learning_rate=1e-3,
            max_grad_norm=1.0,
            amp=True,
            amp_dtype="bfloat16",
            seed=7,
        ),
        forward_fn=physics_operator_forward,
        batch_adapter=PhysicsFieldBatchAdapter(),
    )
    metrics = trainer.train_step(batch, loss_fn=physics_field_loss)
    assert metrics["train/physics/rel_l2"] > 0.0
    assert metrics["train/grad_norm"] >= 0.0
