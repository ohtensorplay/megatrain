# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""First-class CNN, ConvNeXt, Swin, and ViT training tests via TrainRuntime."""

from __future__ import annotations

from pathlib import Path

import pytest
import tensorplay as tp

from megatrain import (
    TrainerConfig,
    TrainRuntime,
    VisionBatch,
    vision_classification_loss,
)


@pytest.mark.parametrize(
    ("arch", "image_size", "model_kwargs"),
    [
        ("resnet18", 64, {}),
        ("convnext_tiny", 64, {}),
        ("swin_t", 64, {}),
        ("vit_b_16", 224, {}),
    ],
)
def test_vision_models_train_step_updates_weights(
    arch: str,
    image_size: int,
    model_kwargs: dict,
) -> None:
    tp.manual_seed(0)
    trainer = TrainRuntime.for_vision(
        arch,
        TrainerConfig(
            device="cpu",
            learning_rate=1e-3,
            gradient_accumulation_steps=2,
            max_grad_norm=1.0,
            seed=0,
        ),
        num_classes=4,
        model_kwargs=model_kwargs,
    )
    before = [p.detach().clone() for p in trainer.policy.parameters()]

    batch = VisionBatch(
        images=tp.randn(2, 3, image_size, image_size),
        targets=tp.tensor([0, 3], dtype=tp.int64),
    )
    metrics = trainer.train_step(batch, loss_fn=vision_classification_loss)
    assert metrics["train/step"] == 1.0
    assert metrics["train/loss"] > 0.0
    assert 0.0 <= metrics["train/top1"] <= 1.0
    assert metrics["train/grad_norm"] >= 0.0

    max_delta = max(
        float((p.detach() - b).abs().max().item())
        for p, b in zip(trainer.policy.parameters(), before, strict=True)
    )
    assert max_delta > 0.0


def test_vision_trainer_dcp_checkpoint_and_ema_roundtrip(tmp_path: Path) -> None:
    tp.manual_seed(1)
    cfg = TrainerConfig(
        device="cpu",
        learning_rate=1e-2,
        ema_decay=0.9,
        checkpoint_dir=str(tmp_path / "ckpt"),
        seed=1,
    )
    trainer = TrainRuntime.for_vision("resnet18", cfg, num_classes=5)
    batch = {
        "images": tp.randn(2, 3, 64, 64),
        "targets": tp.tensor([1, 4], dtype=tp.int64),
    }
    m = trainer.train_step(batch, loss_fn=vision_classification_loss)
    assert m["train/step"] == 1.0

    ckpt = trainer.save_checkpoint(tmp_path / "ckpt" / "step-1", family="resnet18")
    assert (ckpt / "dcp").is_dir()

    w_saved = trainer.policy.fc.weight.detach().clone()
    ema_saved = trainer.eval_model.fc.weight.detach().clone()

    restored = TrainRuntime.for_vision("resnet18", cfg, num_classes=5)
    meta = restored.load_checkpoint(tmp_path / "ckpt" / "LATEST")
    assert meta["family"] == "resnet18"
    assert restored.step_count == 1
    assert float((restored.policy.fc.weight - w_saved).abs().max().item()) == 0.0
    assert float((restored.eval_model.fc.weight - ema_saved).abs().max().item()) == 0.0
