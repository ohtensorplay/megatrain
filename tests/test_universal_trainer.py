# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for modality-agnostic BaseTrainer.

Covers DictBatchAdapter, EMA, AuxModuleSpec, and multi-input compile.
"""

from __future__ import annotations

from pathlib import Path

import tensorplay as tp
import tensorplay.nn.functional as F

from megatrain import (
    AuxModuleSpec,
    BaseTrainer,
    DictBatchAdapter,
    TrainerConfig,
)
from megatrain.models import (
    AutoencoderKLGeometry,
    DiffusionSchedulerSpec,
    GenericAutoencoderKL,
    GenericUNet2DForTraining,
    UNet2DGeometry,
    UnifiedDiffusionScheduler,
)


def _tiny_unet() -> GenericUNet2DForTraining:
    return GenericUNet2DForTraining(
        UNet2DGeometry(
            sample_size=8,
            in_channels=8,
            out_channels=4,
            layers_per_block=1,
            block_out_channels=(16, 32),
            down_block_types=("DownBlock2D", "AttnDownBlock2D"),
            up_block_types=("AttnUpBlock2D", "UpBlock2D"),
            attention_head_dim=8,
            norm_num_groups=8,
        )
    )


def _tiny_vae() -> GenericAutoencoderKL:
    return GenericAutoencoderKL(
        AutoencoderKLGeometry(
            in_channels=3,
            out_channels=3,
            latent_channels=4,
            block_out_channels=(16, 32),
            layers_per_block=1,
            norm_num_groups=8,
        ),
        requires_grad=False,
    )


def test_dict_batch_adapter_unet_ema_aux_and_checkpoint(tmp_path: Path) -> None:
    model = _tiny_unet()
    vae = _tiny_vae()
    sched = UnifiedDiffusionScheduler(DiffusionSchedulerSpec(num_train_timesteps=100))

    def prepare(micro: dict, aux: dict) -> dict:
        z_in = aux["vae"].encode_latents(micro["img"])
        t = tp.randint(0, 50, (z_in.shape[0],), device=z_in.device)
        noise = tp.randn_like(z_in)
        x_t = aux["sched"].q_sample(z_in, t, noise)
        return {
            "x_t": x_t,
            "t": t,
            "ref": tp.zeros_like(z_in),
            "target": z_in,
        }

    def recon_loss(pred: tp.Tensor, batch: dict) -> tuple[tp.Tensor, dict]:
        loss = F.mse_loss(pred.float(), batch["target"].float())
        return loss, {"loss_sup": loss.detach()}

    cfg = TrainerConfig(
        device="cpu",
        learning_rate=1e-3,
        gradient_accumulation_steps=2,
        max_grad_norm=1.0,
        ema_decay=0.9,
        ema_warmup_steps=0,
        seed=7,
        checkpoint_dir=str(tmp_path / "ckpt"),
    )
    trainer = BaseTrainer(
        model,
        cfg,
        forward_fn=lambda m, b: m(b["x_t"], b["t"], b["ref"]),
        batch_adapter=DictBatchAdapter(),
        prepare_batch=prepare,
        aux_models={
            "vae": AuxModuleSpec(module=vae),
            "sched": AuxModuleSpec(module=sched),
        },
    )

    # Aux modules are frozen and excluded from optimizer parameters
    opt_ids = {id(p) for g in trainer.optimizer.param_groups for p in g["params"]}
    for p in vae.parameters():
        assert not p.requires_grad
        assert id(p) not in opt_ids

    assert trainer.ema is not None
    w0 = model.conv_out.bias.detach().clone()
    ema0 = trainer.eval_model.conv_out.bias.detach().clone()
    assert float((w0 - ema0).abs().max().item()) == 0.0

    batch = {"img": tp.rand(3, 3, 16, 16)}  # uneven microbatch split (2 + 1)
    metrics = trainer.train_step(batch, loss_fn=recon_loss)
    assert metrics["train/step"] == 1.0
    assert "train/loss_sup" in metrics
    assert "train/grad_norm" in metrics

    # EMA moved 10% toward updated policy weights (decay=0.9)
    w1 = model.conv_out.bias.detach().clone()
    ema1 = trainer.eval_model.conv_out.bias.detach().clone()
    expected_ema1 = 0.9 * ema0 + 0.1 * w1
    assert float((ema1 - expected_ema1).abs().max().item()) < 1e-6

    # Save & restore SHA-256 verified MEGA checkpoint including ema.mega
    ckpt_dir = trainer.save_checkpoint(tmp_path / "ckpt" / "step-1", stage="A")
    assert (ckpt_dir / "ema.mega").exists()

    model2 = _tiny_unet()
    trainer2 = BaseTrainer(
        model2,
        cfg,
        forward_fn=lambda m, b: m(b["x_t"], b["t"], b["ref"]),
        batch_adapter=DictBatchAdapter(),
    )
    meta = trainer2.load_checkpoint(tmp_path / "ckpt" / "LATEST")
    assert meta["stage"] == "A"
    assert trainer2.step_count == 1
    assert float((trainer2.policy.conv_out.bias - w1).abs().max().item()) < 1e-6
    assert float((trainer2.eval_model.conv_out.bias - ema1).abs().max().item()) < 1e-6


def test_dict_batch_auto_adapter_without_explicit_arg() -> None:
    """Passing a plain dict batch works automatically via DictBatchAdapter."""

    model = tp.nn.Linear(4, 2)
    trainer = BaseTrainer(
        model,
        TrainerConfig(device="cpu", learning_rate=1e-2),
        forward_fn=lambda m, b: m(b["x"]),
    )
    m = trainer.train_step(
        {"x": tp.randn(4, 4), "y": tp.randn(4, 2)},
        loss_fn=lambda out, b: (F.mse_loss(out, b["y"]), {"mse": F.mse_loss(out, b["y"]).detach()}),
    )
    assert m["train/step"] == 1.0
    assert "train/mse" in m


def test_trainer_config_compile_mode_and_adapter_fast_paths() -> None:
    """compile_mode defaults to reduce-overhead and single-step fast paths stay exact."""
    assert TrainerConfig().compile_mode == "reduce-overhead"
    assert TrainerConfig(compile_mode="default").compile_mode == "default"

    adapter = DictBatchAdapter(batch_size_key="x")
    batch = {"x": tp.randn(4, 4), "y": tp.randn(4, 2), "tag": "same"}
    placed = adapter.to_device(batch, "cpu")
    assert placed is batch

    tp.manual_seed(0)
    m1 = tp.nn.Linear(4, 2)
    m2 = tp.nn.Linear(4, 2)
    m2.load_state_dict(m1.state_dict())
    t1 = BaseTrainer(
        m1,
        TrainerConfig(device="cpu", learning_rate=1e-2, gradient_accumulation_steps=1),
        forward_fn=lambda m, b: m(b["x"]),
        batch_adapter=adapter,
    )
    t2 = BaseTrainer(
        m2,
        TrainerConfig(device="cpu", learning_rate=1e-2, gradient_accumulation_steps=2),
        forward_fn=lambda m, b: m(b["x"]),
        batch_adapter=adapter,
    )

    def loss_fn(out, b):
        loss = F.mse_loss(out, b["y"])
        return loss, {"mse": loss.detach()}

    r1 = t1.train_step(batch, loss_fn=loss_fn)
    r2 = t2.train_step(batch, loss_fn=loss_fn)
    assert abs(r1["train/loss"] - r2["train/loss"]) < 1e-6
    assert abs(r1["train/mse"] - r1["train/loss"]) < 1e-6
    assert float((m1.weight - m2.weight).abs().max().item()) < 1e-6


def test_deferred_step_metrics_dict_contract() -> None:
    from megatrain.trainer import _StepMetrics

    t_loss = tp.tensor(1.5, dtype=tp.float32)
    t_aux = tp.tensor(0.25, dtype=tp.float32)
    m = _StepMetrics({"train/step": 1.0}, [("train/loss", t_loss), ("train/aux", t_aux)])
    assert isinstance(m, dict)
    assert "train/step" in m and "train/loss" in m and "train/aux" in m
    assert len(m) == 3
    assert m["train/step"] == 1.0
    assert abs(m["train/loss"] - 1.5) < 1e-6
    assert abs(m.get("train/aux", 0.0) - 0.25) < 1e-6
    copied = m.copy()
    assert type(copied) is dict
    assert copied == {"train/step": 1.0, "train/loss": 1.5, "train/aux": 0.25}
