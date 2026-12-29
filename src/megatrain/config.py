# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Backend-only training configuration for ``TrainRuntime`` / ``BaseTrainer``.

Nothing in here describes an RL objective: loss selection is a per-step
argument to :meth:`megatrain.BaseTrainer.train_step`, so the same trainer
serves pretraining, SFT, vision, distillation, and RL post-training.
"""

from __future__ import annotations

import dataclasses

from .parallel import ParallelPlan


@dataclasses.dataclass(frozen=True, slots=True)
class TrainerConfig:
    device: str = "cpu"
    gradient_accumulation_steps: int = 1
    """Number of microbatches per optimizer step (``no_sync`` on all but the last)."""

    optimizer_kind: str = "adamw"
    """``adamw`` | ``stateless_adam``."""
    learning_rate: float = 1e-5
    adam_betas: tuple[float, float] = (0.9, 0.999)
    adam_eps: float = 1e-8
    weight_decay: float = 0.0
    stateless_bias_correction: bool = True
    max_grad_norm: float | None = None
    """Global L2 clip before ``optimizer.step()``; ``None`` disables clipping."""

    fused_optimizer: bool = False
    """Use TensorPlay's fused multi-tensor AdamW on CUDA (ignored on CPU)."""

    amp: bool = False
    """Autocast + GradScaler. Automatically inactive on CPU."""
    amp_dtype: str = "float16"
    """``float16`` (with GradScaler) | ``bfloat16`` (no scaler, Ampere+)."""
    gradient_checkpointing: bool = False
    """Enable activation checkpointing on policies exposing ``enable_gradient_checkpointing``."""
    ce_chunk_tokens: int | None = None
    """Cap cross-entropy rows per chunk to bound peak ``log_softmax`` memory."""

    compile_policy: bool = False
    """Enable ``tp.compile`` over the policy forward/backward."""
    compile_dynamic: bool = False
    """Enable symbolic dynamic shapes when ``compile_policy=True``."""
    compile_mode: str = "reduce-overhead"
    """Compilation mode forwarded to ``tp.compile(..., mode=compile_mode)``."""

    parallel: ParallelPlan = dataclasses.field(default_factory=ParallelPlan)
    """Composable declarative N-D :class:`megatrain.ParallelPlan` over ``DeviceMesh``."""

    seed: int | None = None
    """When set, seed Python/TensorPlay/numpy RNGs in ``__init__``."""

    ema_decay: float | None = None
    """When set (e.g. ``0.999``), maintain an EMA shadow copy via ``tp.optim.swa_utils``."""
    ema_warmup_steps: int = 0
    """Number of initial optimizer steps where EMA tracks live weights directly."""

    checkpoint_dir: str | None = None
    max_checkpoints: int = 3
    checkpoint_storage: str = "mega"
    """Core DCP storage backend: ``mega`` (``MegaStorageWriter``) | ``filesystem``."""
    async_checkpoint: bool = False
    """Snapshot tensors to CPU synchronously and write DCP shards on a background thread."""


__all__ = ["TrainerConfig"]
