# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""megaTrain: a generic TensorPlay training core.

The package owns *how* a training step runs (optimizer, FSDP, compile, gradient
accumulation, checkpoint/resume) and a small set of generic objectives. It does
not know about rollouts, rewards, policy versions or RL algorithms: those live
in the RL layer that depends on this package (e.g. megaRL).
"""

from .batch import TrainBatch, TrainSample, collate, pack_samples, slice_batch
from .config import TrainerConfig
from .kl import KL_ESTIMATORS, approx_kl
from .losses import (
    LOSS_TYPES,
    TensorBatch,
    sft_loss,
    sft_loss_vocab_parallel,
    sft_loss_with_head,
    token_logprobs,
)
from .moe import ExpertMLP, MoE, expert_sharded_parameter_names
from .pipeline import PipelineRunner
from .stateless_adam import StatelessAdam
from .trainer import BaseTrainer

__all__ = [
    "BaseTrainer",
    "ExpertMLP",
    "KL_ESTIMATORS",
    "LOSS_TYPES",
    "MoE",
    "PipelineRunner",
    "StatelessAdam",
    "TensorBatch",
    "TrainBatch",
    "TrainSample",
    "TrainerConfig",
    "approx_kl",
    "collate",
    "expert_sharded_parameter_names",
    "pack_samples",
    "sft_loss",
    "sft_loss_vocab_parallel",
    "sft_loss_with_head",
    "slice_batch",
    "token_logprobs",
]
