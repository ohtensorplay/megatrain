# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""megaTrain: a generic TensorPlay training core.

The package owns *how* a training step runs (optimizer, FSDP, compile, gradient
accumulation, checkpoint/resume) and a small set of generic objectives. It does
not know about rollouts, rewards, policy versions or RL algorithms: those live
in the RL layer that depends on this package (e.g. megaRL).
"""

from .adapters import AuxModuleSpec, BatchAdapter, DictBatchAdapter, EMAHelper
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

_SEARCH_EXPORTS = frozenset(
    {
        "TrainingBlackBoxVerifier",
        "TrainingRecipeSpace",
        "TrainingSearchSession",
        "check_gpu_quiet",
        "compute_model_digest",
        "detect_hardware_target",
        "load_locked_trainer_config",
    }
)


def __getattr__(name: str):
    if name in _SEARCH_EXPORTS:
        from . import search

        return getattr(search, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _SEARCH_EXPORTS)


__all__ = [
    "AuxModuleSpec",
    "BaseTrainer",
    "BatchAdapter",
    "DictBatchAdapter",
    "EMAHelper",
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
    "TrainingBlackBoxVerifier",
    "TrainingRecipeSpace",
    "TrainingSearchSession",
    "approx_kl",
    "check_gpu_quiet",
    "collate",
    "compute_model_digest",
    "detect_hardware_target",
    "expert_sharded_parameter_names",
    "load_locked_trainer_config",
    "pack_samples",
    "sft_loss",
    "sft_loss_vocab_parallel",
    "sft_loss_with_head",
    "slice_batch",
    "token_logprobs",
]
