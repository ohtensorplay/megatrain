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
    mtp_sft_loss,
    sft_loss,
    sft_loss_vocab_parallel,
    sft_loss_with_head,
    token_logprobs,
)
from .moe import ExpertMLP, MoE, expert_sharded_parameter_names
from .pipeline import PipelineRunner, StagePlacement, StageTransfer
from .stateless_adam import StatelessAdam
from .trainer import BaseTrainer

_ALIGNMENT_EXPORTS = frozenset(
    {
        "ALIGNMENT_LOSS_TYPES",
        "dpo_loss",
        "kto_loss",
        "orpo_loss",
        "preference_step",
        "sequence_logprobs",
        "sequence_logprobs_with_head",
        "simpo_loss",
    }
)

_CHAT_DATA_EXPORTS = frozenset(
    {
        "KTOSample",
        "PreferenceBatch",
        "PreferenceSample",
        "collate_preferences",
        "collate_preferences_paired",
        "concat_preference_batch",
        "encode_chat_sample",
        "encode_preference_sample",
        "load_chat_samples",
        "verify_inference_token_parity",
    }
)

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


_QUANTIZE_EXPORTS = frozenset(
    {
        "build_compressed_tensors_quant_config",
        "dequantize_weight_w4a16",
        "export_mega_checkpoint",
        "is_w4a16_target",
        "quantize_checkpoint_w4a16",
        "quantize_weight_w4a16",
    }
)


def __getattr__(name: str):
    if name in _ALIGNMENT_EXPORTS:
        from . import alignment

        return getattr(alignment, name)
    if name in _CHAT_DATA_EXPORTS:
        from . import chat_data

        return getattr(chat_data, name)
    if name in _SEARCH_EXPORTS:
        from . import search

        return getattr(search, name)
    if name in _QUANTIZE_EXPORTS:
        from . import quantize

        return getattr(quantize, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(
        set(globals())
        | _ALIGNMENT_EXPORTS
        | _CHAT_DATA_EXPORTS
        | _SEARCH_EXPORTS
        | _QUANTIZE_EXPORTS
    )


__all__ = [
    "ALIGNMENT_LOSS_TYPES",
    "AuxModuleSpec",
    "BaseTrainer",
    "BatchAdapter",
    "DictBatchAdapter",
    "EMAHelper",
    "ExpertMLP",
    "KL_ESTIMATORS",
    "KTOSample",
    "LOSS_TYPES",
    "MoE",
    "PipelineRunner",
    "PreferenceBatch",
    "PreferenceSample",
    "StagePlacement",
    "StageTransfer",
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
    "collate_preferences",
    "collate_preferences_paired",
    "compute_model_digest",
    "concat_preference_batch",
    "detect_hardware_target",
    "dpo_loss",
    "encode_chat_sample",
    "encode_preference_sample",
    "expert_sharded_parameter_names",
    "kto_loss",
    "load_chat_samples",
    "load_locked_trainer_config",
    "mtp_sft_loss",
    "orpo_loss",
    "pack_samples",
    "preference_step",
    "sequence_logprobs",
    "sequence_logprobs_with_head",
    "sft_loss",
    "sft_loss_vocab_parallel",
    "sft_loss_with_head",
    "simpo_loss",
    "slice_batch",
    "token_logprobs",
    "verify_inference_token_parity",
]
