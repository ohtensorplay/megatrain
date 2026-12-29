# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""megaTrain: a generic TensorPlay training core.

The package owns *how* a training step runs (optimizer, FSDP, compile, gradient
accumulation, checkpoint/resume) and a small set of generic objectives. It does
not know about rollouts, rewards, policy versions or RL algorithms: those live
in the RL layer that depends on this package (e.g. megaRL).
"""

from .adapters import AuxModuleSpec, BatchAdapter, DictBatchAdapter, EMAHelper
from .batch import (
    TrainBatch,
    TrainSample,
    collate,
    pack_indexed_by_budget,
    pack_samples,
    slice_batch,
)
from .checkpoint import (
    DCP_FORMAT_VERSION,
    export_hf_safetensors,
    load_dcp_checkpoint,
    load_hf_safetensors,
    save_dcp_checkpoint,
)
from .config import TrainerConfig
from .executor import MicroBatchItem, StepExecutor, StepMetrics
from .fp8_training import (
    FP8Config,
    FP8Linear,
    blockwise_fp8_linear,
    convert_linear_to_fp8,
    hardware_fp8_supported,
    quantize_fp8_blockwise,
    quantize_fp8_tilewise,
)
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
from .moe import (
    AllToAllEPDispatcher,
    DeepEPDispatcher,
    EPDispatchMetadata,
    ExpertMLP,
    MoE,
    expert_sharded_parameter_names,
)
from .parallel import ParallelContext, ParallelPlan, apply_parallel_plan
from .pipeline import (
    PipelineRunner,
    ScheduleStep,
    StagePlacement,
    StageTransfer,
    build_pipeline_schedule_plan,
    run_dualpipe,
    run_interleaved_1f1b,
    run_n_stage_1f1b,
    run_two_stage_1f1b,
    supports_two_stage_1f1b,
)
from .stateless_adam import StatelessAdam
from .trainer import BaseTrainer, TrainRuntime
from .vision import (
    VisionBatch,
    VisionBatchAdapter,
    build_vision_model,
    vision_classification_loss,
    vision_forward,
)

_ALIGNMENT_EXPORTS = frozenset(
    {
        "ALIGNMENT_LOSS_TYPES",
        "apo_down_loss",
        "apo_zero_loss",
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
    "AllToAllEPDispatcher",
    "AuxModuleSpec",
    "BaseTrainer",
    "BatchAdapter",
    "DCP_FORMAT_VERSION",
    "DeepEPDispatcher",
    "DictBatchAdapter",
    "EMAHelper",
    "EPDispatchMetadata",
    "ExpertMLP",
    "FP8Config",
    "FP8Linear",
    "KL_ESTIMATORS",
    "KTOSample",
    "LOSS_TYPES",
    "MicroBatchItem",
    "MoE",
    "ParallelContext",
    "ParallelPlan",
    "PipelineRunner",
    "PreferenceBatch",
    "PreferenceSample",
    "ScheduleStep",
    "StagePlacement",
    "StageTransfer",
    "StatelessAdam",
    "StepExecutor",
    "StepMetrics",
    "TensorBatch",
    "blockwise_fp8_linear",
    "build_pipeline_schedule_plan",
    "convert_linear_to_fp8",
    "hardware_fp8_supported",
    "pack_indexed_by_budget",
    "quantize_fp8_blockwise",
    "quantize_fp8_tilewise",
    "run_dualpipe",
    "run_interleaved_1f1b",
    "run_n_stage_1f1b",
    "TrainBatch",
    "TrainRuntime",
    "TrainSample",
    "TrainerConfig",
    "TrainingBlackBoxVerifier",
    "TrainingRecipeSpace",
    "TrainingSearchSession",
    "VisionBatch",
    "VisionBatchAdapter",
    "apo_down_loss",
    "apo_zero_loss",
    "apply_parallel_plan",
    "approx_kl",
    "build_vision_model",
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
    "export_hf_safetensors",
    "kto_loss",
    "load_chat_samples",
    "load_dcp_checkpoint",
    "load_hf_safetensors",
    "load_locked_trainer_config",
    "mtp_sft_loss",
    "orpo_loss",
    "pack_samples",
    "preference_step",
    "run_two_stage_1f1b",
    "save_dcp_checkpoint",
    "sequence_logprobs",
    "sequence_logprobs_with_head",
    "sft_loss",
    "sft_loss_vocab_parallel",
    "sft_loss_with_head",
    "simpo_loss",
    "slice_batch",
    "supports_two_stage_1f1b",
    "token_logprobs",
    "verify_inference_token_parity",
    "vision_classification_loss",
    "vision_forward",
]
