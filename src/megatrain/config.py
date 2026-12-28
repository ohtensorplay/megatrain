# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Backend-only training configuration.

Nothing in here describes an RL objective: loss selection is a per-step
argument to :meth:`megatrain.BaseTrainer.train_step`, so the same trainer
serves pretraining, SFT, distillation and RL post-training.
"""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True, slots=True)
class TrainerConfig:
    device: str = "cpu"
    gradient_accumulation_steps: int = 1
    """Number of microbatches per optimizer step (no_sync on all but the last)."""

    optimizer_kind: str = "adamw"
    """adamw | stateless_adam."""
    learning_rate: float = 1e-5
    adam_betas: tuple[float, float] = (0.9, 0.999)
    adam_eps: float = 1e-8
    weight_decay: float = 0.0
    stateless_bias_correction: bool = True
    max_grad_norm: float | None = None
    """Global L2 clip before optimizer.step(); None disables clipping."""

    fused_optimizer: bool = False
    """Use TP's fused multi-tensor AdamW (CUDA only).

    ``fused=True, capturable=True`` was 2.83 -> 2.74 ms per step at 160M
    parameters, and it keeps the step capturable by CUDA graphs. Ignored on CPU.
    """

    amp: bool = False
    """Autocast + GradScaler. Automatically inactive on CPU."""
    amp_dtype: str = "float16"
    """float16 (with GradScaler) | bfloat16 (no scaler, needs sm80+).
    bfloat16 avoids scaling/unscaling and is usually faster on Ampere+."""
    gradient_checkpointing: bool = False
    """Enable activation checkpointing on policies exposing ``enable_gradient_checkpointing``."""
    ce_chunk_tokens: int | None = None
    """Cap cross-entropy rows per chunk to bound peak log_softmax memory."""

    compile_policy: bool = False
    # tp.compile(dynamic=True) falls back to the graph executor for this model and
    # measured slower + 3.7 GiB heavier than dynamic=False on fixed-shape GPT
    # (84.5k vs 74.9k tok/s). Turn it on only for 真正的 varlen/packed batches.
    compile_dynamic: bool = False
    compile_mode: str = "reduce-overhead"
    """Compilation mode forwarded to ``tp.compile(..., mode=compile_mode)``."""

    parallel: str = "none"
    """Multi-GPU strategy owned by the trainer.

    ``none``        single process, no process group.
    ``independent`` the process group exists but no tensor is reduced; useful
                    for isolating host contention from collective cost.
    ``ddp``         replicated parameters, bucketed gradient all-reduce.
    ``fsdp``        ``fully_shard`` over the whole policy.
    ``fsdp-blocks`` ``fully_shard`` per transformer block plus the root, so
                    all-gather / reduce-scatter can overlap the forward and
                    backward of neighbouring blocks.
    ``hsdp``        ``fsdp`` with a replicated mesh axis: shards are split
                    over ``world_size / parallel_replicate_size`` ranks and
                    replicated over the rest. Best of both when a group fits
                    in one node.
    ``tp``          tensor parallelism over ``parallel_tp_size`` ranks: the
                    model plan splits attention/MLP projections and the
                    vocabulary table inside each rank group, and the remaining
                    ranks form the data-parallel axis.
    ``tp-dp``       tensor parallelism on the ``tp`` mesh axis plus DDP on the
                    ``dp`` axis (2-D hybrid: TP x DP).
    ``tp-fsdp``     tensor parallelism on the ``tp`` mesh axis plus FSDP
                    (``fully_shard``) on the ``dp`` axis (2-D hybrid: TP x FSDP).
    ``tp-cp``       2-D hybrid combining tensor parallelism and context
                    parallelism (CP x TP).
    ``tp-cp-dp``    3-D hybrid mesh combining data, context, and tensor
                    parallelism (DP x CP x TP).
    ``cp``          context parallelism over ``parallel_cp_size`` ranks: each
                    rank owns one contiguous block of the sequence, the
                    residual stream and MLP run on that block, and attention
                    gathers the group's key/value blocks. The model uses
                    :func:`tensorplay.nn.parallel.context_parallel_attention`
                    and receives ``cp_group`` from the trainer.
    ``cp-dp``       context parallelism on the innermost axis plus DDP over the
                    examples (CP x DP).
    ``domain``      non-causal spatial / geometric domain parallelism over
                    ``parallel_domain_size`` ranks: each rank owns a shard of
                    mesh vertices, point-cloud points, or structured grid cells
                    and communicates via
                    :func:`tensorplay.nn.parallel.domain_parallel_reduce_slices`
                    or :func:`tensorplay.nn.parallel.halo_exchange`.
    ``domain-dp``   spatial domain parallelism on the innermost axis plus DDP
                    over independent geometry samples (Domain x DP).
    ``ep``          expert parallelism over ``parallel_ep_size`` ranks: each
                    rank owns a disjoint block of the MoE experts and runs it
                    on the same tokens, so the block output and routed
                    gradients are combined with group collectives. Pure EP needs
                    ``parallel_ep_size == world``.
    ``ep-dp``       expert parallelism on the innermost axis plus DDP over the
                    examples (EP x DP); expert shards are replicated along the
                    data axis and reduced like every other weight.

    A vocabulary-sharded output projection is a *model layout*: the trainer
    detects it under ``ddp`` and keeps its weight out of the reduction, because
    each rank holds different vocabulary rows. Combining it with the sharding
    strategies would shard the head twice and is rejected.
    """
    parallel_replicate_size: int = 1
    """Mesh axes for ``hsdp``: the replicate axis size; the shard axis takes
    the remaining ranks. ``1`` degenerates to plain ``fsdp``."""

    parallel_tp_size: int = 1
    """Tensor-parallel group size for ``parallel`` in ``tp`` / ``tp-dp``.

    Must divide the world size. ``parallel_tp_size=world`` is pure tensor
    parallelism; a smaller value leaves a data-parallel axis of
    ``world / parallel_tp_size`` ranks.
    """

    parallel_tp_plan: dict | None = None
    """Module-name (``fnmatch``) to style mapping used by ``tp``.

    Styles: ``column`` (shard output features), ``row`` (shard input
    features), ``("qkv", num_heads)`` (head-aligned fused projection) and
    ``vocab`` (shard an embedding table). When unset the trainer looks for a
    ``tp_plan`` attribute (or method) on the policy.
    """

    parallel_cp_size: int = 1
    """Context-parallel group size for ``parallel`` in ``cp`` / ``cp-dp``.

    Must divide the world size. ``parallel_cp_size=world`` is pure context
    parallelism; a smaller value leaves a data-parallel axis of
    ``world / parallel_cp_size`` examples. The trainer assigns ``cp_group``,
    ``cp_size`` and ``cp_rank`` on the policy, and the model must own the
    sequence block split: each rank runs on ``sequence / cp_size`` tokens and
    passes the global position ids (block offset included) to its positional
    embedding.
    """

    parallel_domain_size: int = 1
    """Spatial domain-parallel group size for ``parallel`` in ``domain`` / ``domain-dp``.

    Must divide the world size. The trainer assigns ``domain_group``,
    ``domain_size``, ``domain_rank`` and ``domain_dp_size`` on the policy so
    physics neural operators (e.g. :class:`UniversalNeuralOperator`) reduce
    compact physics slices or exchange spatial halos across subdomains.
    """

    parallel_tp_sequence: bool = False
    """Sequence-shard the TP residual stream (tensor + sequence parallelism).

    Column-parallel projections all-gather the sequence before computing,
    row-parallel projections sum and reduce-scatter their partial outputs, and
    the token/position embeddings keep only this rank's positions. Norms and
    residuals then run on the shard. The model must call
    :func:`tensorplay.nn.parallel.gather_sequence` before a replicated output
    head or loss, with ``reduce_grad=False`` when that consumer is replicated.
    """

    parallel_ep_size: int = 1
    """Expert-parallel group size for ``parallel`` in ``ep`` / ``ep-dp``.

    Must divide the world size, and the policy must contain at least one
    :class:`megatrain.MoE` block whose ``num_experts`` divides this size. The
    trainer assigns ``ep_group``, ``ep_size`` and ``ep_rank`` on the policy and
    keeps only this rank's experts, so the expert weights never carry the whole
    table on one device.

    ``ep`` is pure expert parallelism: every rank sees the same tokens, each
    rank runs its own experts, and the block's own collectives make the output
    and the routed gradients complete, so no data-parallel reduction is needed.
    ``ep-dp`` puts an additional data axis outside the expert axis: expert
    shards are replicated along it, so ordinary DDP over that axis reduces
    every parameter.

    ``zero_optimizer`` is rejected with pure ``ep``: the optimizer state cannot
    be sharded across ranks that hold different experts.
    """

    zero_optimizer: bool = False
    """Shard optimizer state across the data-parallel group (ZeRO-1).

    Each rank owns the state for a disjoint parameter slice; after a local
    update the full parameters are all-gathered. It trades one extra
    collective per step for ``1 / dp_size`` of the optimizer memory.
    """

    ddp_bucket_mb: float = 25.0
    ddp_gradient_as_bucket_view: bool = False
    ddp_broadcast_buffers: bool = True
    """DDP bucket cap, gradient/bucket aliasing and buffer broadcast."""

    sparse_grad_embeddings: bool = False
    """Reduce large ``nn.Embedding`` gradients row-wise under DDP.

    A token-embedding gradient is dense in shape but sparse in content: one
    step touches at most ``tokens`` of its ``vocab`` rows. The reducer sends
    the touched rows of every rank (padded to the step maximum) instead of the
    whole table, which is exact because untouched rows are zero everywhere.
    """

    fsdp: bool = False
    """Deprecated alias for ``parallel="fsdp"``."""
    seed: int | None = None
    """When set, seed Python/TensorPlay/numpy RNGs in __init__."""

    ema_decay: float | None = None
    """When set (e.g. ``0.999``), maintain an EMA shadow copy via ``tp.optim.swa_utils``
    and persist it inside SHA-256 verified MEGA checkpoints."""
    ema_warmup_steps: int = 0
    """Number of initial optimizer steps where EMA tracks live weights directly."""

    checkpoint_dir: str | None = None
    max_checkpoints: int = 3
    async_checkpoint: bool = False
    """Write checkpoint files on a background I/O thread after snapshotting to CPU."""
    sharded_checkpoint: bool = False
    """Write rank-sharded format-2 checkpoints (auto-enabled when distributed world > 1)."""


__all__ = ["TrainerConfig"]
