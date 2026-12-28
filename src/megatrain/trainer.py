# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Generic TensorPlay trainer: the *how* of a training step.

Owns the optimizer, FSDP/compile integration, gradient accumulation, frozen
teacher forwards and atomic checkpoint/resume. It deliberately knows nothing
about rollouts, rewards, advantages, importance ratios or policy versions; the
objective is injected per step as ``loss_fn``. RL frameworks subclass this
class and add their own ``update``/``set_version`` methods on top.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import tensorplay as tp

from .adapters import AuxModuleSpec, BatchAdapter, DictBatchAdapter, EMAHelper, prepare_aux_module
from .batch import TrainBatch, pack_samples, slice_batch
from .config import TrainerConfig
from .losses import TensorBatch, sft_loss
from .stateless_adam import StatelessAdam

MANIFEST = "manifest.json"


def _as_float(value: Any) -> float:
    """Normalize a diagnostic scalar (tensor or Python number)."""
    if hasattr(value, "item"):
        if value.numel() == 1:
            return float(value.item())
        return float(value.detach().flatten()[0].item())
    return float(value)


def _materialize_scalars(pending: list[tuple[str, Any]]) -> dict[str, float]:
    """Convert deferred scalar diagnostics to Python floats with minimal D2H syncs.

    Deduplicates tensors that alias the same scalar storage (e.g. when a loss
    function echoes ``loss.detach()`` inside its diagnostic dict) and batches
    same-device, same-dtype CUDA scalars into a single ``tp.stack().tolist()``
    transfer.
    """
    out: dict[str, float] = {}
    if not pending:
        return out

    # Deduplicate single-element tensors by storage identity so shared scalars
    # (such as train/loss and a matching diagnostic entry) are transferred once.
    tensor_keys: list[tuple[str, Any, tuple[Any, ...]]] = []
    unique_by_id: dict[tuple[Any, ...], Any] = {}
    cuda_groups: dict[tuple[Any, Any], list[tuple[tuple[Any, ...], Any]]] = {}

    for key, val in pending:
        if not hasattr(val, "item"):
            out[key] = float(val)
            continue
        if val.numel() != 1:
            out[key] = float(val.detach().flatten()[0].item())
            continue
        ident = (
            val.device,
            val.dtype,
            val.data_ptr(),
            val.storage_offset() if hasattr(val, "storage_offset") else 0,
        )
        tensor_keys.append((key, val, ident))
        if ident not in unique_by_id:
            unique_by_id[ident] = val
            if getattr(val.device, "type", "") == "cuda":
                cuda_groups.setdefault((val.device, val.dtype), []).append((ident, val))

    resolved: dict[tuple[Any, ...], float] = {}
    for (_dev, _dt), group in cuda_groups.items():
        if len(group) >= 2:
            vals = tp.stack([t.detach().reshape(()) for _, t in group]).tolist()
            for (ident, _), fval in zip(group, vals, strict=True):
                resolved[ident] = float(fval)
        else:
            ident, t = group[0]
            resolved[ident] = float(t.item())

    for key, val, ident in tensor_keys:
        fval = resolved.get(ident)
        if fval is None:
            fval = float(val.item())
            resolved[ident] = fval
        out[key] = fval
    return out


class _StepMetrics(dict):
    """Metrics dict deferring CUDA scalar D2H reads until a scalar metric is read.

    Preserves standard ``dict[str, float]`` semantics while avoiding a
    synchronous device-to-host stall at the end of ``train_step()`` when the
    caller reads metrics after step timing or only every N steps.
    """

    __slots__ = ("_pending",)

    def __init__(self, eager: dict[str, float], pending: list[tuple[str, Any]]) -> None:
        super().__init__(eager)
        self._pending: list[tuple[str, Any]] | None = pending if pending else None

    def _materialize(self) -> None:
        pending = self._pending
        if pending is None:
            return
        self._pending = None
        super().update(_materialize_scalars(pending))

    def __getitem__(self, key: str) -> float:
        if self._pending is not None and not super().__contains__(key):
            self._materialize()
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        if self._pending is not None and not super().__contains__(key):
            self._materialize()
        return super().get(key, default)

    def __contains__(self, key: object) -> bool:
        if super().__contains__(key):
            return True
        if self._pending is not None:
            return any(k == key for k, _ in self._pending)
        return False

    def __len__(self) -> int:
        if self._pending is None:
            return super().__len__()
        keys = set(super().keys())
        for k, _ in self._pending:
            keys.add(k)
        return len(keys)

    def __iter__(self):
        self._materialize()
        return super().__iter__()

    def keys(self):
        self._materialize()
        return super().keys()

    def values(self):
        self._materialize()
        return super().values()

    def items(self):
        self._materialize()
        return super().items()

    def copy(self) -> dict[str, float]:
        self._materialize()
        return dict(super().items())

    def __repr__(self) -> str:
        self._materialize()
        return super().__repr__()

    def __eq__(self, other: object) -> bool:
        self._materialize()
        return super().__eq__(other)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _optimizer_state_to_mega(state: dict) -> dict:
    """Stringify integer parameter indices MEGA forbids as dict keys.

    ``AdamW.state_dict()`` keys its per-parameter moments by integer index and
    repeats those indices in ``param_groups[*]['params']``. MEGA requires string
    dict keys, so both are converted together; tensor data and hyperparameters
    pass through untouched.
    """
    return {
        "state": {str(index): value for index, value in state.get("state", {}).items()},
        "param_groups": [
            dict(group, params=[str(p) for p in group.get("params", [])])
            for group in state.get("param_groups", [])
        ],
    }


def _optimizer_state_from_mega(state: dict) -> dict:
    """Inverse of :func:`_optimizer_state_to_mega`."""
    return {
        "state": {int(index): value for index, value in state.get("state", {}).items()},
        "param_groups": [
            dict(group, params=[int(p) for p in group.get("params", [])])
            for group in state.get("param_groups", [])
        ],
    }


class BaseTrainer:
    """Real optimizer-step trainer on TensorPlay.

    ``policy`` must be a TensorPlay module whose ``__call__(input_ids)`` returns
    logits shaped ``[B, L, vocab]``; ``forward_fn`` can override the call when
    a model needs extra arguments (e.g. vision features). ``teacher_model``,
    when given, is always frozen, never optimized and never checkpointed.

    Subclasses (e.g. an RL trainer) can override ``tensor_batch_cls``,
    ``_slice_batch`` and ``_keep_tokens`` to carry extra fields and to define
    which tokens contribute to the loss, without copying the training loop.
    """

    tensor_batch_cls: type = TensorBatch

    def __init__(
        self,
        policy: Any,
        config: TrainerConfig | None = None,
        *,
        optimizer: Any | None = None,
        forward_fn: Callable[[Any, Any], Any] | None = None,
        teacher_model: Any | None = None,
        teacher_fn: Callable[[Any, Any], Any] | None = None,
        scheduler: Any | None = None,
        batch_adapter: BatchAdapter | None = None,
        prepare_batch: Callable[[Any, dict[str, Any]], Any] | None = None,
        aux_models: dict[str, AuxModuleSpec | Any] | None = None,
    ) -> None:
        self.config = config or TrainerConfig()
        if self.config.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be >= 1")
        if self.config.learning_rate < 0:
            raise ValueError("learning_rate must be non-negative")
        if self.config.max_grad_norm is not None and self.config.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be > 0 when set")
        if self.config.optimizer_kind not in ("adamw", "stateless_adam"):
            raise ValueError(f"unknown optimizer_kind: {self.config.optimizer_kind}")
        if self.config.amp_dtype not in ("float16", "bfloat16"):
            raise ValueError("amp_dtype must be 'float16' or 'bfloat16'")
        if self.config.seed is not None:
            random.seed(self.config.seed)
            tp.manual_seed(self.config.seed)
            try:
                import numpy as np

                np.random.seed(self.config.seed)
            except ImportError:  # pragma: no cover
                pass
        self.policy = policy
        self._dp_group = None
        self._expert_parallel_shards = None
        # Forward hooks receive the full TensorBatch so packed/varlen models can
        # use attention_mask, position_ids and cu_seqlens, not just input_ids.
        self._custom_forward_fn = forward_fn is not None
        self.forward_fn = forward_fn or (lambda model, batch: model(batch.input_ids))
        self.teacher_model = teacher_model
        self.teacher_fn = teacher_fn or (lambda model, batch: model(batch.input_ids))
        self.scheduler = scheduler
        self.batch_adapter = batch_adapter
        self.prepare_batch = prepare_batch
        self._device_type = (
            "cuda" if str(self.config.device).startswith("cuda") else str(self.config.device)
        )
        self._target_device = tp.device(self.config.device)
        self._grads_cleared = False
        self.aux_models: dict[str, Any] = {
            name: prepare_aux_module(spec, self.config.device)
            for name, spec in (aux_models or {}).items()
        }
        # Move single-device host policies onto the configured accelerator before
        # wrapping in DDP/FSDP/TP so distributed wrappers see GPU parameters.
        # Policies already placed across multiple devices keep their placement.
        if self._device_type != "cpu" and hasattr(self.policy, "to"):
            param_devs = {
                str(p.device)
                for p in self.policy.parameters()
                if getattr(p.device, "type", "") != "meta"
            }
            if len(param_devs) == 1 and next(iter(param_devs)) != str(self.config.device):
                self.policy = self.policy.to(self.config.device)
        # Parallelism can replace parameter objects (tensor parallelism splits
        # a weight into rank-local shards), so it is applied before the
        # optimizer captures the parameter list.
        if hasattr(self.policy, "enable_gradient_checkpointing"):
            self.policy.enable_gradient_checkpointing(bool(self.config.gradient_checkpointing))
        elif hasattr(self.policy, "language_model") and hasattr(
            self.policy.language_model, "enable_gradient_checkpointing"
        ):
            self.policy.language_model.enable_gradient_checkpointing(
                bool(self.config.gradient_checkpointing)
            )
        self.policy = self._build_parallel_policy(self.policy)
        params = list(self.policy.parameters())
        self._params = params
        if optimizer is None and self.config.optimizer_kind == "stateless_adam":
            optimizer = StatelessAdam(
                params,
                lr=self.config.learning_rate,
                betas=self.config.adam_betas,
                eps=self.config.adam_eps,
                weight_decay=self.config.weight_decay,
                bias_correction=self.config.stateless_bias_correction,
            )
        self.optimizer = optimizer or tp.optim.AdamW(
            params,
            lr=self.config.learning_rate,
            betas=self.config.adam_betas,
            eps=self.config.adam_eps,
            weight_decay=self.config.weight_decay,
            **self._adam_kwargs(),
        )
        if self.config.zero_optimizer:
            self.optimizer = self._shard_optimizer(self.optimizer, params)
        self._opt_params = [p for group in self.optimizer.param_groups for p in group["params"]]
        self.step_count = 0
        self._amp_enabled = bool(self.config.amp) and self._device_type != "cpu"
        self._amp_dtype = getattr(tp, self.config.amp_dtype) if self._amp_enabled else None
        # GradScaler is only needed for fp16. bf16 has fp32 dynamic range,
        # so skipping scale/unscale removes several kernel launches per step.
        self._scaler_enabled = self._amp_enabled and self.config.amp_dtype == "float16"
        self.scaler = tp.amp.GradScaler(self._device_type, enabled=self._scaler_enabled)
        self._compiled: Callable | None = None
        self._compiled_policy: Any | None = None
        if self.config.compile_policy:
            if self._custom_forward_fn or self.batch_adapter is not None:
                self._compiled_policy = tp.compile(
                    self.policy,
                    dynamic=self.config.compile_dynamic,
                    mode=self.config.compile_mode,
                )
            else:
                self._compiled = tp.compile(
                    self._policy_logits,
                    dynamic=self.config.compile_dynamic,
                    mode=self.config.compile_mode,
                )
        self.ema: EMAHelper | None = (
            EMAHelper(
                self.policy,
                decay=self.config.ema_decay,
                warmup_steps=self.config.ema_warmup_steps,
                device=self.config.device,
            )
            if self.config.ema_decay is not None
            else None
        )
        if self.config.checkpoint_dir:
            Path(self.config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        self._ckpt_executor: ThreadPoolExecutor | None = None
        self._pending_ckpt: Future[Path] | None = None

    @property
    def eval_model(self) -> Any:
        """EMA shadow model when ``ema_decay`` is configured, otherwise ``policy``."""
        return self.ema.module if self.ema is not None else self.policy

    # -- parallelism -----------------------------------------------------
    def _parallel_strategy(self) -> str:
        strategy = self.config.parallel
        if strategy == "none" and self.config.fsdp:
            # Backwards compatibility: the old boolean flag meant whole-policy
            # sharding, i.e. the same thing as parallel="fsdp".
            return "fsdp"
        return strategy

    def _sparse_grad_parameters(self, policy):
        """Embedding weights large enough that row-wise reduction pays off.

        Below the threshold a table is touched almost completely each step, so
        the row bookkeeping would cost more than the dense all-reduce it
        replaces.
        """
        if not self.config.sparse_grad_embeddings:
            return None
        from tensorplay.nn import Embedding

        threshold = 8 * 1024 * 1024
        return [
            module.weight
            for module in policy.modules()
            if isinstance(module, Embedding) and module.weight.numel() >= threshold
        ]

    def _vocab_shard_names(self, policy) -> set[str]:
        """Qualified names of vocabulary-sharded projection weights.

        These weights hold different vocabulary rows on each rank, so their
        gradients must not be summed element-wise by the data-parallel
        reduction. The head already produces its shard's complete gradient by
        exchanging hidden states, so exclusion is all that is needed.
        """
        from tensorplay.nn.parallel.vocab_parallel import VocabParallelHead

        names = set()
        for module_name, module in policy.named_modules():
            if isinstance(module, VocabParallelHead):
                names.add(f"{module_name}.weight" if module_name else "weight")
        return names

    def _build_parallel_policy(self, policy):
        strategy = self._parallel_strategy()
        if strategy in ("none", "independent"):
            # "independent" means the process group exists but nothing is
            # reduced; the caller wants ranks to run side by side.
            return policy
        import tensorplay.distributed as dist

        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError(f"parallel={strategy!r} requires an initialized process group")
        sharded_heads = self._vocab_shard_names(policy)
        cp_strategies = ("cp", "cp-dp")
        domain_strategies = ("domain", "domain-dp")
        ep_strategies = ("ep", "ep-dp")
        if sharded_heads and strategy in cp_strategies + ("tp-cp", "tp-cp-dp"):
            raise ValueError(
                "a vocabulary-sharded head cannot be combined with context "
                "parallelism: the head would shard the vocabulary again over "
                "ranks that already hold different sequence blocks"
            )
        if sharded_heads and strategy not in ("ddp", "tp", "tp-dp"):
            raise ValueError(
                "a vocabulary-sharded head already splits the output projection "
                f"across ranks, so parallel={strategy!r} would shard it a second "
                "time; use parallel='ddp' (or 'none') with this model"
            )
        if strategy in ("tp-cp", "tp-cp-dp"):
            return self._build_tp_cp_parallel(policy, strategy)
        if strategy in ("tp", "tp-dp", "tp-fsdp"):
            return self._build_tensor_parallel(policy, strategy, sharded_heads)
        if strategy in cp_strategies:
            return self._build_context_parallel(policy, strategy)
        if strategy in domain_strategies:
            return self._build_domain_parallel(policy, strategy)
        if strategy in ep_strategies:
            return self._build_expert_parallel(policy, strategy)
        if strategy == "ddp":
            from tensorplay.nn.parallel import DistributedDataParallel

            if sharded_heads:
                policy._ddp_params_and_buffers_to_ignore = sharded_heads
            return DistributedDataParallel(
                policy,
                device_ids=[tp.cuda.current_device()],
                bucket_cap_mb=self.config.ddp_bucket_mb,
                gradient_as_bucket_view=self.config.ddp_gradient_as_bucket_view,
                broadcast_buffers=self.config.ddp_broadcast_buffers,
                sparse_grad_params=self._sparse_grad_parameters(policy),
            )
        from tensorplay.distributed.device_mesh import init_device_mesh
        from tensorplay.distributed.fsdp import fully_shard

        world = dist.get_world_size()
        if strategy in ("fsdp", "fsdp-blocks"):
            mesh = init_device_mesh("cuda", (world,))
            if strategy == "fsdp-blocks":
                blocks = getattr(policy, "blocks", None)
                if blocks is None:
                    blocks = getattr(policy, "layers", None)
                if blocks is None:
                    raise ValueError(
                        "parallel='fsdp-blocks' needs the policy to expose a "
                        "'blocks' or 'layers' module list"
                    )
                for block in blocks:
                    fully_shard(block, mesh=mesh)
            return fully_shard(policy, mesh=mesh)
        if strategy == "hsdp":
            replicate = self.config.parallel_replicate_size
            if replicate < 1 or world % replicate:
                raise ValueError(
                    f"parallel_replicate_size {replicate} must divide the world size {world}"
                )
            mesh = init_device_mesh(
                "cuda", (replicate, world // replicate), mesh_dim_names=("replicate", "shard")
            )
            return fully_shard(policy, mesh=mesh)
        raise ValueError(f"unknown parallel strategy: {strategy!r}")

    def _build_tensor_parallel(self, policy, strategy, vocab_shards=None):
        """Split projections across a TP mesh, then replicate along the DP axis."""
        import tensorplay.distributed as dist
        from tensorplay.distributed.device_mesh import init_device_mesh
        from tensorplay.nn.parallel import DistributedDataParallel, apply_tensor_parallel

        world = dist.get_world_size()
        tp_size = int(self.config.parallel_tp_size)
        if tp_size < 1:
            raise ValueError("parallel_tp_size must be >= 1")
        if world % tp_size:
            raise ValueError(f"parallel_tp_size {tp_size} must divide the world size {world}")
        dp_size = world // tp_size
        if strategy == "tp" and dp_size != 1:
            raise ValueError(
                "parallel='tp' is pure tensor parallelism and needs "
                f"parallel_tp_size == world ({world}); use 'tp-dp' for a hybrid"
            )
        if strategy in ("tp-dp", "tp-fsdp") and dp_size == 1:
            raise ValueError(
                f"parallel={strategy!r} needs a data-parallel axis, so "
                "parallel_tp_size must be smaller than the world size"
            )
        plan = self.config.parallel_tp_plan
        if plan is None:
            plan = getattr(policy, "tp_plan", None)
            if callable(plan):
                plan = plan()
        if not plan:
            raise ValueError(
                "parallel='tp' needs a plan: set parallel_tp_plan or expose `tp_plan` on the model"
            )
        if dp_size == 1:
            mesh = init_device_mesh("cuda", (tp_size,), mesh_dim_names=("tp",))
            tp_group = mesh.get_group()
            dp_mesh = None
        else:
            mesh = init_device_mesh("cuda", (dp_size, tp_size), mesh_dim_names=("dp", "tp"))
            tp_group = mesh["tp"].get_group()
            dp_mesh = mesh["dp"]
        apply_tensor_parallel(
            policy,
            tp_group,
            plan,
            sequence_parallel=self.config.parallel_tp_sequence,
        )
        if dp_size == 1:
            return policy
        self._dp_group = dp_mesh.get_group() if hasattr(dp_mesh, "get_group") else dp_mesh
        if strategy == "tp-fsdp":
            from tensorplay.distributed.fsdp import fully_shard

            blocks = getattr(policy, "blocks", None)
            if blocks is None:
                blocks = getattr(policy, "layers", None)
            if blocks is not None:
                for block in blocks:
                    fully_shard(block, mesh=dp_mesh)
            return fully_shard(policy, mesh=dp_mesh)
        return DistributedDataParallel(
            policy,
            device_ids=[tp.cuda.current_device()],
            process_group=self._dp_group,
            bucket_cap_mb=self.config.ddp_bucket_mb,
            gradient_as_bucket_view=self.config.ddp_gradient_as_bucket_view,
            broadcast_buffers=self.config.ddp_broadcast_buffers,
            sparse_grad_params=self._sparse_grad_parameters(policy),
        )

    def _build_tp_cp_parallel(self, policy, strategy):
        """Compose 2-D ``tp-cp`` (CP x TP) or 3-D ``tp-cp-dp`` (DP x CP x TP) meshes."""
        import tensorplay.distributed as dist
        from tensorplay.distributed.device_mesh import init_device_mesh
        from tensorplay.nn.parallel import DistributedDataParallel, apply_tensor_parallel

        world = dist.get_world_size()
        tp_size = int(self.config.parallel_tp_size)
        cp_size = int(self.config.parallel_cp_size)
        if tp_size < 1 or cp_size < 1:
            raise ValueError("parallel_tp_size and parallel_cp_size must be >= 1")
        if world % (tp_size * cp_size):
            raise ValueError(
                f"tp_size ({tp_size}) * cp_size ({cp_size}) must divide world size ({world})"
            )
        dp_size = world // (tp_size * cp_size)
        if strategy == "tp-cp" and dp_size != 1:
            raise ValueError(
                f"parallel='tp-cp' needs tp_size * cp_size == world ({world}); "
                "use 'tp-cp-dp' for a 3-D mesh"
            )
        if strategy == "tp-cp-dp" and dp_size == 1:
            raise ValueError(
                "parallel='tp-cp-dp' needs a data-parallel axis (tp_size * cp_size < world)"
            )
        plan = self.config.parallel_tp_plan
        if plan is None:
            plan = getattr(policy, "tp_plan", None)
            if callable(plan):
                plan = plan()
        if not plan:
            raise ValueError(
                f"parallel={strategy!r} needs a plan: set parallel_tp_plan or expose `tp_plan`"
            )
        if dp_size == 1:
            mesh = init_device_mesh("cuda", (cp_size, tp_size), mesh_dim_names=("cp", "tp"))
            tp_group = mesh["tp"].get_group()
            cp_group = mesh["cp"].get_group()
            dp_group = cp_group
        else:
            mesh = init_device_mesh(
                "cuda", (dp_size, cp_size, tp_size), mesh_dim_names=("dp", "cp", "tp")
            )
            tp_group = mesh["tp"].get_group()
            cp_group = mesh["cp"].get_group()
            dp_group = mesh["dp"].get_group()
        apply_tensor_parallel(
            policy,
            tp_group,
            plan,
            sequence_parallel=self.config.parallel_tp_sequence,
        )
        policy.cp_group = cp_group
        policy.cp_size = cp_size
        policy.cp_rank = dist.get_rank(cp_group)
        policy.cp_dp_size = dp_size
        self._dp_group = dp_group
        return DistributedDataParallel(
            policy,
            device_ids=[tp.cuda.current_device()],
            process_group=dp_group,
            bucket_cap_mb=self.config.ddp_bucket_mb,
            gradient_as_bucket_view=self.config.ddp_gradient_as_bucket_view,
            broadcast_buffers=self.config.ddp_broadcast_buffers,
            sparse_grad_params=self._sparse_grad_parameters(policy),
        )

    def _build_context_parallel(self, policy, strategy):
        """Assign the sequence-block group, then reduce over the whole world.

        The token blocks are disjoint across a context-parallel group, and the
        examples are disjoint across the data-parallel axis, so the combined
        gradient reduction is a plain DDP over the world: each rank's loss is a
        mean over its own block and the average across ranks is the global
        mean. Parameters stay replicated on both axes.
        """
        import tensorplay.distributed as dist
        from tensorplay.distributed.device_mesh import init_device_mesh
        from tensorplay.nn.parallel import DistributedDataParallel

        world = dist.get_world_size()
        cp_size = int(self.config.parallel_cp_size)
        if cp_size < 1:
            raise ValueError("parallel_cp_size must be >= 1")
        if world % cp_size:
            raise ValueError(f"parallel_cp_size {cp_size} must divide the world size {world}")
        dp_size = world // cp_size
        if strategy == "cp" and dp_size != 1:
            raise ValueError(
                "parallel='cp' is pure context parallelism and needs "
                f"parallel_cp_size == world ({world}); use 'cp-dp' for a hybrid"
            )
        if strategy == "cp-dp" and dp_size == 1:
            raise ValueError(
                "parallel='cp-dp' needs a data-parallel axis, so "
                "parallel_cp_size must be smaller than the world size"
            )
        if dp_size == 1:
            mesh = init_device_mesh("cuda", (cp_size,), mesh_dim_names=("cp",))
            cp_group = mesh.get_group()
        else:
            mesh = init_device_mesh("cuda", (dp_size, cp_size), mesh_dim_names=("dp", "cp"))
            cp_group = mesh["cp"].get_group()
        policy.cp_group = cp_group
        policy.cp_size = cp_size
        policy.cp_rank = dist.get_rank(cp_group)
        policy.cp_dp_size = dp_size
        # Both axes contribute disjoint tokens, so the optimizer replicas are
        # identical and the reduction spans the whole world.
        self._dp_group = None
        return DistributedDataParallel(
            policy,
            device_ids=[tp.cuda.current_device()],
            bucket_cap_mb=self.config.ddp_bucket_mb,
            gradient_as_bucket_view=self.config.ddp_gradient_as_bucket_view,
            broadcast_buffers=self.config.ddp_broadcast_buffers,
            sparse_grad_params=self._sparse_grad_parameters(policy),
        )

    def _build_domain_parallel(self, policy, strategy):
        """Assign the spatial domain-parallel group, then reduce over the world."""
        import tensorplay.distributed as dist
        from tensorplay.distributed.device_mesh import init_device_mesh
        from tensorplay.nn.parallel import DistributedDataParallel

        world = dist.get_world_size()
        domain_size = int(self.config.parallel_domain_size)
        if domain_size < 1:
            raise ValueError("parallel_domain_size must be >= 1")
        if world % domain_size:
            raise ValueError(
                f"parallel_domain_size {domain_size} must divide the world size {world}"
            )
        dp_size = world // domain_size
        if strategy == "domain" and dp_size != 1:
            raise ValueError(
                "parallel='domain' is pure spatial domain parallelism and needs "
                f"parallel_domain_size == world ({world}); use 'domain-dp' for a hybrid"
            )
        if strategy == "domain-dp" and dp_size == 1:
            raise ValueError(
                "parallel='domain-dp' needs a data-parallel axis, so "
                "parallel_domain_size must be smaller than the world size"
            )
        device_type = "cuda" if self._device_type == "cuda" else "cpu"
        if dp_size == 1:
            mesh = init_device_mesh(device_type, (domain_size,), mesh_dim_names=("domain",))
            domain_group = mesh.get_group()
        else:
            mesh = init_device_mesh(
                device_type, (dp_size, domain_size), mesh_dim_names=("dp", "domain")
            )
            domain_group = mesh["domain"].get_group()
        policy.domain_group = domain_group
        policy.domain_size = domain_size
        policy.domain_rank = dist.get_rank(domain_group)
        policy.domain_dp_size = dp_size
        self._dp_group = None
        device_ids = [tp.cuda.current_device()] if self._device_type == "cuda" else None
        return DistributedDataParallel(
            policy,
            device_ids=device_ids,
            bucket_cap_mb=self.config.ddp_bucket_mb,
            gradient_as_bucket_view=self.config.ddp_gradient_as_bucket_view,
            broadcast_buffers=self.config.ddp_broadcast_buffers,
            sparse_grad_params=self._sparse_grad_parameters(policy),
        )

    def _build_expert_parallel(self, policy, strategy):
        """Shard the experts, then reduce the replication axis only.

        Under pure ``ep`` every rank receives the same tokens and runs its own
        expert block; the block's own collectives already produce the complete
        output and the complete gradient for every replicated weight, so no
        further reduction is applied. Along ``ep-dp`` the extra data axis holds
        whole replicas, so expert shards are replicated there and DDP over that
        axis reduces every parameter, exactly like ``tp-dp``.
        """
        import tensorplay.distributed as dist
        from tensorplay.distributed.device_mesh import init_device_mesh
        from tensorplay.nn.parallel import DistributedDataParallel

        from .moe import prepare_expert_parallel

        world = dist.get_world_size()
        ep_size = int(self.config.parallel_ep_size)
        if ep_size < 1:
            raise ValueError("parallel_ep_size must be >= 1")
        if world % ep_size:
            raise ValueError(f"parallel_ep_size {ep_size} must divide the world size {world}")
        dp_size = world // ep_size
        if strategy == "ep" and dp_size != 1:
            raise ValueError(
                "parallel='ep' is pure expert parallelism and needs "
                f"parallel_ep_size == world ({world}); use 'ep-dp' for a hybrid"
            )
        if strategy == "ep-dp" and dp_size == 1:
            raise ValueError(
                "parallel='ep-dp' needs a data-parallel axis, so "
                "parallel_ep_size must be smaller than the world size"
            )
        if dp_size == 1:
            mesh = init_device_mesh("cuda", (ep_size,), mesh_dim_names=("ep",))
            ep_group = mesh.get_group()
        else:
            mesh = init_device_mesh("cuda", (dp_size, ep_size), mesh_dim_names=("dp", "ep"))
            ep_group = mesh["ep"].get_group()
        policy.ep_group = ep_group
        policy.ep_size = ep_size
        policy.ep_rank = dist.get_rank(ep_group)
        policy.ep_dp_size = dp_size
        sharded_experts = prepare_expert_parallel(policy, ep_group)
        if dp_size == 1:
            # Rank-local experts and the block's group collectives already make
            # every other gradient complete, so nothing else needs a reduction.
            self._dp_group = None
            self._expert_parallel_shards = sharded_experts
            return policy
        # Experts are replicated along the data axis; the ordinary DDP
        # reduction covers them, so no parameter is excluded here.
        self._dp_group = mesh["dp"].get_group()
        return DistributedDataParallel(
            policy,
            device_ids=[tp.cuda.current_device()],
            process_group=self._dp_group,
            bucket_cap_mb=self.config.ddp_bucket_mb,
            gradient_as_bucket_view=self.config.ddp_gradient_as_bucket_view,
            broadcast_buffers=self.config.ddp_broadcast_buffers,
            sparse_grad_params=self._sparse_grad_parameters(policy),
        )

    def _shard_optimizer(self, optimizer, params):
        """Wrap the optimizer in ZeRO-1 over the data-parallel group."""
        import tensorplay.distributed as dist
        from tensorplay.distributed.optim import ZeroRedundancyOptimizer

        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("zero_optimizer requires an initialized process group")
        if self._parallel_strategy() == "ep":
            raise ValueError(
                "zero_optimizer cannot shard optimizer state across an expert-parallel "
                "group: those ranks hold different experts, so their parameter "
                "replicas do not match; use 'ep-dp' to add a data axis"
            )
        group = self._dp_group
        if dist.get_world_size(group) < 2:
            return optimizer
        if isinstance(optimizer, tp.optim.AdamW):
            return ZeroRedundancyOptimizer(
                params,
                tp.optim.AdamW,
                process_group=group,
                lr=self.config.learning_rate,
                betas=self.config.adam_betas,
                eps=self.config.adam_eps,
                weight_decay=self.config.weight_decay,
                **self._adam_kwargs(),
            )
        defaults = dict(getattr(optimizer, "defaults", {}))
        return ZeroRedundancyOptimizer(params, type(optimizer), process_group=group, **defaults)

    # -- subclass hooks --------------------------------------------------
    def _adam_kwargs(self) -> dict[str, Any]:
        """Optimizer kwargs for the built-in AdamW.

        ``fused=True`` selects TP's single-kernel multi-tensor AdamW. On CUDA it
        is measurably cheaper per step once micro-batches are large enough to
        amortize launches (2.83 -> 2.74 ms at 160M); ``capturable=True`` keeps
        the step legal under CUDA-graph capture. Never request it off CUDA.
        """
        if self.config.fused_optimizer and self._device_type == "cuda":
            return {"fused": True, "capturable": True}
        return {}

    def _slice_batch(self, batch: TrainBatch, start: int, stop: int):
        """Row slicing hook; RL subclasses preserve their extra batch fields."""
        return slice_batch(batch, start, stop)

    def _needs_auto_teacher(self) -> bool:
        """Hook: whether :meth:`train_step` should compute teacher log-probs.

        An RL subclass whose objective only needs a teacher for some algorithms
        overrides this to avoid a wasted frozen forward on every other update.
        """
        return True

    def checkpoint_artifacts(self) -> dict[str, Any]:
        """Named objects saved next to ``model``/``optimizer`` (e.g. a critic).

        Values are serialized with ``tp.save`` and registered in the manifest,
        so checksum verification and pruning apply to them too.
        """
        return {}

    def load_checkpoint_artifacts(self, root: Path, files: dict[str, str]) -> None:
        """Restore artifacts produced by :meth:`checkpoint_artifacts`.

        ``files`` maps every artifact name in the manifest to its digest.
        """
        return None

    def _keep_tokens(self, batch: TrainBatch) -> int:
        """Hook defining the normalization unit (target tokens by default)."""
        return batch.keep_tokens()

    def _keep_tokens_tensors(self, tensors) -> int:
        """Tensor-path counterpart of :meth:`_keep_tokens`."""
        return int(tensors.loss_mask[:, 1:].sum().flatten()[0])

    def _slice_tensor_batch(self, tensors, start: int, stop: int):
        """Zero-copy row slicing for already-materialized device tensors."""
        sliced = copy.copy(tensors)
        rows = int(tensors.input_ids.shape[0])
        for name, value in vars(tensors).items():
            shape = getattr(value, "shape", None)
            if shape is not None and len(shape) > 0 and shape[0] == rows:
                setattr(sliced, name, value[start:stop])
        return sliced

    # -- forward helpers -------------------------------------------------
    def _policy_logits(self, input_ids: Any) -> Any:
        """Backward-compatible call: logits from raw input ids."""
        return self.policy(input_ids)

    def _forward(self, tensors: Any) -> Any:
        model = self._compiled_policy if self._compiled_policy is not None else self.policy
        return self.forward_fn(model, tensors)

    @staticmethod
    def _logprobs(logits: Any, input_ids: Any) -> Any:
        """Per-token log-probabilities from ``[B, L, vocab]`` logits."""
        from .losses import token_logprobs

        return token_logprobs(logits, input_ids)

    def _teacher_logprobs(self, tensors: TensorBatch) -> Any:
        """Frozen teacher log-probs for the whole batch, shape ``[B, L]``."""
        return self._logprobs(self.teacher_fn(self.teacher_model, tensors), tensors.input_ids)

    def _no_sync(self):
        cm = getattr(self.policy, "no_sync", None)
        return cm() if cm is not None else nullcontext()

    def state_dict(self) -> dict:
        """Policy state for weight export/sync hooks in a downstream framework."""
        return self.policy.state_dict()

    # -- training --------------------------------------------------------
    def train_step(
        self,
        batch: TrainBatch,
        *,
        loss_fn: Callable = sft_loss,
        loss_kwargs: dict[str, Any] | None = None,
        aux: dict[str, Any] | None = None,
        dry_run: bool = False,
    ) -> dict:
        """Run one optimizer step over ``batch`` with an injected objective.

        ``loss_fn(model_output, tensor_batch, **kwargs)`` must return
        ``(loss, diagnostics)`` and normalize the loss over its own target
        tokens. Microbatches are then weighted by their share of target tokens
        so accumulation reproduces a single full batch exactly. ``model_output``
        is whatever the model returns: logits for :func:`~megatrain.sft_loss`,
        or hidden states for :func:`~megatrain.sft_loss_with_head`, which fuses
        the vocabulary projection into the loss.

        ``aux`` carries per-row tensors (e.g. ``teacher_logprobs``) that are
        sliced along dimension 0 per microbatch; non-tensor values pass through.
        ``dry_run`` keeps gradients for auditing and skips the optimizer step.
        """
        cfg = self.config
        device = cfg.device
        adapter = self.batch_adapter
        if adapter is None and isinstance(batch, dict):
            adapter = DictBatchAdapter()

        # Generic modality-agnostic path (vision / diffusion / multimodal dicts)
        if adapter is not None:
            return self._train_step_adapted(
                batch,
                adapter=adapter,
                loss_fn=loss_fn,
                loss_kwargs=loss_kwargs,
                aux=aux,
                dry_run=dry_run,
            )

        # Zero-copy path: a data plane can hand us device tensors directly,
        # avoiding a host-side rebuild of every batch on every step.
        tensor_input = hasattr(batch, "input_ids") and hasattr(
            getattr(batch, "input_ids", None), "shape"
        )
        batch_size = int(batch.input_ids.shape[0]) if tensor_input else batch.size
        n = min(cfg.gradient_accumulation_steps, batch_size)
        size = (batch_size + n - 1) // n
        spans = [(start, min(start + size, batch_size)) for start in range(0, batch_size, size)]
        micros: list = []
        micro_tensors: list = []
        if tensor_input:
            micro_tensors = [self._slice_tensor_batch(batch, s, e) for s, e in spans]
            total_keep = self._keep_tokens_tensors(batch)
            micro_keeps = [self._keep_tokens_tensors(m) for m in micro_tensors]
        else:
            micros = [self._slice_batch(batch, s, e) for s, e in spans]
            total_keep = self._keep_tokens(batch)
            micro_keeps = [self._keep_tokens(m) for m in micros]

        kwargs = dict(loss_kwargs or {})
        if loss_fn is sft_loss and "ce_chunk_tokens" not in kwargs and cfg.ce_chunk_tokens:
            kwargs["ce_chunk_tokens"] = cfg.ce_chunk_tokens
        extra = dict(aux or {})
        if (
            self.teacher_model is not None
            and self._needs_auto_teacher()
            and "teacher_logprobs" not in extra
            and "teacher_logprobs" not in kwargs
        ):
            with tp.no_grad():
                teacher_input = (
                    batch if tensor_input else self.tensor_batch_cls(batch, device=device)
                )
                extra["teacher_logprobs"] = self._teacher_logprobs(teacher_input)

        self.optimizer.zero_grad(set_to_none=True)
        single_micro = len(spans) == 1
        loss_terms: list[tuple[Any, float]] = []
        diag_terms: dict[str, list[tuple[Any, float]]] = {}
        dev_cm = tp.cuda.device(device) if self._device_type == "cuda" else nullcontext()
        for index, ((start, stop), keep) in enumerate(zip(spans, micro_keeps, strict=True)):
            tensors = (
                (batch if single_micro else micro_tensors[index])
                if tensor_input
                else self.tensor_batch_cls(batch if single_micro else micros[index], device=device)
            )
            if self._amp_enabled:
                with tp.amp.autocast(self._device_type, dtype=self._amp_dtype, enabled=True):
                    logits = (
                        self._compiled(tensors.input_ids)
                        if self._compiled
                        else self._forward(tensors)
                    )
            else:
                logits = (
                    self._compiled(tensors.input_ids) if self._compiled else self._forward(tensors)
                )
            if extra:
                fn_kwargs = dict(kwargs)
                for key, value in extra.items():
                    shape = getattr(value, "shape", None)
                    fn_kwargs[key] = (
                        value[start:stop]
                        if (not single_micro)
                        and shape is not None
                        and len(shape) > 0
                        and shape[0] == batch_size
                        else value
                    )
            else:
                fn_kwargs = kwargs
            accumulation_cm = self._no_sync() if index < len(spans) - 1 else nullcontext()
            weight = keep / max(total_keep, 1)
            with dev_cm, accumulation_cm:
                loss, diag = loss_fn(logits, tensors, **fn_kwargs)
                weighted = loss if weight == 1.0 else loss * weight
                (self.scaler.scale(weighted) if self._scaler_enabled else weighted).backward()
            loss_terms.append((loss.detach() if hasattr(loss, "detach") else loss, weight))
            for key, value in diag.items():
                v_det = value.detach() if hasattr(value, "detach") else value
                diag_terms.setdefault(key, []).append((v_det, weight))
        if self._scaler_enabled:
            self.scaler.unscale_(self.optimizer)
        grad_norm = None
        if cfg.max_grad_norm is not None:
            grad_norm = tp.nn.utils.clip_grad_norm_(
                [param for group in self.optimizer.param_groups for param in group["params"]],
                cfg.max_grad_norm,
            )
        if not dry_run:
            if self._scaler_enabled:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            if self.ema is not None:
                self.ema.update(self.policy)
            self.optimizer.zero_grad(set_to_none=True)
            self.step_count += 1
        pending: list[tuple[str, Any]] = []
        if single_micro and loss_terms[0][1] == 1.0:
            pending.append(("train/loss", loss_terms[0][0]))
            for key, items in diag_terms.items():
                pending.append((f"train/{key}", items[0][0]))
            if grad_norm is not None:
                pending.append(("train/grad_norm", grad_norm))
            metrics = _materialize_scalars(pending)
        else:
            metrics = {}
            for key, items in diag_terms.items():
                metrics[f"train/{key}"] = sum(_as_float(v) * w for v, w in items)
            metrics["train/loss"] = sum(_as_float(v) * w for v, w in loss_terms)
            if grad_norm is not None:
                metrics["train/grad_norm"] = _as_float(grad_norm)
        metrics["train/step"] = float(self.step_count)
        if self._scaler_enabled:
            metrics["train/scale"] = float(self.scaler.get_scale())
        return metrics

    def _zero_grad_if_needed(self) -> None:
        if self._grads_cleared and all(p.grad is None for p in self._opt_params):
            self._grads_cleared = False
            return
        self.optimizer.zero_grad(set_to_none=True)
        self._grads_cleared = False

    def _train_step_adapted(
        self,
        batch: Any,
        *,
        adapter: BatchAdapter,
        loss_fn: Callable,
        loss_kwargs: dict[str, Any] | None = None,
        aux: dict[str, Any] | None = None,
        dry_run: bool = False,
    ) -> dict:
        """Modality-agnostic optimizer step driven by a :class:`BatchAdapter`."""

        cfg = self.config
        device = cfg.device
        self._zero_grad_if_needed()

        if cfg.gradient_accumulation_steps == 1:
            # Fast-path single-microbatch step: skip batch_size/slice/loss_weight,
            # avoid loss * 1.0 autograd node, skip autocast(enabled=False), and
            # defer all scalar metric reads until after optimizer.step().
            target_dev = self._target_device if isinstance(adapter, DictBatchAdapter) else device
            micro = adapter.to_device(batch, target_dev)
            if self.prepare_batch is not None:
                micro = self.prepare_batch(micro, self.aux_models)
            if self._amp_enabled:
                with tp.amp.autocast(self._device_type, dtype=self._amp_dtype, enabled=True):
                    output = self._forward(micro)
            else:
                output = self._forward(micro)
            if loss_kwargs or aux:
                fn_kwargs = dict(loss_kwargs) if loss_kwargs else {}
                if aux:
                    fn_kwargs.update(aux)
                loss, diag = loss_fn(output, micro, **fn_kwargs)
            else:
                loss, diag = loss_fn(output, micro)
            (self.scaler.scale(loss) if self._scaler_enabled else loss).backward()

            if self._scaler_enabled:
                self.scaler.unscale_(self.optimizer)
            grad_norm = None
            if cfg.max_grad_norm is not None:
                grad_norm = tp.nn.utils.clip_grad_norm_(
                    [param for group in self.optimizer.param_groups for param in group["params"]],
                    cfg.max_grad_norm,
                )
            if not dry_run:
                if self._scaler_enabled:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()
                if self.ema is not None:
                    self.ema.update(self.policy)
                self.optimizer.zero_grad(set_to_none=True)
                self._grads_cleared = True
                self.step_count += 1

            loss_det = loss.detach() if hasattr(loss, "detach") else loss
            if self._device_type == "cuda":
                eager: dict[str, float] = {"train/step": float(self.step_count)}
                if self._scaler_enabled:
                    eager["train/scale"] = float(self.scaler.get_scale())
                pending: list[tuple[str, Any]] = [("train/loss", loss_det)]
                if diag:
                    for key, value in diag.items():
                        pending.append(
                            (f"train/{key}", value.detach() if hasattr(value, "detach") else value)
                        )
                if grad_norm is not None:
                    pending.append(
                        (
                            "train/grad_norm",
                            grad_norm.detach() if hasattr(grad_norm, "detach") else grad_norm,
                        )
                    )
                return _StepMetrics(eager, pending)

            if not diag and grad_norm is None:
                metrics = {
                    "train/loss": _as_float(loss_det),
                    "train/step": float(self.step_count),
                }
            else:
                pending_cpu: list[tuple[str, Any]] = [("train/loss", loss_det)]
                for key, value in diag.items():
                    pending_cpu.append((f"train/{key}", value))
                if grad_norm is not None:
                    pending_cpu.append(("train/grad_norm", grad_norm))
                metrics = _materialize_scalars(pending_cpu)
                metrics["train/step"] = float(self.step_count)
            if self._scaler_enabled:
                metrics["train/scale"] = float(self.scaler.get_scale())
            return metrics

        batch_size = adapter.batch_size(batch)
        n = min(cfg.gradient_accumulation_steps, max(batch_size, 1))
        size = (batch_size + n - 1) // n
        spans = [(start, min(start + size, batch_size)) for start in range(0, batch_size, size)]
        raw_micros = [batch] if len(spans) == 1 else [adapter.slice(batch, s, e) for s, e in spans]
        prepared_micros: list[Any] = []
        micro_weights: list[float] = []
        for micro in raw_micros:
            dev_micro = adapter.to_device(micro, device)
            if self.prepare_batch is not None:
                dev_micro = self.prepare_batch(dev_micro, self.aux_models)
            prepared_micros.append(dev_micro)
            if len(spans) > 1:
                micro_weights.append(adapter.loss_weight(dev_micro))
        if len(spans) == 1:
            micro_weights = [1.0]
            total_weight = 1.0
        else:
            total_weight = max(sum(micro_weights), 1e-12)

        kwargs = dict(loss_kwargs or {})
        extra = dict(aux or {})
        loss_terms: list[tuple[Any, float]] = []
        diag_terms: dict[str, list[tuple[Any, float]]] = {}
        for index, ((start, stop), micro, mw) in enumerate(
            zip(spans, prepared_micros, micro_weights, strict=True)
        ):
            if self._amp_enabled:
                with tp.amp.autocast(self._device_type, dtype=self._amp_dtype, enabled=True):
                    output = self._forward(micro)
            else:
                output = self._forward(micro)
            if extra:
                fn_kwargs = dict(kwargs)
                for key, value in extra.items():
                    shape = getattr(value, "shape", None)
                    fn_kwargs[key] = (
                        value[start:stop]
                        if len(spans) > 1
                        and shape is not None
                        and len(shape) > 0
                        and int(shape[0]) == batch_size
                        else value
                    )
            else:
                fn_kwargs = kwargs
            accumulation_cm = self._no_sync() if index < len(spans) - 1 else nullcontext()
            weight = mw / total_weight
            with accumulation_cm:
                loss, diag = loss_fn(output, micro, **fn_kwargs)
                weighted = loss if weight == 1.0 else loss * weight
                (self.scaler.scale(weighted) if self._scaler_enabled else weighted).backward()
            loss_terms.append((loss.detach() if hasattr(loss, "detach") else loss, weight))
            for key, value in diag.items():
                v_det = value.detach() if hasattr(value, "detach") else value
                diag_terms.setdefault(key, []).append((v_det, weight))

        if self._scaler_enabled:
            self.scaler.unscale_(self.optimizer)
        grad_norm = None
        if cfg.max_grad_norm is not None:
            grad_norm = tp.nn.utils.clip_grad_norm_(
                [param for group in self.optimizer.param_groups for param in group["params"]],
                cfg.max_grad_norm,
            )
        if not dry_run:
            if self._scaler_enabled:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            if self.ema is not None:
                self.ema.update(self.policy)
            self.optimizer.zero_grad(set_to_none=True)
            self.step_count += 1

        if len(spans) == 1:
            pending_single: list[tuple[str, Any]] = [("train/loss", loss_terms[0][0])]
            for key, items in diag_terms.items():
                pending_single.append((f"train/{key}", items[0][0]))
            if grad_norm is not None:
                pending_single.append(("train/grad_norm", grad_norm))
            metrics = _materialize_scalars(pending_single)
        else:
            metrics = {}
            for key, items in diag_terms.items():
                metrics[f"train/{key}"] = sum(_as_float(v) * w for v, w in items)
            metrics["train/loss"] = sum(_as_float(v) * w for v, w in loss_terms)
            if grad_norm is not None:
                metrics["train/grad_norm"] = _as_float(grad_norm)
        metrics["train/step"] = float(self.step_count)
        if self._scaler_enabled:
            metrics["train/scale"] = float(self.scaler.get_scale())
        return metrics

    # -- checkpoint / resume --------------------------------------------
    def wait_for_checkpoint(self) -> Path | None:
        """Block until any in-flight asynchronous checkpoint write finishes."""
        if self._pending_ckpt is None:
            return None
        future = self._pending_ckpt
        self._pending_ckpt = None
        return future.result()

    @staticmethod
    def _dist_rank_world() -> tuple[int, int]:
        try:
            import tensorplay.distributed as dist

            if dist.is_available() and dist.is_initialized():
                return int(dist.get_rank()), int(dist.get_world_size())
        except Exception:
            pass
        return 0, 1

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        extra: dict | None = None,
        async_save: bool | None = None,
        sharded: bool | None = None,
        **fields: Any,
    ) -> Path:
        """Atomically publish a resumable checkpoint (sync/async, monolithic/sharded).

        ``extra`` is a generic sidecar; keyword ``fields`` are written at the
        manifest top level so downstream RL trainers can keep version/reward
        state without changing this format. Re-saving an existing version is a
        no-op rather than a destructive overwrite.

        When ``sharded=True`` (or distributed ``world_size > 1``), each rank
        writes its own shard files (``rankXXXXX_*.mega``) with SHA-256 digests
        and rank 0 publishes a format-2 manifest after synchronization.
        When ``async_save=True`` (or ``config.async_checkpoint=True``), tensors
        are snapshotted to CPU synchronously and serialized on a background I/O
        thread; call :meth:`wait_for_checkpoint` before exiting or reloading.
        """
        self.wait_for_checkpoint()
        rank, world = self._dist_rank_world()
        use_sharded = (
            bool(sharded) if sharded is not None else (self.config.sharded_checkpoint or world > 1)
        )
        use_async = bool(async_save) if async_save is not None else self.config.async_checkpoint
        root = Path(self.config.checkpoint_dir or Path(path).parent)
        root.mkdir(parents=True, exist_ok=True)
        target = root / Path(path).name
        if target.exists() and not use_sharded:
            return target

        # Snapshot all mutable state to CPU synchronously so subsequent
        # optimizer steps cannot race with background serialization.
        raw_policy = getattr(self.policy, "module", self.policy)
        model_snap = _snapshot_tree_cpu(raw_policy.state_dict())
        opt_snap = _snapshot_tree_cpu(_optimizer_state_to_mega(self.optimizer.state_dict()))
        sched_snap = (
            _snapshot_tree_cpu(self.scheduler.state_dict())
            if self.scheduler is not None and hasattr(self.scheduler, "state_dict")
            else None
        )
        ema_snap = _snapshot_tree_cpu(self.ema.state_dict()) if self.ema is not None else None
        artifacts_snap = {
            name: _snapshot_tree_cpu(artifact)
            for name, artifact in self.checkpoint_artifacts().items()
        }
        step_val = int(self.step_count)
        rng_val = _rng_state()
        extra_val = dict(extra or {})
        fields_val = dict(fields)
        parallel_strategy = self._parallel_strategy()

        def _write() -> Path:
            if not use_sharded:
                staging = root / f".{target.name}.tmp"
                if staging.exists():
                    _rmtree(staging)
                staging.mkdir(parents=True)
                tp.save(model_snap, staging / "model.mega")
                tp.save(opt_snap, staging / "optimizer.mega")
                files = ["model.mega", "optimizer.mega"]
                if sched_snap is not None:
                    tp.save(sched_snap, staging / "scheduler.mega")
                    files.append("scheduler.mega")
                if ema_snap is not None:
                    tp.save(ema_snap, staging / "ema.mega")
                    files.append("ema.mega")
                for name, artifact in artifacts_snap.items():
                    if name in files:
                        raise ValueError(f"checkpoint artifact shadows a core file: {name}")
                    tp.save(artifact, staging / name)
                    files.append(name)
                payload = {
                    "format": 1,
                    "step": step_val,
                    "extra": extra_val,
                    "rng": rng_val,
                    "files": {name: _digest(staging / name) for name in files},
                }
                payload.update(fields_val)
                (staging / MANIFEST).write_text(
                    json.dumps(payload, sort_keys=True), encoding="utf-8"
                )
                os.replace(staging, target)
                pointer = root / "LATEST"
                tmp_pointer = root / ".LATEST.tmp"
                tmp_pointer.write_text(target.name, encoding="utf-8")
                os.replace(tmp_pointer, pointer)
                self._prune(root)
                return target

            # Distributed / sharded format-2 layout: each rank writes its own
            # prefix inside ``target`` + per-rank digest sidecar, and rank 0
            # publishes the canonical manifest & LATEST pointer.
            target.mkdir(parents=True, exist_ok=True)
            prefix = f"rank{rank:05d}_"
            rank_files: dict[str, str] = {}

            def _atomic_save(filename: str, obj: Any) -> None:
                tmp_file = target / f".tmp_{filename}"
                final_file = target / filename
                tp.save(obj, tmp_file)
                os.replace(tmp_file, final_file)
                rank_files[filename] = _digest(final_file)

            _atomic_save(f"{prefix}model.mega", model_snap)
            _atomic_save(f"{prefix}optimizer.mega", opt_snap)
            if sched_snap is not None:
                _atomic_save(f"{prefix}scheduler.mega", sched_snap)
            if ema_snap is not None:
                _atomic_save(f"{prefix}ema.mega", ema_snap)
            if rank == 0:
                for name, artifact in artifacts_snap.items():
                    _atomic_save(name, artifact)
            rank_meta = {
                "rank": rank,
                "world_size": world,
                "rng": rng_val,
                "files": rank_files,
            }
            rank_manifest_tmp = target / f".{prefix}manifest.json.tmp"
            rank_manifest = target / f"{prefix}manifest.json"
            rank_manifest_tmp.write_text(json.dumps(rank_meta, sort_keys=True), encoding="utf-8")
            os.replace(rank_manifest_tmp, rank_manifest)

            if world > 1:
                try:
                    import tensorplay.distributed as dist

                    if dist.is_available() and dist.is_initialized():
                        dist.barrier()
                except Exception:
                    pass

            if rank == 0:
                all_rank_files: dict[str, dict[str, str]] = {}
                for r in range(world):
                    rm_path = target / f"rank{r:05d}_manifest.json"
                    if rm_path.is_file():
                        rm = json.loads(rm_path.read_text(encoding="utf-8"))
                        all_rank_files[str(r)] = dict(rm.get("files", {}))
                payload = {
                    "format": 2,
                    "step": step_val,
                    "world_size": world,
                    "parallel": parallel_strategy,
                    "extra": extra_val,
                    "rng": rng_val,
                    "files": all_rank_files.get("0", {}),
                    "rank_files": all_rank_files,
                }
                payload.update(fields_val)
                manifest_tmp = target / f".{MANIFEST}.tmp"
                manifest_tmp.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
                os.replace(manifest_tmp, target / MANIFEST)
                pointer = root / "LATEST"
                tmp_pointer = root / ".LATEST.tmp"
                tmp_pointer.write_text(target.name, encoding="utf-8")
                os.replace(tmp_pointer, pointer)
                self._prune(root)
            return target

        if use_async and world == 1:
            if self._ckpt_executor is None:
                self._ckpt_executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="megatrain-ckpt"
                )
            self._pending_ckpt = self._ckpt_executor.submit(_write)
            return target
        return _write()

    def load_checkpoint(self, path: str | Path) -> dict:
        """Verify digests, restore weights/optimizer/RNG, return manifest fields."""
        self.wait_for_checkpoint()
        given = Path(path)
        if given.is_file():
            given = given.parent / given.read_text(encoding="utf-8").strip()
        root = given
        payload = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
        fmt = payload.get("format")
        if fmt == 1:
            for name, expected in payload["files"].items():
                actual = _digest(root / name)
                if actual != expected:
                    raise ValueError(f"checksum mismatch for {name}: {actual} != {expected}")
            raw_policy = getattr(self.policy, "module", self.policy)
            raw_policy.load_state_dict(tp.load(root / "model.mega"))
            if "optimizer.mega" in payload["files"]:
                saved = tp.load(root / "optimizer.mega")
                self.optimizer.load_state_dict(_optimizer_state_from_mega(saved))
            else:
                raise ValueError("checkpoint has no optimizer artifact")
            if self.scheduler is not None and "scheduler.mega" in payload["files"]:
                self.scheduler.load_state_dict(tp.load(root / "scheduler.mega"))
            if self.ema is not None and "ema.mega" in payload["files"]:
                self.ema.load_state_dict(tp.load(root / "ema.mega"))
            self.load_checkpoint_artifacts(root, payload["files"])
            _restore_rng(payload["rng"])
        elif fmt == 2:
            rank, world = self._dist_rank_world()
            saved_world = int(payload.get("world_size", 1))
            if saved_world != world:
                raise ValueError(
                    f"sharded checkpoint world_size={saved_world} does not match "
                    f"current world={world}"
                )
            rank_files = payload.get("rank_files", {}).get(str(rank))
            if not isinstance(rank_files, dict):
                raise ValueError(f"sharded checkpoint has no files for rank {rank}")
            for name, expected in rank_files.items():
                actual = _digest(root / name)
                if actual != expected:
                    raise ValueError(f"checksum mismatch for {name}: {actual} != {expected}")
            prefix = f"rank{rank:05d}_"
            raw_policy = getattr(self.policy, "module", self.policy)
            raw_policy.load_state_dict(tp.load(root / f"{prefix}model.mega"))
            opt_file = f"{prefix}optimizer.mega"
            if opt_file in rank_files:
                self.optimizer.load_state_dict(_optimizer_state_from_mega(tp.load(root / opt_file)))
            else:
                raise ValueError(f"checkpoint has no optimizer artifact for rank {rank}")
            sched_file = f"{prefix}scheduler.mega"
            if self.scheduler is not None and sched_file in rank_files:
                self.scheduler.load_state_dict(tp.load(root / sched_file))
            ema_file = f"{prefix}ema.mega"
            if self.ema is not None and ema_file in rank_files:
                self.ema.load_state_dict(tp.load(root / ema_file))
            self.load_checkpoint_artifacts(root, rank_files)
            rm_path = root / f"{prefix}manifest.json"
            if rm_path.is_file():
                rm = json.loads(rm_path.read_text(encoding="utf-8"))
                _restore_rng(rm["rng"])
            else:
                _restore_rng(payload["rng"])
        else:
            raise ValueError(f"unsupported checkpoint format: {fmt}")
        self.step_count = int(payload["step"])
        result = dict(payload)
        result.pop("format", None)
        result.pop("files", None)
        result.pop("rank_files", None)
        return result

    def _prune(self, root: Path) -> None:
        keep = self.config.max_checkpoints
        if keep < 1:
            return
        dirs = [p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")]
        dirs.sort(key=lambda p: p.stat().st_mtime_ns, reverse=True)
        for stale in dirs[keep:]:
            _rmtree(stale)

    # -- production loop -------------------------------------------------
    def fit(
        self,
        samples: Any,
        *,
        max_tokens: int,
        epochs: int = 1,
        alignment: int = 1,
        shuffle: bool = True,
        seed: int | None = None,
        checkpoint_every: int | None = None,
        checkpoint_dir: str | Path | None = None,
        on_step: Callable[[dict], None] | None = None,
    ):
        """Streaming pretraining/SFT loop over tokenized samples.

        Samples are split into aligned windows and packed by token budget each
        epoch; checkpoints are published at a fixed optimizer-step cadence and
        are resumable via :meth:`load_checkpoint` (which restores the RNG and
        optimizer/scheduler state). Yields one metrics dict per step.
        """
        if epochs < 1:
            raise ValueError("epochs must be >= 1")
        root = Path(checkpoint_dir or self.config.checkpoint_dir or ".")
        for epoch in range(epochs):
            batches = pack_samples(
                samples,
                max_tokens,
                alignment=alignment,
                shuffle=shuffle,
                seed=None if seed is None else seed + epoch,
            )
            for batch in batches:
                metrics = self.train_step(batch)
                metrics["train/epoch"] = float(epoch)
                if on_step is not None:
                    on_step(metrics)
                if checkpoint_every and self.step_count % checkpoint_every == 0:
                    self.save_checkpoint(root / f"step-{self.step_count}", epoch=epoch)
                yield metrics


def _rng_state() -> dict:
    try:
        import numpy as np
    except ImportError:  # pragma: no cover
        np = None
    py_state = random.getstate()
    state: dict[str, Any] = {
        "python": [list(py_state[1]), py_state[2]],
        "tensorplay": [int(v) for v in tp.get_rng_state().flatten().tolist()],
    }
    if np is not None:
        state["numpy"] = [int(v) for v in np.random.get_state()[1].tolist()]
    return state


def _restore_rng(state: dict) -> None:
    py = state["python"]
    random.setstate((3, tuple(py[0]), py[1]))
    tp.set_rng_state(tp.tensor(state["tensorplay"], dtype=tp.uint8))
    try:
        import numpy as np
    except ImportError:  # pragma: no cover
        return
    if "numpy" in state:
        arr = np.random.get_state()
        np.random.set_state(
            (arr[0], np.array(state["numpy"], dtype=np.uint32), arr[2], arr[3], arr[4])
        )


def _snapshot_tree_cpu(obj: Any) -> Any:
    """Deep-copy tensor trees onto CPU so async checkpoint I/O is race-free."""
    if isinstance(obj, tp.Tensor):
        return obj.detach().to("cpu").clone()
    if isinstance(obj, dict):
        return {k: _snapshot_tree_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_snapshot_tree_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_snapshot_tree_cpu(v) for v in obj)
    return copy.deepcopy(obj)


def _rmtree(path: Path) -> None:
    import shutil

    shutil.rmtree(path, ignore_errors=True)


__all__ = ["BaseTrainer", "MANIFEST"]
