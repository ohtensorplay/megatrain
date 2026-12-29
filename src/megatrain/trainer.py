# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Generic TensorPlay training runtime (``TrainRuntime`` / ``BaseTrainer``).

Owns the optimizer, declarative :class:`ParallelPlan`, canonical
:class:`StepExecutor`, frozen teacher forwards, and core
``tensorplay.distributed.checkpoint`` (DCP) + HF safetensors I/O. Knows nothing
about rollouts, rewards, or RL algorithms.
"""

from __future__ import annotations

import copy
import random
import shutil
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import tensorplay as tp

from .adapters import AuxModuleSpec, BatchAdapter, DictBatchAdapter, EMAHelper, prepare_aux_module
from .batch import TrainBatch, pack_samples, slice_batch
from .checkpoint import (
    DCP_FORMAT_VERSION,
    MANIFEST,
    export_hf_safetensors,
    load_dcp_checkpoint,
    load_hf_safetensors,
    save_dcp_checkpoint,
)
from .config import TrainerConfig
from .executor import (
    MicroBatchItem,
    StepExecutor,
)
from .losses import TensorBatch, sft_loss
from .parallel import ParallelContext, ParallelPlan, apply_parallel_plan
from .stateless_adam import StatelessAdam


def _optimizer_state_to_dcp(state: dict) -> dict:
    """Stringify integer parameter indices for DCP / MEGA serialization."""
    return {
        "state": {str(index): value for index, value in state.get("state", {}).items()},
        "param_groups": [
            {**group, "params": [int(p) for p in group["params"]]}
            for group in state.get("param_groups", [])
        ],
    }


def _optimizer_state_from_dcp(state: dict) -> dict:
    return {
        "state": {int(index): value for index, value in state.get("state", {}).items()},
        "param_groups": [
            {**group, "params": [int(p) for p in group["params"]]}
            for group in state.get("param_groups", [])
        ],
    }


class BaseTrainer:
    """Canonical TensorPlay training runtime (aliased as ``TrainRuntime``).

    Composes :class:`ParallelPlan`, :class:`StepExecutor`, and core
    ``tensorplay.distributed.checkpoint`` (DCP) for LLM, VLM, diffusion,
    physics, vision (CNN/Swin/ViT), and RL post-training workloads.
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
        if not isinstance(self.config.parallel, ParallelPlan):
            raise TypeError(
                "TrainerConfig.parallel must be a ParallelPlan instance, "
                f"got {type(self.config.parallel).__name__}"
            )
        if self.config.seed is not None:
            random.seed(self.config.seed)
            tp.manual_seed(self.config.seed)
            try:
                import numpy as np

                np.random.seed(self.config.seed)
            except ImportError:  # pragma: no cover
                pass

        self.policy = policy
        self.parallel_plan: ParallelPlan = self.config.parallel
        self.parallel_context: ParallelContext | None = None
        self.stage_placement = None
        self._dp_group = None
        self._expert_parallel_shards = None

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
        self.aux_models: dict[str, Any] = {
            name: prepare_aux_module(spec, self.config.device)
            for name, spec in (aux_models or {}).items()
        }

        if self._device_type != "cpu" and hasattr(self.policy, "to"):
            param_devs = {
                str(p.device)
                for p in self.policy.parameters()
                if getattr(p.device, "type", "") != "meta"
            }
            if len(param_devs) == 1 and next(iter(param_devs)) != str(self.config.device):
                self.policy = self.policy.to(self.config.device)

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
        if self.parallel_plan.zero_optimizer:
            self.optimizer = self._shard_optimizer(self.optimizer, params)
        self._opt_params = [p for group in self.optimizer.param_groups for p in group["params"]]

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

        self.executor = StepExecutor(
            policy=self.policy,
            optimizer=self.optimizer,
            device=self.config.device,
            amp=self.config.amp,
            amp_dtype=self.config.amp_dtype,
            max_grad_norm=self.config.max_grad_norm,
            scheduler=self.scheduler,
            ema=self.ema,
            forward_fn=self._step_forward,
            no_sync_fn=self._no_sync,
        )
        self._amp_enabled = self.executor.amp_enabled
        self._amp_dtype = self.executor.amp_dtype
        self._scaler_enabled = self.executor.scaler_enabled
        self.scaler = self.executor.scaler

        if self.config.checkpoint_dir:
            Path(self.config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        self._ckpt_executor: ThreadPoolExecutor | None = None
        self._pending_ckpt: Future[Path] | None = None

    @classmethod
    def for_vision(
        cls,
        model_or_arch: str | tp.nn.Module,
        config: TrainerConfig | None = None,
        *,
        num_classes: int = 1000,
        weights: Any = None,
        model_kwargs: dict[str, Any] | None = None,
        **trainer_kwargs: Any,
    ) -> BaseTrainer:
        """Build a ``TrainRuntime`` pre-wired for ``tensorplay.vision`` CNN/Swin/ViT models."""
        from .vision import VisionBatchAdapter, build_vision_model, vision_forward

        model = (
            build_vision_model(
                model_or_arch,
                num_classes=num_classes,
                weights=weights,
                **(model_kwargs or {}),
            )
            if isinstance(model_or_arch, str)
            else model_or_arch
        )
        trainer_kwargs.setdefault("batch_adapter", VisionBatchAdapter())
        trainer_kwargs.setdefault("forward_fn", vision_forward)
        return cls(model, config, **trainer_kwargs)

    @property
    def step_count(self) -> int:
        return self.executor.step_count

    @step_count.setter
    def step_count(self, value: int) -> None:
        self.executor.step_count = int(value)

    @property
    def eval_model(self) -> Any:
        """EMA shadow model when ``ema_decay`` is configured, otherwise ``policy``."""
        return self.ema.module if self.ema is not None else self.policy

    # -- parallelism -----------------------------------------------------
    def _build_parallel_policy(self, policy: Any) -> Any:
        ctx = apply_parallel_plan(policy, self.parallel_plan, device_type=self._device_type)
        self.parallel_context = ctx
        self._dp_group = ctx.dp_group
        self._expert_parallel_shards = ctx.expert_shards
        self.stage_placement = ctx.stage_placement
        return ctx.policy

    def _shard_optimizer(self, optimizer: Any, params: list[Any]) -> Any:
        """Wrap the optimizer in ZeRO-1 over the data-parallel group."""
        plan = self.parallel_plan
        if plan.dp_mode in ("fsdp", "fsdp-blocks", "hsdp"):
            raise ValueError(
                f"zero_optimizer=True cannot be combined with dp_mode={plan.dp_mode!r}: "
                "FSDP already shards optimizer state"
            )
        if plan.ep > 1 and plan.dp_mode == "none":
            raise ValueError(
                "zero_optimizer=True cannot be combined with pure EP (dp_mode='none'): "
                "ranks hold disjoint experts"
            )
        if not plan.is_distributed:
            return optimizer
        import tensorplay.distributed as dist
        from tensorplay.distributed.optim import ZeroRedundancyOptimizer

        if not dist.is_available() or not dist.is_initialized():
            return optimizer
        group = self._dp_group
        world = dist.get_world_size(group) if group is not None else dist.get_world_size()
        if world <= 1:
            return optimizer
        opt_cls = (
            StatelessAdam if self.config.optimizer_kind == "stateless_adam" else tp.optim.AdamW
        )
        extra = (
            {"bias_correction": self.config.stateless_bias_correction}
            if self.config.optimizer_kind == "stateless_adam"
            else self._adam_kwargs()
        )
        return ZeroRedundancyOptimizer(
            params,
            optimizer_class=opt_cls,
            process_group=group,
            lr=self.config.learning_rate,
            betas=self.config.adam_betas,
            eps=self.config.adam_eps,
            weight_decay=self.config.weight_decay,
            **extra,
        )

    def _adam_kwargs(self) -> dict[str, Any]:
        if not self.config.fused_optimizer or self._device_type != "cuda":
            return {}
        return {"fused": True, "capturable": True}

    # -- extension hooks -------------------------------------------------
    def _slice_batch(self, batch: TrainBatch, start: int, stop: int):
        return slice_batch(batch, start, stop)

    def _needs_auto_teacher(self) -> bool:
        return True

    def checkpoint_artifacts(self) -> dict[str, Any]:
        """Extra state dicts persisted inside the DCP checkpoint alongside policy/optimizer."""
        return {}

    def load_checkpoint_artifacts(self, artifacts: dict[str, Any]) -> None:
        """Restore extra state dicts returned by :meth:`checkpoint_artifacts`."""

    def _keep_tokens(self, batch: TrainBatch) -> int:
        return sum(sum(row) for row in batch.loss_mask)

    def _keep_tokens_tensors(self, tensors: Any) -> int:
        return int(tensors.loss_mask.sum().item())

    def _slice_tensor_batch(self, tensors: Any, start: int, stop: int):
        return type(tensors)(
            input_ids=tensors.input_ids[start:stop],
            attention_mask=tensors.attention_mask[start:stop],
            loss_mask=tensors.loss_mask[start:stop],
            position_ids=tensors.position_ids[start:stop],
            cu_seqlens=None,
            max_seqlen=tensors.max_seqlen,
        )

    def _policy_logits(self, input_ids: Any) -> Any:
        return self.policy(input_ids)

    def _forward(self, tensors: Any) -> Any:
        model = self._compiled_policy if self._compiled_policy is not None else self.policy
        return self.forward_fn(model, tensors)

    def _step_forward(self, payload: Any) -> Any:
        if self._compiled is not None and hasattr(payload, "input_ids"):
            return self._compiled(payload.input_ids)
        return self._forward(payload)

    @staticmethod
    def _logprobs(logits: Any, input_ids: Any) -> Any:
        from .losses import token_logprobs

        return token_logprobs(logits, input_ids)

    def _teacher_logprobs(self, tensors: TensorBatch) -> Any:
        return self._logprobs(self.teacher_fn(self.teacher_model, tensors), tensors.input_ids)

    def _no_sync(self):
        cm = getattr(self.policy, "no_sync", None)
        return cm() if cm is not None else nullcontext()

    def state_dict(self) -> dict:
        """Policy state for weight export/sync hooks in downstream frameworks."""
        return self.policy.state_dict()

    # -- training --------------------------------------------------------
    def train_step(
        self,
        batch: Any,
        *,
        loss_fn: Callable = sft_loss,
        loss_kwargs: dict[str, Any] | None = None,
        aux: dict[str, Any] | None = None,
        dry_run: bool = False,
    ) -> dict[str, float]:
        """Run one optimizer step over ``batch`` via the canonical :class:`StepExecutor`."""
        cfg = self.config
        device = cfg.device
        adapter = self.batch_adapter
        if adapter is None and isinstance(batch, dict):
            adapter = DictBatchAdapter()

        if adapter is not None:
            return self._train_step_adapted(
                batch,
                adapter=adapter,
                loss_fn=loss_fn,
                loss_kwargs=loss_kwargs,
                aux=aux,
                dry_run=dry_run,
            )

        tensor_input = hasattr(batch, "input_ids") and hasattr(
            getattr(batch, "input_ids", None), "shape"
        )
        batch_size = int(batch.input_ids.shape[0]) if tensor_input else batch.size
        n = min(cfg.gradient_accumulation_steps, batch_size)
        size = (batch_size + n - 1) // n
        spans = [(start, min(start + size, batch_size)) for start in range(0, batch_size, size)]
        single_micro = len(spans) == 1

        if tensor_input:
            micro_tensors = (
                [batch]
                if single_micro
                else [self._slice_tensor_batch(batch, s, e) for s, e in spans]
            )
            total_keep = self._keep_tokens_tensors(batch)
            micro_keeps = [self._keep_tokens_tensors(m) for m in micro_tensors]
            payloads = micro_tensors
        else:
            micros = [batch] if single_micro else [self._slice_batch(batch, s, e) for s, e in spans]
            total_keep = self._keep_tokens(batch)
            micro_keeps = [self._keep_tokens(m) for m in micros]
            payloads = [self.tensor_batch_cls(m, device=device) for m in micros]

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

        items = [
            MicroBatchItem(
                start=s,
                stop=e,
                payload=payload,
                weight=keep / max(total_keep, 1),
            )
            for (s, e), payload, keep in zip(spans, payloads, micro_keeps, strict=True)
        ]
        return self.executor.execute_microbatches(
            items,
            loss_fn=loss_fn,
            loss_kwargs=kwargs,
            aux=extra,
            batch_size=batch_size,
            dry_run=dry_run,
        )

    def _train_step_adapted(
        self,
        batch: Any,
        *,
        adapter: BatchAdapter,
        loss_fn: Callable,
        loss_kwargs: dict[str, Any] | None = None,
        aux: dict[str, Any] | None = None,
        dry_run: bool = False,
    ) -> dict[str, float]:
        cfg = self.config
        device = cfg.device

        if cfg.gradient_accumulation_steps == 1:
            target_dev = self._target_device if isinstance(adapter, DictBatchAdapter) else device
            micro = adapter.to_device(batch, target_dev)
            if self.prepare_batch is not None:
                micro = self.prepare_batch(micro, self.aux_models)
            return self.executor.execute_single(
                micro,
                loss_fn=loss_fn,
                loss_kwargs=loss_kwargs,
                aux=aux,
                dry_run=dry_run,
                defer_cuda_sync=True,
            )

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

        items = [
            MicroBatchItem(
                start=s,
                stop=e,
                payload=micro,
                weight=mw / total_weight,
            )
            for (s, e), micro, mw in zip(spans, prepared_micros, micro_weights, strict=True)
        ]
        return self.executor.execute_microbatches(
            items,
            loss_fn=loss_fn,
            loss_kwargs=loss_kwargs,
            aux=aux,
            batch_size=batch_size,
            dry_run=dry_run,
            use_device_context=False,
        )

    # -- checkpoint / resume (Core DCP + HF safetensors) -----------------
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
        storage: str | None = None,
        **fields: Any,
    ) -> Path:
        """Atomically publish a resumable DCP checkpoint."""
        self.wait_for_checkpoint()
        rank, world = self._dist_rank_world()
        use_async = bool(async_save) if async_save is not None else self.config.async_checkpoint
        storage_kind = storage or self.config.checkpoint_storage
        root = Path(self.config.checkpoint_dir or Path(path).parent)
        root.mkdir(parents=True, exist_ok=True)
        target = root / Path(path).name
        if target.exists() and (target / MANIFEST).is_file():
            return target

        raw_policy = getattr(self.policy, "module", self.policy)
        model_snap = _snapshot_tree_cpu(raw_policy.state_dict())
        opt_snap = _snapshot_tree_cpu(_optimizer_state_to_dcp(self.optimizer.state_dict()))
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
        parallel_label = self.parallel_plan.label

        def _write() -> Path:
            saved = save_dcp_checkpoint(
                target,
                model_state=model_snap,
                optimizer_state=opt_snap,
                scheduler_state=sched_snap,
                ema_state=ema_snap,
                artifacts=artifacts_snap,
                step=step_val,
                rng=rng_val,
                extra=extra_val,
                fields=fields_val,
                parallel_strategy=parallel_label,
                storage=storage_kind,
                rank=rank,
                world_size=world,
            )
            if rank == 0:
                self._prune(root)
            return saved

        if use_async and world == 1:
            if self._ckpt_executor is None:
                self._ckpt_executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="megatrain-ckpt"
                )
            self._pending_ckpt = self._ckpt_executor.submit(_write)
            return target
        return _write()

    def load_checkpoint(self, path: str | Path) -> dict:
        """Verify SHA-256 digests and restore weights/optimizer/RNG from a DCP checkpoint."""
        self.wait_for_checkpoint()
        given = Path(path)
        if given.is_file():
            given = given.parent / given.read_text(encoding="utf-8").strip()
        root = given
        _rank, world = self._dist_rank_world()

        raw_policy = getattr(self.policy, "module", self.policy)
        payload, restored = load_dcp_checkpoint(
            root,
            model_template=raw_policy.state_dict(),
            optimizer_template=_optimizer_state_to_dcp(self.optimizer.state_dict()),
            scheduler_template=(
                self.scheduler.state_dict()
                if self.scheduler is not None and hasattr(self.scheduler, "state_dict")
                else None
            ),
            ema_template=self.ema.state_dict() if self.ema is not None else None,
            artifact_templates=self.checkpoint_artifacts(),
            world_size=world,
        )
        raw_policy.load_state_dict(restored["model"])
        self.optimizer.load_state_dict(_optimizer_state_from_dcp(restored["optimizer"]))
        if self.scheduler is not None and "scheduler" in restored:
            self.scheduler.load_state_dict(restored["scheduler"])
        if self.ema is not None and "ema" in restored:
            self.ema.load_state_dict(restored["ema"])
        if restored.get("artifacts"):
            self.load_checkpoint_artifacts(restored["artifacts"])
        if payload.get("rng"):
            _restore_rng(payload["rng"])

        self.step_count = int(payload["step"])
        result = dict(payload)
        for internal_key in (
            "format",
            "backend",
            "storage",
            "files",
            "dcp_files",
            "layouts",
            "artifact_layouts",
        ):
            result.pop(internal_key, None)
        return result

    def export_hf_safetensors(
        self,
        output_dir: str | Path,
        *,
        filename: str = "model.safetensors",
        use_ema: bool = False,
        metadata: dict[str, str] | None = None,
    ) -> Path:
        """Export live or EMA policy weights to HuggingFace ``.safetensors``."""
        source = self.eval_model if use_ema else getattr(self.policy, "module", self.policy)
        hf_fn = getattr(source, "hf_named_tensors", None)
        tensors = hf_fn() if callable(hf_fn) else source.state_dict()
        return export_hf_safetensors(tensors, output_dir, filename=filename, metadata=metadata)

    def load_hf_safetensors(
        self, source: str | Path, *, strict: bool = True
    ) -> dict[str, tp.Tensor]:
        """Load HuggingFace ``.safetensors`` weights directly into the live policy."""
        tensors = load_hf_safetensors(source, map_location="cpu")
        raw_policy = getattr(self.policy, "module", self.policy)
        raw_policy.load_state_dict(tensors, strict=strict)
        return tensors

    def _prune(self, root: Path) -> None:
        keep = self.config.max_checkpoints
        if keep < 1:
            return
        dirs = [p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")]
        dirs.sort(key=lambda p: p.stat().st_mtime_ns, reverse=True)
        for stale in dirs[keep:]:
            shutil.rmtree(stale, ignore_errors=True)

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
        """Streaming pretraining/SFT loop over tokenized samples."""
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


TrainRuntime = BaseTrainer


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


__all__ = ["BaseTrainer", "DCP_FORMAT_VERSION", "MANIFEST", "TrainRuntime"]
