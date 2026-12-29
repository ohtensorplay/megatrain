# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Composable declarative parallelism over DeviceMesh, DTensor, FSDP2, TP, CP, PP, EP.

Provides one orthogonal :class:`ParallelPlan` abstraction that builds an N-D
``DeviceMesh`` and applies tensor, context, pipeline, expert, spatial-domain,
and data/FSDP2 parallelism without hardcoded strategy string matrices.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import tensorplay as tp

from .pipeline import PipelineRunner, StagePlacement


@dataclass(frozen=True, slots=True)
class ParallelPlan:
    """Orthogonal declarative N-dimensional parallelism plan.

    Every axis defaults to ``1`` (disabled) so arbitrary valid meshes such as
    ``DP x CP x TP``, ``FSDP x TP``, ``DP x EP``, ``PP x DP x TP``, or
    ``CP x TP x EP`` compose directly through a single ``DeviceMesh``.
    """

    dp: int | None = None
    """Data-parallel axis size. ``None`` infers ``world // (pp * cp * ep * domain * tp)``."""
    dp_mode: str = "none"
    """Data-parallel reduction mode: ``none | ddp | fsdp | fsdp-blocks | hsdp``."""
    replicate: int = 1
    """Replicate axis size when ``dp_mode='hsdp'``."""
    tp: int = 1
    """Tensor-parallel group size."""
    cp: int = 1
    """Context-parallel (sequence-block) group size."""
    pp: int = 1
    """Pipeline-parallel stage count."""
    ep: int = 1
    """Expert-parallel group size."""
    domain: int = 1
    """Spatial / geometric domain-parallel group size."""
    independent: bool = False
    """Allow an initialized process group without wrapping or reducing gradients."""
    sequence_parallel: bool = False
    """Enable TP sequence parallelism on norms and residual streams."""
    tp_plan: Mapping[str, Any] | None = None
    """Optional module-name fnmatch -> TP style mapping (defaults to ``policy.tp_plan``)."""
    pp_split_spec: Mapping[str, Any] | None = None
    """Module boundary split spec forwarded to :class:`megatrain.PipelineRunner`."""
    pp_schedule: str = "1f1b"
    """Pipeline schedule name (``1f1b`` | ``interleaved_1f1b`` | ``dualpipe`` | ``gpipe``)."""
    pp_devices: tuple[str, ...] = ()
    """Optional local multi-device tuple for single-process :class:`StagePlacement`."""
    pp_boundaries: tuple[int, ...] | None = None
    """Optional explicit layer cutpoints for local :class:`StagePlacement`."""
    zero_optimizer: bool = False
    """Enable ZeRO-1 optimizer state sharding along the data-parallel axis."""
    sparse_grad_embeddings: bool = False
    """Row-wise sparse gradient reduction for large ``nn.Embedding`` tables under DDP."""
    ddp_bucket_mb: float = 25.0
    ddp_gradient_as_bucket_view: bool = False
    ddp_broadcast_buffers: bool = True

    def __post_init__(self) -> None:
        if self.dp_mode not in ("none", "ddp", "fsdp", "fsdp-blocks", "hsdp"):
            raise ValueError(f"unknown dp_mode: {self.dp_mode!r}")
        for axis_name in ("tp", "cp", "pp", "ep", "domain", "replicate"):
            if int(getattr(self, axis_name)) < 1:
                raise ValueError(f"ParallelPlan.{axis_name} must be >= 1")
        if self.dp is not None and int(self.dp) < 1:
            raise ValueError("ParallelPlan.dp must be >= 1 when set")

    @property
    def is_distributed(self) -> bool:
        if self.independent:
            return False
        if self.pp_devices and len(self.pp_devices) >= 2 and self.dp_mode == "none":
            return False
        return (
            self.dp_mode != "none"
            or (self.dp is not None and self.dp > 1)
            or self.tp > 1
            or self.cp > 1
            or self.pp > 1
            or self.ep > 1
            or self.domain > 1
        )

    @property
    def label(self) -> str:
        if self.independent:
            return "independent"
        if not self.is_distributed and not self.pp_devices:
            return "none"
        parts: list[str] = []
        if self.pp > 1 or self.pp_devices:
            parts.append("pp")
        if self.ep > 1:
            parts.append("ep")
        if self.domain > 1:
            parts.append("domain")
        if self.cp > 1:
            parts.append("cp")
        if self.tp > 1:
            parts.append("tp")
        if self.dp_mode != "none":
            parts.append(self.dp_mode)
        return "-".join(parts) if parts else "none"


@dataclass(slots=True)
class ParallelContext:
    """Resolved mesh, process groups, wrapped policy, and pipeline placement."""

    plan: ParallelPlan
    policy: Any
    mesh: Any | None = None
    dp_group: Any | None = None
    tp_group: Any | None = None
    cp_group: Any | None = None
    pp_group: Any | None = None
    ep_group: Any | None = None
    domain_group: Any | None = None
    expert_shards: Any | None = None
    stage_placement: StagePlacement | None = None

    def build_pipeline_runner(
        self,
        *,
        example_args: tuple[Any, ...],
        n_microbatches: int,
        device: Any = None,
        loss_fn: Callable[..., Any] | None = None,
        split_spec: dict[str, Any] | None = None,
    ) -> PipelineRunner:
        """Instantiate :class:`PipelineRunner` bound to this plan's ``pp`` group."""
        spec = split_spec if split_spec is not None else dict(self.plan.pp_split_spec or {})
        if not spec:
            raise ValueError("build_pipeline_runner requires split_spec or plan.pp_split_spec")
        return PipelineRunner(
            self.policy,
            split_spec=spec,
            example_args=example_args,
            n_microbatches=n_microbatches,
            device=device,
            group=self.pp_group,
            loss_fn=loss_fn,
            schedule=self.plan.pp_schedule,
        )


def _vocab_shard_names(policy: Any) -> set[str]:
    from tensorplay.nn.parallel.vocab_parallel import VocabParallelHead

    names: set[str] = set()
    for module_name, module in policy.named_modules():
        if isinstance(module, VocabParallelHead):
            names.add(f"{module_name}.weight" if module_name else "weight")
    return names


def _sparse_grad_parameters(policy: Any, enabled: bool) -> list[Any] | None:
    if not enabled:
        return None
    from tensorplay.nn import Embedding

    threshold = 8 * 1024 * 1024
    return [
        module.weight
        for module in policy.modules()
        if isinstance(module, Embedding) and module.weight.numel() >= threshold
    ]


def _resolve_tp_plan(policy: Any, plan: ParallelPlan) -> dict[str, Any]:
    mapping = plan.tp_plan
    if mapping is None:
        candidate = getattr(policy, "tp_plan", None)
        mapping = candidate() if callable(candidate) else candidate
    if not mapping:
        raise ValueError(
            "tensor parallelism requires a plan: set ParallelPlan.tp_plan or expose `tp_plan`"
        )
    return dict(mapping)


def _apply_local_stage_placement(policy: Any, plan: ParallelPlan) -> StagePlacement | None:
    if not plan.pp_devices:
        return None
    layers = getattr(policy, "layers", None)
    if layers is None:
        layers = getattr(policy, "blocks", None)
    if layers is None:
        raise ValueError("pp_devices requires policy to expose `layers` or `blocks`")
    placement = StagePlacement.balanced(len(layers), plan.pp_devices, boundaries=plan.pp_boundaries)
    if hasattr(policy, "apply_stage_placement") and callable(policy.apply_stage_placement):
        policy.apply_stage_placement(placement)
    else:
        policy.stage_placement = placement
    return placement


def apply_parallel_plan(
    policy: Any,
    plan: ParallelPlan,
    *,
    device_type: str = "cuda",
) -> ParallelContext:
    """Apply a declarative :class:`ParallelPlan` onto ``policy`` via ``DeviceMesh``."""
    stage_placement = _apply_local_stage_placement(policy, plan)

    if not plan.is_distributed:
        return ParallelContext(plan=plan, policy=policy, stage_placement=stage_placement)

    import tensorplay.distributed as dist
    from tensorplay.distributed.device_mesh import init_device_mesh

    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError(f"parallel={plan.label!r} requires an initialized process group")

    world = int(dist.get_world_size())
    sharded_heads = _vocab_shard_names(policy)
    if sharded_heads:
        if plan.cp > 1:
            raise ValueError(
                "a vocabulary-sharded head cannot be combined with context parallelism"
            )
        if plan.dp_mode in ("fsdp", "fsdp-blocks", "hsdp") or plan.ep > 1 or plan.domain > 1:
            raise ValueError(
                "a vocabulary-sharded head already splits the output projection across ranks "
                f"and cannot be combined with {plan.label!r}"
            )

    mesh_dev = "cuda" if device_type == "cuda" else "cpu"

    # Pure HSDP 2D (replicate, shard) mesh
    if (
        plan.dp_mode == "hsdp"
        and plan.tp == 1
        and plan.cp == 1
        and plan.pp == 1
        and plan.ep == 1
        and plan.domain == 1
    ):
        from tensorplay.distributed.fsdp import fully_shard

        replicate = plan.replicate
        if replicate < 1 or world % replicate:
            raise ValueError(f"replicate={replicate} must divide world size {world}")
        mesh = init_device_mesh(
            mesh_dev,
            (replicate, world // replicate),
            mesh_dim_names=("replicate", "shard"),
        )
        wrapped = fully_shard(policy, mesh=mesh)
        return ParallelContext(
            plan=plan, policy=wrapped, mesh=mesh, stage_placement=stage_placement
        )

    inner_prod = plan.pp * plan.cp * plan.ep * plan.domain * plan.tp
    if world % inner_prod != 0:
        raise ValueError(
            f"product of inner axes (pp={plan.pp} * cp={plan.cp} * ep={plan.ep} * "
            f"domain={plan.domain} * tp={plan.tp} = {inner_prod}) must divide world size ({world})"
        )
    inferred_dp = world // inner_prod
    if plan.dp is not None and plan.dp != inferred_dp:
        raise ValueError(
            f"ParallelPlan.dp={plan.dp} disagrees with world // inner_axes = {inferred_dp}"
        )
    dp_size = inferred_dp

    if inner_prod == 1:
        if plan.dp_mode == "ddp":
            from tensorplay.nn.parallel import DistributedDataParallel

            if sharded_heads:
                policy._ddp_params_and_buffers_to_ignore = sharded_heads
            device_ids = [tp.cuda.current_device()] if device_type == "cuda" else None
            wrapped = DistributedDataParallel(
                policy,
                device_ids=device_ids,
                bucket_cap_mb=plan.ddp_bucket_mb,
                gradient_as_bucket_view=plan.ddp_gradient_as_bucket_view,
                broadcast_buffers=plan.ddp_broadcast_buffers,
                sparse_grad_params=_sparse_grad_parameters(policy, plan.sparse_grad_embeddings),
            )
            return ParallelContext(plan=plan, policy=wrapped, stage_placement=stage_placement)

        if plan.dp_mode in ("fsdp", "fsdp-blocks"):
            from tensorplay.distributed.fsdp import fully_shard

            mesh = init_device_mesh(mesh_dev, (world,))
            if plan.dp_mode == "fsdp-blocks":
                blocks = getattr(policy, "blocks", None)
                if blocks is None:
                    blocks = getattr(policy, "layers", None)
                if blocks is None:
                    raise ValueError(
                        "dp_mode='fsdp-blocks' needs policy to expose 'blocks' or 'layers'"
                    )
                for block in blocks:
                    fully_shard(block, mesh=mesh)
            wrapped = fully_shard(policy, mesh=mesh)
            return ParallelContext(
                plan=plan, policy=wrapped, mesh=mesh, stage_placement=stage_placement
            )

    # Composable N-D DeviceMesh over active axes: (dp?, pp?, cp?, ep?, domain?, tp?)
    axis_specs: list[tuple[str, int]] = []
    if dp_size > 1:
        axis_specs.append(("dp", dp_size))
    if plan.pp > 1:
        axis_specs.append(("pp", plan.pp))
    if plan.cp > 1:
        axis_specs.append(("cp", plan.cp))
    if plan.ep > 1:
        axis_specs.append(("ep", plan.ep))
    if plan.domain > 1:
        axis_specs.append(("domain", plan.domain))
    if plan.tp > 1:
        axis_specs.append(("tp", plan.tp))

    mesh_shape = tuple(size for _, size in axis_specs)
    mesh_names = tuple(name for name, _ in axis_specs)
    mesh = init_device_mesh(mesh_dev, mesh_shape, mesh_dim_names=mesh_names)

    def _axis_submesh(axis_name: str):
        if len(axis_specs) == 1 and axis_specs[0][0] == axis_name:
            return mesh
        return mesh[axis_name]

    def _axis_group(axis_name: str):
        sub = _axis_submesh(axis_name)
        return sub.get_group() if hasattr(sub, "get_group") else sub

    tp_group = cp_group = pp_group = ep_group = domain_group = dp_group = None
    dp_submesh = _axis_submesh("dp") if dp_size > 1 else None
    if dp_submesh is not None:
        dp_group = dp_submesh.get_group() if hasattr(dp_submesh, "get_group") else dp_submesh

    if plan.tp > 1:
        from tensorplay.nn.parallel import apply_tensor_parallel

        tp_group = _axis_group("tp")
        apply_tensor_parallel(
            policy,
            tp_group,
            _resolve_tp_plan(policy, plan),
            sequence_parallel=plan.sequence_parallel,
        )

    if plan.cp > 1:
        cp_group = _axis_group("cp")
        policy.cp_group = cp_group
        policy.cp_size = plan.cp
        policy.cp_rank = dist.get_rank(cp_group)
        policy.cp_dp_size = dp_size

    if plan.domain > 1:
        domain_group = _axis_group("domain")
        policy.domain_group = domain_group
        policy.domain_size = plan.domain
        policy.domain_rank = dist.get_rank(domain_group)
        policy.domain_dp_size = dp_size

    expert_shards = None
    if plan.ep > 1:
        from .moe import prepare_expert_parallel

        ep_group = _axis_group("ep")
        policy.ep_group = ep_group
        policy.ep_size = plan.ep
        policy.ep_rank = dist.get_rank(ep_group)
        policy.ep_dp_size = dp_size
        expert_shards = prepare_expert_parallel(policy, ep_group)

    if plan.pp > 1:
        pp_group = _axis_group("pp")
        policy.pp_group = pp_group
        policy.pp_size = plan.pp
        policy.pp_rank = dist.get_rank(pp_group)

    wrapped = policy
    if plan.dp_mode in ("fsdp", "fsdp-blocks") and dp_submesh is not None:
        from tensorplay.distributed.fsdp import fully_shard

        blocks = getattr(policy, "blocks", None)
        if blocks is None:
            blocks = getattr(policy, "layers", None)
        if blocks is not None:
            for block in blocks:
                fully_shard(block, mesh=dp_submesh)
        wrapped = fully_shard(policy, mesh=dp_submesh)
    elif plan.dp_mode == "ddp":
        from tensorplay.nn.parallel import DistributedDataParallel

        device_ids = [tp.cuda.current_device()] if device_type == "cuda" else None
        ddp_kwargs: dict[str, Any] = {
            "device_ids": device_ids,
            "bucket_cap_mb": plan.ddp_bucket_mb,
            "gradient_as_bucket_view": plan.ddp_gradient_as_bucket_view,
            "broadcast_buffers": plan.ddp_broadcast_buffers,
            "sparse_grad_params": _sparse_grad_parameters(policy, plan.sparse_grad_embeddings),
        }
        # Pure CP or Domain reduces across the full world (disjoint token/spatial shards).
        if (plan.cp > 1 or plan.domain > 1) and plan.tp == 1 and plan.ep == 1 and plan.pp == 1:
            dp_group = None
        else:
            effective_dp_group = dp_group if dp_group is not None else cp_group
            dp_group = effective_dp_group
            if effective_dp_group is not None:
                ddp_kwargs["process_group"] = effective_dp_group
        wrapped = DistributedDataParallel(policy, **ddp_kwargs)

    return ParallelContext(
        plan=plan,
        policy=wrapped,
        mesh=mesh,
        dp_group=dp_group,
        tp_group=tp_group,
        cp_group=cp_group,
        pp_group=pp_group,
        ep_group=ep_group,
        domain_group=domain_group,
        expert_shards=expert_shards,
        stage_placement=stage_placement,
    )


__all__ = [
    "ParallelContext",
    "ParallelPlan",
    "apply_parallel_plan",
]
