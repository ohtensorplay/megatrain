# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Mixture-of-experts block with expert parallelism.

A :class:`MoE` layer routes each token to its ``top_k`` experts. Under expert
parallelism the experts are partitioned across a group: rank ``r`` owns the
contiguous block ``[r * E_local, (r + 1) * E_local)`` and runs only those
experts. Tokens are *replicated* on every rank of the group (they belong to the
same data-parallel replica), so the router is replicated too and every rank
computes the same routing.

Three collectives make the sharded computation exact without a general
gradient pass:

* the partial expert outputs are summed across the group in the forward, so
  every rank ends up with the complete layer output;
* the router weight gradient is summed across the group in the gate's backward,
  because each rank only routed through its own experts;
* the layer input gradient is summed across the group at the end of the
  backward, so the layers before the block receive the complete gradient on
  every rank and stay identical.

The expert weights are rank-local, so their gradient is already complete for
the expert each rank owns and must never enter the data-parallel reduction;
:func:`expert_sharded_parameter_names` reports them for the trainer. Everything
else in the block — the router and the surrounding layers — is replicated and
reduced by data parallelism as usual.
"""

from __future__ import annotations

import tensorplay as tp
import tensorplay.nn.functional as F
from tensorplay.autograd.function import Function
from tensorplay.nn.modules.container import ModuleList
from tensorplay.nn.modules.linear import Linear
from tensorplay.nn.modules.module import Module

__all__ = [
    "ExpertMLP",
    "MoE",
    "expert_sharded_parameter_names",
    "prepare_expert_parallel",
]


def _dist():
    """Imported lazily so the module can load before the process group exists."""
    import tensorplay.distributed as dist

    return dist


def _group_size(group=None) -> int:
    """``None`` means a single replica: the block is dense, not expert parallel.

    A group is always passed explicitly (the trainer builds the expert mesh), so
    ``None`` must not silently resolve to the default process group: a model
    constructed inside a distributed run would otherwise shard itself.
    """
    if group is None:
        return 1
    return _dist().get_world_size(group)


def _group_rank(group=None) -> int:
    if group is None:
        return 0
    return _dist().get_rank(group)


class _AllReduceSum(Function):
    """Sum the partial outputs across the group; the backward is identity."""

    @staticmethod
    def forward(ctx, tensor, group):
        out = tensor.clone()
        if _group_size(group) > 1:
            _dist().all_reduce(out, op=_dist().ReduceOp.SUM, group=group)
        return out

    @staticmethod
    def backward(ctx, grad):
        return grad, None


class _SumGradAcrossGroup(Function):
    """Identity forward; sum the gradient across the group in backward."""

    @staticmethod
    def forward(ctx, tensor, group):
        ctx.group = group
        return tensor

    @staticmethod
    def backward(ctx, grad):
        grad = grad.clone()
        if _group_size(ctx.group) > 1:
            _dist().all_reduce(grad, op=_dist().ReduceOp.SUM, group=ctx.group)
        return grad, None


class _ExpertGateLinear(Function):
    """``x @ weight.T`` whose weight gradient sums the group's partial routes."""

    @staticmethod
    def forward(ctx, x, weight, group):
        ctx.save_for_backward(x, weight)
        ctx.group = group
        return x @ weight.t()

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        grad_weight = grad.t() @ x
        if _group_size(ctx.group) > 1:
            _dist().all_reduce(grad_weight, op=_dist().ReduceOp.SUM, group=ctx.group)
        grad_x = grad @ weight
        return grad_x, grad_weight, None


class ExpertMLP(Module):
    """One expert: a two-layer feed-forward block.

    With ``gated=True`` the first layer splits into an activation branch and a
    linear gate branch, ``fc2(silu(gate(x)) * fc1(x))``; this is the gated width
    that recent sparse mixtures use, with three matrices per expert.
    """

    def __init__(
        self,
        hidden: int,
        ffn_hidden: int,
        *,
        activation: str = "gelu",
        gated: bool = False,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.fc1 = Linear(hidden, ffn_hidden, bias=bias, device=device, dtype=dtype)
        self.fc2 = Linear(ffn_hidden, hidden, bias=bias, device=device, dtype=dtype)
        if activation not in ("gelu", "relu", "silu"):
            raise ValueError(f"unknown expert activation {activation!r}")
        self.gated = gated
        if gated:
            if activation != "silu":
                raise ValueError("a gated expert needs activation='silu'")
            self.gate = Linear(hidden, ffn_hidden, bias=bias, device=device, dtype=dtype)
        self.activation = activation

    def forward(self, x):
        if self.gated:
            hidden = F.silu(self.gate(x)) * self.fc1(x)
            return self.fc2(hidden)
        x = self.fc1(x)
        x = F.gelu(x) if self.activation == "gelu" else F.relu(x)
        return self.fc2(x)


class MoE(Module):
    """Top-k routed mixture of experts, optionally sharded across a group.

    ``num_experts`` must divide the group size. With a group of one the block is
    the ordinary dense mixture of experts; with a larger group each rank owns
    ``num_experts / group_size`` experts and the group collectives described in
    the module docstring apply.

    Routing is plain softmax followed by top-k renormalization, without an
    auxiliary load-balancing loss, capacity factor or token dropping. The expert
    loop scans every local expert over the whole token batch, so its cost is
    proportional to the local expert count; a production dispatcher would sort
    tokens by destination expert instead.

    An expert that receives no token on a step produces no gradient, so its
    parameters keep ``None``; a data-parallel wrapper must either tolerate
    unused parameters or be told about them.

    ``shared_experts`` adds always-on experts that run on every token and are
    replicated rather than sharded. Their output is added to the routed output
    and they are never part of the expert-parallel parameter exclusion.
    """

    def __init__(
        self,
        hidden: int,
        num_experts: int,
        *,
        top_k: int = 2,
        ffn_hidden: int | None = None,
        group=None,
        activation: str = "gelu",
        gated: bool = False,
        shared_experts: int = 0,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        world = _group_size(group)
        if num_experts < 1:
            raise ValueError("num_experts must be >= 1")
        if num_experts % world:
            raise ValueError(f"num_experts {num_experts} must divide by the group size {world}")
        if top_k < 1 or top_k > num_experts:
            raise ValueError(f"top_k {top_k} must be in [1, {num_experts}]")
        self.hidden = hidden
        self.num_experts = num_experts
        self.top_k = top_k
        self.group = group
        self.world = world
        self.local_experts = num_experts // world
        self.rank = _group_rank(group)
        self.expert_start = self.rank * self.local_experts
        self.gate = Linear(hidden, num_experts, bias=False, device=device, dtype=dtype)
        if ffn_hidden is None:
            ffn_hidden = 4 * hidden
        self.experts = ModuleList(
            [
                ExpertMLP(
                    hidden,
                    ffn_hidden,
                    activation=activation,
                    gated=gated,
                    bias=bias,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(self.local_experts)
            ]
        )
        # Shared experts are replicated: every rank runs them on every token,
        # so they take no part in the expert sharding or the exclusion set.
        self.shared = (
            ModuleList(
                [
                    ExpertMLP(
                        hidden,
                        ffn_hidden,
                        activation=activation,
                        gated=gated,
                        bias=bias,
                        device=device,
                        dtype=dtype,
                    )
                    for _ in range(shared_experts)
                ]
            )
            if shared_experts
            else None
        )

    def shard_for_ep(self, group) -> None:
        """Keep only the expert block owned by this rank of ``group``.

        The block is built with every expert so a model can be constructed
        before the process group exists; the trainer calls this once the
        expert-parallel mesh is known. It drops the other experts' parameters
        and rewrites the expert indexing so ``experts[i]`` is local expert
        ``i``. Calling it again with the same group is a no-op.
        """
        world = _group_size(group)
        if self.num_experts % world:
            raise ValueError(
                f"num_experts {self.num_experts} must divide by the group size {world}"
            )
        rank = _group_rank(group)
        local = self.num_experts // world
        if world == self.world and rank == self.rank and len(self.experts) == local:
            self.group = group
            return
        start = rank * local
        self.group = group
        self.world = world
        self.rank = rank
        self.local_experts = local
        self.expert_start = start
        self.experts = self.experts[start : start + local]

    def forward(self, x):
        shape = x.shape
        hidden = shape[-1]
        if hidden != self.hidden:
            raise ValueError(f"expected hidden {self.hidden}, got {hidden}")
        flat = x.reshape(-1, hidden)
        # The input gradient is partial on every rank; sum it once at the end
        # so the layers before the block see the complete gradient.
        routed_input = _SumGradAcrossGroup.apply(flat, self.group)
        logits = _ExpertGateLinear.apply(routed_input, self.gate.weight, self.group)
        probs = F.softmax(logits, dim=-1)
        weights, indices = tp.topk(probs, self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-9)

        out = tp.zeros_like(flat)
        for local in range(self.local_experts):
            global_expert = self.expert_start + local
            matched = indices == global_expert
            token_has = matched.any(dim=-1)
            token_index = token_has.nonzero().reshape(-1)
            if token_index.numel() == 0:
                continue
            gate_weight = (weights * matched.to(weights.dtype)).sum(dim=-1, keepdim=True)[
                token_index
            ]
            expert_out = self.experts[local](flat[token_index]) * gate_weight
            out = out.index_add(0, token_index, expert_out)

        # Each rank holds only its experts' contribution; sum them so every
        # rank has the complete block output.
        out = _AllReduceSum.apply(out, self.group)
        if self.shared is not None:
            for expert in self.shared:
                out = out + expert(flat)
        return out.reshape(shape)


def _is_ep_moe(submodule) -> bool:
    return isinstance(submodule, MoE) or callable(getattr(submodule, "shard_for_ep", None))


def prepare_expert_parallel(module, group) -> set[str]:
    """Shard every expert-parallel MoE block in ``module`` onto ``group``.

    Returns the qualified names of the rank-local expert parameters, i.e. the
    weights that a data-parallel reduction must leave alone. Only meaningful for
    a pure expert-parallel axis; along a data axis those experts are replicated
    and must be reduced like any other weight.
    """
    found = False
    for submodule in module.modules():
        if _is_ep_moe(submodule):
            submodule.shard_for_ep(group)
            found = True
    if not found:
        raise ValueError("expert parallelism needs at least one MoE block in the policy")
    return expert_sharded_parameter_names(module)


def expert_sharded_parameter_names(module) -> set[str]:
    """Qualified names of the rank-local expert parameters.

    These are the only weights an expert-parallel group must not reduce: each
    rank owns different experts, and the block's own collectives already make
    the replicated parameters complete.
    """
    names = set()
    for module_name, submodule in module.named_modules():
        if not _is_ep_moe(submodule):
            continue
        prefix = f"{module_name}." if module_name else ""
        for local in range(submodule.local_experts):
            for param_name, _ in submodule.experts[local].named_parameters():
                names.add(f"{prefix}experts.{local}.{param_name}")
    return names
