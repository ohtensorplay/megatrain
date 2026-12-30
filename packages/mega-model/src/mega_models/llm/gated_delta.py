# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Gated delta rule linear-attention model modules.

Provides :class:`GatedRMSNorm` and :class:`GatedDeltaNet`, built purely on
Layer 0 TensorPlay operators (:func:`tensorplay.nn.functional.chunk_gated_delta_rule`
and :func:`tensorplay.nn.functional.recurrent_gated_delta_rule`).

A fine-grained per-channel decay variant lives in
:mod:`mega_models.llm.kimi_delta`.
"""

from __future__ import annotations

from typing import Optional

import tensorplay
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from tensorplay import Tensor

from ._gdn_compat import chunk_gated_delta_rule, recurrent_gated_delta_rule

__all__ = [
    "GatedDeltaNet",
    "GatedRMSNorm",
]


class GatedRMSNorm(nn.Module):
    """RMS normalization over the last dimension followed by a gate.

    The gate is transformed by ``activation`` (``'silu'`` or ``'sigmoid'``)
    and multiplies the normalized vector elementwise. Computation runs in
    float32 and is cast back at the end.
    """

    def __init__(self, dim: int, eps: float = 1e-6, activation: str = "silu", device=None, dtype=None) -> None:
        super().__init__()
        if activation not in ("silu", "sigmoid"):
            raise ValueError(f"unsupported gate activation {activation!r}")
        self.weight = nn.Parameter(tensorplay.ones(dim, device=device, dtype=dtype))
        self.eps = eps
        self.activation = activation

    def forward(self, x: Tensor, gate: Tensor) -> Tensor:
        normed = F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)
        gate_act = F.silu(gate) if self.activation == "silu" else tensorplay.sigmoid(gate)
        return normed * gate_act

    def extra_repr(self) -> str:
        return f"eps={self.eps}, activation={self.activation!r}"


def _causal_conv1d(x: Tensor, weight: Tensor, bias: Optional[Tensor], activation: Optional[str] = None) -> Tensor:
    """Depthwise causal convolution over the trailing (time) dimension.

    ``x`` is ``[batch, channels, seq]`` and ``weight`` is
    ``[channels, kernel_size]`` (one filter per channel). The input is
    zero-padded on the left by ``kernel_size - 1`` so every output position
    only reads present and past inputs.
    """
    kernel_size = weight.shape[-1]
    seq_len = x.shape[-1]
    padded = F.pad(x, (kernel_size - 1, 0))
    out = tensorplay.zeros_like(x)
    for tap in range(kernel_size):
        out = out + weight[:, tap].reshape(-1, 1) * padded[..., tap : tap + seq_len]
    if bias is not None:
        out = out + bias.reshape(-1, 1)
    if activation is not None:
        out = F.silu(out) if activation == "silu" else F.gelu(out)
    return out.to(x.dtype)


class GatedDeltaNet(nn.Module):
    """Gated delta rule token mixer.

    The input is projected to per-head query/key/value plus an output gate
    (``in_proj_qkvz``) and to the beta / slow-rate gate inputs
    (``in_proj_ba``). Query, key and value pass through a short depthwise
    causal convolution; the decay is ``g = -exp(A_log) * softplus(a + dt_bias)``
    per value head, and the delta-rule scan runs in float32. The scan output
    is normalized and gated, then projected back to the model width.

    Args:
        hidden_size: model width of the input and output.
        num_v_heads: number of value heads (the recurrent state's heads).
        num_k_heads: number of key/query heads; must divide ``num_v_heads``,
            shared across value heads by replication.
        head_k_dim: key/query head width.
        head_v_dim: value head width; defaults to ``head_k_dim``.
        conv_kernel_size: width of the depthwise causal convolution.
        rms_norm_eps: epsilon of the output gating norm.
        chunk_size: chunk width of the chunked scan path.
        layer_idx: cache slot this layer reads and writes.
    """

    def __init__(
        self,
        hidden_size: int,
        num_v_heads: int,
        num_k_heads: int,
        head_k_dim: int,
        head_v_dim: Optional[int] = None,
        conv_kernel_size: int = 4,
        rms_norm_eps: float = 1e-6,
        chunk_size: int = 64,
        layer_idx: int = 0,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        if num_v_heads % num_k_heads:
            raise ValueError(f"num_v_heads ({num_v_heads}) must be divisible by num_k_heads ({num_k_heads})")
        if head_v_dim is None:
            head_v_dim = head_k_dim
        self.hidden_size = hidden_size
        self.num_v_heads = num_v_heads
        self.num_k_heads = num_k_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.key_dim = head_k_dim * num_k_heads
        self.value_dim = head_v_dim * num_v_heads
        self.conv_kernel_size = conv_kernel_size
        self.chunk_size = chunk_size
        self.layer_idx = layer_idx
        self.activation = "silu"

        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.in_proj_qkvz = nn.Linear(hidden_size, self.key_dim * 2 + self.value_dim * 2, bias=False, **factory_kwargs)
        self.in_proj_ba = nn.Linear(hidden_size, num_v_heads * 2, bias=False, **factory_kwargs)

        self.conv1d_weight = nn.Parameter(tensorplay.zeros(self.conv_dim, conv_kernel_size, **factory_kwargs))
        self.conv1d_bias = None

        self.dt_bias = nn.Parameter(tensorplay.ones(num_v_heads, **factory_kwargs))
        # Lower bound kept away from 0 so log(A) never becomes -inf.
        decay_scale = tensorplay.rand(num_v_heads, device=device) * 15.99 + 0.01
        self.A_log = nn.Parameter(tensorplay.log(decay_scale).to(dtype=dtype))

        self.norm = GatedRMSNorm(head_v_dim, eps=rms_norm_eps, activation="silu", **factory_kwargs)
        self.out_proj = nn.Linear(self.value_dim, hidden_size, bias=False, **factory_kwargs)

    def _fix_qkvz_ordering(self, mixed_qkvz: Tensor, mixed_ba: Tensor):
        """Split the fused projections into per-head q/k/v/z and b/a.

        The fused layout interleaves ``[q, k, value, z]`` per key-head group so
        that value/z blocks stay contiguous per group; this undoes that.
        """
        bsz, seq_len = mixed_qkvz.shape[:2]
        ratio = self.num_v_heads // self.num_k_heads
        mixed_qkvz = mixed_qkvz.view(bsz, seq_len, self.num_k_heads, 2 * self.head_k_dim + 2 * ratio * self.head_v_dim)
        mixed_ba = mixed_ba.view(bsz, seq_len, self.num_k_heads, 2 * ratio)
        query, key, value, z = tensorplay.split(
            mixed_qkvz,
            [self.head_k_dim, self.head_k_dim, ratio * self.head_v_dim, ratio * self.head_v_dim],
            dim=3,
        )
        b, a = tensorplay.split(mixed_ba, [ratio, ratio], dim=3)
        value = value.reshape(bsz, seq_len, self.num_v_heads, self.head_v_dim)
        z = z.reshape(bsz, seq_len, self.num_v_heads, self.head_v_dim)
        b = b.reshape(bsz, seq_len, self.num_v_heads)
        a = a.reshape(bsz, seq_len, self.num_v_heads)
        return query, key, value, z, b, a

    def forward(
        self,
        hidden_states: Tensor,
        past_key_values=None,
        position_ids: Optional[Tensor] = None,
    ) -> Tensor:
        """Mix the sequence with the gated delta rule.

        Args:
            hidden_states: ``[batch, seq, hidden_size]``.
            past_key_values: optional :class:`~tensorplay.nn.cache.LinearStateCache`
                holding this layer's conv window and recurrent matrix.

        Returns:
            ``[batch, seq, hidden_size]``.
        """
        bsz, seq_len, _ = hidden_states.shape
        query, key, value, z, b, a = self._fix_qkvz_ordering(
            self.in_proj_qkvz(hidden_states), self.in_proj_ba(hidden_states)
        )

        mixed = tensorplay.cat(
            [
                query.reshape(bsz, seq_len, -1),
                key.reshape(bsz, seq_len, -1),
                value.reshape(bsz, seq_len, -1),
            ],
            dim=-1,
        ).transpose(1, 2)

        has_state = past_key_values is not None and past_key_values.has_previous_state(self.layer_idx)
        if past_key_values is not None:
            mixed = past_key_values.update_conv_state(self.layer_idx, mixed, self.conv_kernel_size)
        mixed = _causal_conv1d(mixed, self.conv1d_weight, self.conv1d_bias, self.activation)
        mixed = mixed[..., -seq_len:] if past_key_values is not None else mixed[..., :seq_len]

        mixed = mixed.transpose(1, 2)
        query, key, value = tensorplay.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.view(bsz, seq_len, self.num_k_heads, self.head_k_dim)
        key = key.view(bsz, seq_len, self.num_k_heads, self.head_k_dim)
        value = value.view(bsz, seq_len, self.num_v_heads, self.head_v_dim)

        beta = b.sigmoid()
        g = -self.A_log.to(tensorplay.float32).exp() * F.softplus(a.to(tensorplay.float32) + self.dt_bias)
        ratio = self.num_v_heads // self.num_k_heads
        if ratio > 1:
            query = query.repeat_interleave(ratio, dim=2)
            key = key.repeat_interleave(ratio, dim=2)

        initial_state = past_key_values.recurrent_states.get(self.layer_idx) if has_state else None
        if has_state and seq_len == 1:
            core_attn_out, new_state = recurrent_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=initial_state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            core_attn_out, new_state = chunk_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                chunk_size=self.chunk_size,
                initial_state=initial_state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
        if past_key_values is not None:
            past_key_values.update_recurrent_state(self.layer_idx, new_state)

        core_attn_out = self.norm(core_attn_out, z)
        return self.out_proj(core_attn_out.reshape(bsz, seq_len, -1))

    def extra_repr(self) -> str:
        return (
            f"hidden_size={self.hidden_size}, num_v_heads={self.num_v_heads}, "
            f"num_k_heads={self.num_k_heads}, head_k_dim={self.head_k_dim}, "
            f"head_v_dim={self.head_v_dim}, layer_idx={self.layer_idx}"
        )
