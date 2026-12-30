# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Fine-grained gated delta rule linear-attention model module.

A variant of the gated delta rule mixer (see :mod:`mega_models.llm.gated_delta`)
where the decay gate is resolved per channel of the key vector instead of one
scalar per head, built purely on Layer 0 TensorPlay operators
(:func:`tensorplay.nn.functional.chunk_kimi_delta_rule` and
:func:`tensorplay.nn.functional.recurrent_kimi_delta_rule`).
"""

from __future__ import annotations

from typing import Optional

import tensorplay
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from tensorplay import Tensor

from ._gdn_compat import chunk_kimi_delta_rule, recurrent_kimi_delta_rule
from .gated_delta import GatedRMSNorm, _causal_conv1d

__all__ = ["KimiDeltaAttention"]


def _stable_softplus(x: Tensor) -> Tensor:
    """``log(1 + exp(x))`` with an upper bound short-circuit to avoid overflow."""
    return tensorplay.where(x > 20.0, x, tensorplay.log(1.0 + tensorplay.exp(x)))


class KimiDeltaAttention(nn.Module):
    """Fine-grained gated delta rule token mixer.

    Parallel projections produce query/key/value (each passing through a
    shared short causal convolution), a per-head write strength, a low-rank
    per-channel forget gate, and a low-rank output gate. The forget gate maps
    through ``-exp(A_log) * softplus(f(hidden) + dt_bias)`` so it is always a
    non-positive log-decay.

    Args:
        hidden_size: model width of the input and output.
        num_heads: number of heads.
        head_dim: per-head key/value width.
        conv_kernel_size: width of the depthwise causal convolution.
        rms_norm_eps: epsilon of the output gating norm.
        chunk_size: chunk width of the chunked scan path.
        layer_idx: cache slot this layer reads and writes.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        conv_kernel_size: int = 4,
        rms_norm_eps: float = 1e-6,
        chunk_size: int = 64,
        layer_idx: int = 0,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.qkv_dim = head_dim * num_heads
        self.conv_kernel_size = conv_kernel_size
        self.chunk_size = chunk_size
        self.layer_idx = layer_idx
        self.activation = "silu"

        self.q_proj = nn.Linear(hidden_size, self.qkv_dim, bias=False, **factory_kwargs)
        self.k_proj = nn.Linear(hidden_size, self.qkv_dim, bias=False, **factory_kwargs)
        self.v_proj = nn.Linear(hidden_size, self.qkv_dim, bias=False, **factory_kwargs)

        self.conv_dim = self.qkv_dim * 3
        self.conv1d_weight = nn.Parameter(tensorplay.zeros(self.conv_dim, conv_kernel_size, **factory_kwargs))
        self.conv1d_bias = None

        # Fine-grained forget gate: rank-``head_dim`` bottleneck.
        self.f_a_proj = nn.Linear(hidden_size, head_dim, bias=False, **factory_kwargs)
        self.f_b_proj = nn.Linear(head_dim, self.qkv_dim, bias=False, **factory_kwargs)
        self.dt_bias = nn.Parameter(tensorplay.zeros(self.qkv_dim, **factory_kwargs))
        decay_scale = tensorplay.rand(1, 1, num_heads, 1, device=device) * 15.0 + 1.0
        self.A_log = nn.Parameter(tensorplay.log(decay_scale).to(dtype=dtype))

        self.b_proj = nn.Linear(hidden_size, num_heads, bias=False, **factory_kwargs)

        self.g_a_proj = nn.Linear(hidden_size, head_dim, bias=False, **factory_kwargs)
        self.g_b_proj = nn.Linear(head_dim, self.qkv_dim, bias=False, **factory_kwargs)
        self.o_norm = GatedRMSNorm(head_dim, eps=rms_norm_eps, activation="sigmoid", **factory_kwargs)
        self.o_proj = nn.Linear(self.qkv_dim, hidden_size, bias=False, **factory_kwargs)

    def forward(
        self,
        hidden_states: Tensor,
        past_key_values=None,
        position_ids: Optional[Tensor] = None,
    ) -> Tensor:
        """Mix the sequence with the fine-grained gated delta rule.

        Args:
            hidden_states: ``[batch, seq, hidden_size]``.
            past_key_values: optional :class:`~tensorplay.nn.cache.LinearStateCache`
                holding this layer's conv window and recurrent matrix.

        Returns:
            ``[batch, seq, hidden_size]``.
        """
        bsz, seq_len, _ = hidden_states.shape
        mixed = tensorplay.cat(
            [self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)],
            dim=-1,
        ).transpose(1, 2)

        has_state = past_key_values is not None and past_key_values.has_previous_state(self.layer_idx)
        if past_key_values is not None:
            mixed = past_key_values.update_conv_state(self.layer_idx, mixed, self.conv_kernel_size)
        mixed = _causal_conv1d(mixed, self.conv1d_weight, self.conv1d_bias, self.activation)
        mixed = mixed[..., -seq_len:] if past_key_values is not None else mixed[..., :seq_len]

        mixed = mixed.transpose(1, 2)
        query, key, value = tensorplay.split(mixed, [self.qkv_dim] * 3, dim=-1)
        hidden_shape = (bsz, seq_len, self.num_heads, self.head_dim)
        query = query.view(hidden_shape)
        key = key.view(hidden_shape)
        value = value.view(hidden_shape)

        # Per-channel log decay in (-inf, 0].
        forget = self.f_b_proj(self.f_a_proj(hidden_states))
        g = (forget.to(tensorplay.float32) + self.dt_bias).view(hidden_shape)
        g = -self.A_log.to(tensorplay.float32).exp() * _stable_softplus(g)
        beta = tensorplay.sigmoid(self.b_proj(hidden_states))

        initial_state = past_key_values.recurrent_states.get(self.layer_idx) if has_state else None
        if has_state and seq_len == 1:
            core_attn_out, new_state = recurrent_kimi_delta_rule(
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
            core_attn_out, new_state = chunk_kimi_delta_rule(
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

        gate = self.g_b_proj(self.g_a_proj(hidden_states)).view(hidden_shape)
        core_attn_out = self.o_norm(core_attn_out, gate)
        return self.o_proj(core_attn_out.reshape(bsz, seq_len, -1))

    def extra_repr(self) -> str:
        return (
            f"hidden_size={self.hidden_size}, num_heads={self.num_heads}, "
            f"head_dim={self.head_dim}, layer_idx={self.layer_idx}"
        )
