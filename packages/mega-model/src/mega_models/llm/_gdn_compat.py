# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility wrappers for Layer 0 GDN and Kimi Delta attention functions."""

from __future__ import annotations

from typing import Optional

import tensorplay
import tensorplay.nn.functional as F
from tensorplay import Tensor


def _l2norm(x: Tensor, dim: int = -1, eps: float = 1e-6) -> Tensor:
    return x * tensorplay.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def _recurrent_kimi_fallback(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[Tensor, Optional[Tensor]]:
    initial_dtype = query.dtype
    batch_size, seq_len, num_heads, key_dim = key.shape
    value_dim = value.shape[-1]
    query, key, value, g, beta = [x.to(tensorplay.float32) for x in (query, key, value, g, beta)]
    if use_qk_l2norm_in_kernel:
        query = _l2norm(query, dim=-1, eps=1e-6)
        key = _l2norm(key, dim=-1, eps=1e-6)
    query = query * key.shape[-1] ** -0.5

    if initial_state is None:
        state = tensorplay.zeros(
            (batch_size, num_heads, key_dim, value_dim),
            dtype=value.dtype,
            device=value.device,
        )
    else:
        state = initial_state.to(value.dtype)

    outputs = []
    for i in range(seq_len):
        state = state * g[:, i].exp()[..., None]
        kv_mem = (state * key[:, i][..., None]).sum(dim=-2)
        delta = (value[:, i] - kv_mem) * beta[:, i][..., None]
        state = state + key[:, i].unsqueeze(-1) * delta.unsqueeze(-2)
        outputs.append((state * query[:, i].unsqueeze(-1)).sum(dim=-2).unsqueeze(1))

    output = tensorplay.cat(outputs, dim=1).to(initial_dtype)
    return output, state if output_final_state else None


def _chunk_kimi_fallback(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    chunk_size: int = 64,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[Tensor, Optional[Tensor]]:
    del chunk_size
    return _recurrent_kimi_fallback(
        query,
        key,
        value,
        g,
        beta,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )


def _recurrent_gated_fallback(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[Tensor, Optional[Tensor]]:
    initial_dtype = query.dtype
    batch_size, seq_len, _, key_dim = key.shape
    num_heads, value_dim = value.shape[-2:]

    query, key, value, beta, decay = [x.transpose(1, 2).to(tensorplay.float32) for x in (query, key, value, beta, g)]
    if use_qk_l2norm_in_kernel:
        query = _l2norm(query, dim=-1, eps=1e-6)
        key = _l2norm(key, dim=-1, eps=1e-6)
    query = query * key.shape[-1] ** -0.5

    if initial_state is None:
        state = tensorplay.zeros(
            (batch_size, num_heads, key_dim, value_dim),
            dtype=value.dtype,
            device=value.device,
        )
    else:
        state = initial_state.to(value.dtype)

    outputs = []
    for i in range(seq_len):
        q_t, k_t, v_t = query[:, :, i], key[:, :, i], value[:, :, i]
        state = state * decay[:, :, i].exp()[..., None, None]
        kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta[:, :, i].unsqueeze(-1)
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        outputs.append((state * q_t.unsqueeze(-1)).sum(dim=-2).unsqueeze(-2))

    output = tensorplay.cat(outputs, dim=-2).transpose(1, 2).to(initial_dtype)
    return output, state if output_final_state else None


def _chunk_gated_fallback(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    chunk_size: int = 64,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[Tensor, Optional[Tensor]]:
    del chunk_size
    return _recurrent_gated_fallback(
        query,
        key,
        value,
        g,
        beta,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )


chunk_gated_delta_rule = getattr(F, "chunk_gated_delta_rule", None)
recurrent_gated_delta_rule = getattr(F, "recurrent_gated_delta_rule", None)
chunk_kimi_delta_rule = getattr(F, "chunk_kimi_delta_rule", None)
recurrent_kimi_delta_rule = getattr(F, "recurrent_kimi_delta_rule", None)

if (
    chunk_gated_delta_rule is None
    or recurrent_gated_delta_rule is None
    or chunk_kimi_delta_rule is None
    or recurrent_kimi_delta_rule is None
):
    try:
        from tensorplay.nn import _gdn_functional as _native_gdn

        chunk_gated_delta_rule = chunk_gated_delta_rule or getattr(_native_gdn, "chunk_gated_delta_rule", None)
        recurrent_gated_delta_rule = recurrent_gated_delta_rule or getattr(
            _native_gdn, "recurrent_gated_delta_rule", None
        )
        chunk_kimi_delta_rule = chunk_kimi_delta_rule or getattr(_native_gdn, "chunk_kimi_delta_rule", None)
        recurrent_kimi_delta_rule = recurrent_kimi_delta_rule or getattr(_native_gdn, "recurrent_kimi_delta_rule", None)
    except (ImportError, AttributeError):
        pass

chunk_gated_delta_rule = chunk_gated_delta_rule or _chunk_gated_fallback
recurrent_gated_delta_rule = recurrent_gated_delta_rule or _recurrent_gated_fallback
chunk_kimi_delta_rule = chunk_kimi_delta_rule or _chunk_kimi_fallback
recurrent_kimi_delta_rule = recurrent_kimi_delta_rule or _recurrent_kimi_fallback
