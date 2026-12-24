# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Single-rank checks for the context-parallel attention entry point."""

import pytest
import tensorplay as tp
import tensorplay.nn.functional as F

try:
    from tensorplay.nn.parallel import context_parallel_attention, local_sequence_bounds
    from tensorplay.nn.parallel.context_parallel import _causal_prefix_mask
except ImportError as exc:
    pytest.skip(f"context_parallel not available in tensorplay: {exc}", allow_module_level=True)


def test_one_rank_matches_plain_causal_attention() -> None:
    tp.manual_seed(3)
    query = tp.randn(2, 3, 5, 4)
    key = tp.randn(2, 3, 5, 4)
    value = tp.randn(2, 3, 5, 4)

    expected = F.scaled_dot_product_attention(query, key, value, is_causal=True)
    actual = context_parallel_attention(query, key, value, group=None, is_causal=True)

    assert tp.allclose(actual, expected, atol=1e-6)


def test_non_causal_one_rank_matches_plain_attention() -> None:
    tp.manual_seed(4)
    query = tp.randn(1, 2, 4, 3)
    key = tp.randn(1, 2, 4, 3)
    value = tp.randn(1, 2, 4, 3)

    expected = F.scaled_dot_product_attention(query, key, value)
    actual = context_parallel_attention(query, key, value, group=None, is_causal=False)

    assert tp.allclose(actual, expected, atol=1e-6)


def test_offset_causal_mask_matches_reference() -> None:
    tp.manual_seed(5)
    hidden, local, offset = 3, 4, 4
    prefix = offset + local
    query = tp.randn(1, 1, local, hidden)
    key = tp.randn(1, 1, prefix, hidden)
    value = tp.randn(1, 1, prefix, hidden)

    mask = _causal_prefix_mask(offset, local, prefix, query.device)
    actual = F.scaled_dot_product_attention(query, key, value, attn_mask=mask, is_causal=False)

    scale = 1.0 / (hidden**0.5)
    scores = (query @ key.transpose(-1, -2)) * scale
    scores = scores.masked_fill(~mask, float("-inf"))
    expected = F.softmax(scores, dim=-1) @ value

    assert tp.allclose(actual, expected, atol=1e-6)


def test_local_sequence_bounds_without_a_group() -> None:
    assert local_sequence_bounds(None, 8) == (0, 8)
