# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Multi-Token Prediction (MTP) autograd head and checkpoint loader for megaTrain.

Matches the checkpoint layouts and forward math of ``MegaInfer`` serving
(``ManifestMultiTokenPredictor``) without importing any serving runtime,
manifest, or kernel modules:

* Qwen3 / Qwen3.5 / Qwen4 standard MTP layout:
  ``mtp.{pre_fc_norm_embedding, pre_fc_norm_hidden, fc, norm, layers.0.*}``
  (inline in main shards, ``model.mtp.*``, or unprefixed in ``mtp.safetensors``).
* DeepSeek-V3 / R1 / Kimi-K2 / GLM-4.5 / MiMo inline MTP layout:
  ``model.layers.{N + k - 1}.{enorm, hnorm, eh_proj, shared_head.norm, self_attn.*, mlp.*}``.
* EAGLE-2 external / sidecar layout:
  ``fc.weight``, ``midlayer.{input_layernorm, self_attn.*, post_attention_layernorm, mlp.*}``,
  ``norm.weight``, and optional dedicated ``lm_head.weight`` + ``d2t`` mapping.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F

__all__ = [
    "MTPAttention",
    "MTPConfigError",
    "MTPDecoderLayer",
    "MTPMLP",
    "MTPOutput",
    "MultiTokenPredictionHead",
    "load_mtp_weights",
]


class MTPConfigError(ValueError):
    """Raised when an MTP head configuration or checkpoint is invalid."""


@dataclass(frozen=True, slots=True)
class MTPOutput:
    """Combined main-trunk and multi-token-prediction forward outputs.

    Attributes:
        main: Either ``[B, T, V]`` main-trunk logits (``is_hidden=False``) or
            ``[B, T, H]`` pre-head hidden states (``is_hidden=True`` for fused
            :func:`~megatrain.losses.sft_loss_with_head` readout).
        mtp_hidden: Tuple of ``K`` normalized MTP hidden tensors, where entry
            ``k - 1`` (for depth ``k = 1..K``) has shape ``[B, max(0, T - k), H]``
            and position ``t`` predicts ``input_ids[:, t + 1 + k]``.
        mtp_logits: Optional pre-projected MTP logits ``([B, T - k, V_k], ...)``
            when ``is_hidden=False`` or a dedicated ``draft_lm_head`` is active.
        is_hidden: Whether ``main`` holds pre-head hidden states instead of logits.
    """

    main: tp.Tensor
    mtp_hidden: tuple[tp.Tensor, ...] = ()
    mtp_logits: tuple[tp.Tensor, ...] | None = None
    is_hidden: bool = False


class _OffsetRMSNorm(nn.Module):
    """RMSNorm whose stored weight is an offset from 1 (Qwen3.5 / Qwen4 style)."""

    def __init__(self, width: int, eps: float, *, device: Any = None, dtype: Any = None) -> None:
        super().__init__()
        self.width = width
        self.eps = eps
        self.weight = nn.Parameter(tp.zeros(width, device=device, dtype=dtype))

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        return F.rms_norm(x, (self.width,), self.weight + 1.0, self.eps)


def _make_mtp_rms_norm(
    width: int,
    eps: float,
    *,
    offset: bool = False,
    device: Any = None,
    dtype: Any = None,
) -> nn.Module:
    if offset:
        return _OffsetRMSNorm(width, eps, device=device, dtype=dtype)
    return nn.RMSNorm(width, eps=eps, device=device, dtype=dtype)


def _rotate_half(x: tp.Tensor) -> tp.Tensor:
    first, second = x.chunk(2, dim=-1)
    return tp.cat((-second, first), dim=-1)


def _apply_partial_rope(
    x: tp.Tensor,
    positions: tp.Tensor,
    rotary_dim: int,
    theta: float,
) -> tp.Tensor:
    if rotary_dim <= 0:
        return x
    exponent = tp.arange(0, rotary_dim, 2, dtype=tp.float32, device=x.device) / rotary_dim
    inverse = 1.0 / (theta**exponent)
    angles = positions.reshape(-1, 1).float() * inverse.reshape(1, -1)
    half_cos = tp.cos(angles).to(x.dtype)
    half_sin = tp.sin(angles).to(x.dtype)
    cos = tp.cat((half_cos, half_cos), dim=-1).reshape(1, 1, int(positions.shape[0]), -1)
    sin = tp.cat((half_sin, half_sin), dim=-1).reshape(1, 1, int(positions.shape[0]), -1)
    rotary, passthrough = x[..., :rotary_dim], x[..., rotary_dim:]
    rotated = rotary * cos + _rotate_half(rotary) * sin
    return tp.cat((rotated, passthrough), dim=-1)


_MTP_CAUSAL_MASKS: dict[tuple[int, str, str], tp.Tensor] = {}


def _mtp_causal_mask(length: int, dtype: Any, device: Any) -> tp.Tensor:
    key = (length, str(dtype), str(device))
    mask = _MTP_CAUSAL_MASKS.get(key)
    if mask is None:
        rows = [[0.0 if j <= i else -1e4 for j in range(length)] for i in range(length)]
        mask = tp.tensor(rows, dtype=dtype, device=device)
        _MTP_CAUSAL_MASKS[key] = mask
    return mask


class MTPAttention(nn.Module):
    """Causal grouped-query self-attention block inside an MTP head."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        *,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 10_000.0,
        partial_rotary_factor: float = 1.0,
        qk_norm: bool = False,
        qkv_bias: bool = False,
        o_proj_bias: bool = False,
        offset_rms_norm: bool = False,
        attention_multiplier: float = 0.0,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        super().__init__()
        if num_attention_heads <= 0 or num_key_value_heads <= 0 or head_dim <= 0:
            raise MTPConfigError("MTP attention geometry must be positive")
        if num_attention_heads % num_key_value_heads != 0:
            raise MTPConfigError("num_attention_heads must be divisible by num_key_value_heads")
        rotary_dim = int(head_dim * partial_rotary_factor)
        if rotary_dim < 0 or rotary_dim % 2 != 0:
            raise MTPConfigError("MTP rotary_dim must be a non-negative even integer")

        self.hidden_size = hidden_size
        self.num_heads = num_attention_heads
        self.num_kv_heads = num_key_value_heads
        self.head_dim = head_dim
        self.rotary_dim = rotary_dim
        self.rope_theta = rope_theta
        self.attention_multiplier = attention_multiplier

        self.q_proj = nn.Linear(
            hidden_size,
            num_attention_heads * head_dim,
            bias=qkv_bias,
            device=device,
            dtype=dtype,
        )
        self.k_proj = nn.Linear(
            hidden_size,
            num_key_value_heads * head_dim,
            bias=qkv_bias,
            device=device,
            dtype=dtype,
        )
        self.v_proj = nn.Linear(
            hidden_size,
            num_key_value_heads * head_dim,
            bias=qkv_bias,
            device=device,
            dtype=dtype,
        )
        self.o_proj = nn.Linear(
            num_attention_heads * head_dim,
            hidden_size,
            bias=o_proj_bias,
            device=device,
            dtype=dtype,
        )
        if qk_norm:
            self.q_norm: nn.Module | None = _make_mtp_rms_norm(
                head_dim, rms_norm_eps, offset=offset_rms_norm, device=device, dtype=dtype
            )
            self.k_norm: nn.Module | None = _make_mtp_rms_norm(
                head_dim, rms_norm_eps, offset=offset_rms_norm, device=device, dtype=dtype
            )
        else:
            self.q_norm = None
            self.k_norm = None

    def forward(
        self,
        hidden: tp.Tensor,
        *,
        attention_mask: tp.Tensor | None = None,
        rotary: Any = None,
    ) -> tp.Tensor:
        batch, length, _ = hidden.shape
        q = self.q_proj(hidden).reshape(batch, length, self.num_heads, self.head_dim)
        k = self.k_proj(hidden).reshape(batch, length, self.num_kv_heads, self.head_dim)
        v = (
            self.v_proj(hidden)
            .reshape(batch, length, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)

        if rotary is not None:
            pos_ids = tp.broadcast_to(
                tp.arange(0, length, dtype=tp.long, device=hidden.device).reshape(1, -1),
                (batch, length),
            )
            q = rotary.apply(q, pos_ids)
            k = rotary.apply(k, pos_ids)
        else:
            positions = tp.arange(0, length, dtype=tp.long, device=hidden.device)
            q = _apply_partial_rope(q, positions, self.rotary_dim, self.rope_theta)
            k = _apply_partial_rope(k, positions, self.rotary_dim, self.rope_theta)

        sdpa_kwargs: dict[str, Any] = {"enable_gqa": self.num_heads > self.num_kv_heads}
        if self.attention_multiplier:
            sdpa_kwargs["scale"] = self.attention_multiplier
        if attention_mask is not None:
            causal = _mtp_causal_mask(length, hidden.dtype, hidden.device)
            padding = (1.0 - attention_mask.to(hidden.dtype)) * -1e4
            mask = causal.reshape(1, 1, length, length) + padding.reshape(batch, 1, 1, length)
            attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, **sdpa_kwargs)
        else:
            attended = F.scaled_dot_product_attention(q, k, v, is_causal=True, **sdpa_kwargs)
        return self.o_proj(attended.transpose(1, 2).reshape(batch, length, -1))


class MTPMLP(nn.Module):
    """SwiGLU feed-forward block inside an MTP decoder layer."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        super().__init__()
        if intermediate_size <= 0:
            raise MTPConfigError("MTP intermediate_size must be positive")
        self.gate_proj = nn.Linear(
            hidden_size, intermediate_size, bias=False, device=device, dtype=dtype
        )
        self.up_proj = nn.Linear(
            hidden_size, intermediate_size, bias=False, device=device, dtype=dtype
        )
        self.down_proj = nn.Linear(
            intermediate_size, hidden_size, bias=False, device=device, dtype=dtype
        )

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MTPDecoderLayer(nn.Module):
    """One causal Transformer decoder block used by an MTP prediction stage."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        *,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 10_000.0,
        partial_rotary_factor: float = 1.0,
        qk_norm: bool = False,
        qkv_bias: bool = False,
        o_proj_bias: bool = False,
        offset_rms_norm: bool = False,
        attention_multiplier: float = 0.0,
        residual_multiplier: float = 1.0,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        super().__init__()
        self.residual_multiplier = residual_multiplier
        self.input_layernorm = _make_mtp_rms_norm(
            hidden_size, rms_norm_eps, offset=offset_rms_norm, device=device, dtype=dtype
        )
        self.self_attn = MTPAttention(
            hidden_size,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps=rms_norm_eps,
            rope_theta=rope_theta,
            partial_rotary_factor=partial_rotary_factor,
            qk_norm=qk_norm,
            qkv_bias=qkv_bias,
            o_proj_bias=o_proj_bias,
            offset_rms_norm=offset_rms_norm,
            attention_multiplier=attention_multiplier,
            device=device,
            dtype=dtype,
        )
        self.post_attention_layernorm = _make_mtp_rms_norm(
            hidden_size, rms_norm_eps, offset=offset_rms_norm, device=device, dtype=dtype
        )
        self.mlp = MTPMLP(hidden_size, intermediate_size, device=device, dtype=dtype)

    def forward(
        self,
        hidden: tp.Tensor,
        *,
        attention_mask: tp.Tensor | None = None,
        rotary: Any = None,
    ) -> tp.Tensor:
        residual = hidden
        attn_out = self.self_attn(
            self.input_layernorm(hidden),
            attention_mask=attention_mask,
            rotary=rotary,
        )
        hidden = residual + attn_out * self.residual_multiplier
        residual = hidden
        mlp_out = self.mlp(self.post_attention_layernorm(hidden))
        return residual + mlp_out * self.residual_multiplier


class _MTPDepthStage(nn.Module):
    """Additional MTP prediction stage for depths ``k >= 2``."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        *,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 10_000.0,
        partial_rotary_factor: float = 1.0,
        qk_norm: bool = False,
        qkv_bias: bool = False,
        o_proj_bias: bool = False,
        offset_rms_norm: bool = False,
        has_pre_fc_norms: bool = True,
        attention_multiplier: float = 0.0,
        residual_multiplier: float = 1.0,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        super().__init__()
        self.pre_fc_norm_embedding: nn.Module | None = (
            _make_mtp_rms_norm(
                hidden_size, rms_norm_eps, offset=offset_rms_norm, device=device, dtype=dtype
            )
            if has_pre_fc_norms
            else None
        )
        self.pre_fc_norm_hidden: nn.Module | None = (
            _make_mtp_rms_norm(
                hidden_size, rms_norm_eps, offset=offset_rms_norm, device=device, dtype=dtype
            )
            if has_pre_fc_norms
            else None
        )
        self.fc = nn.Linear(2 * hidden_size, hidden_size, bias=False, device=device, dtype=dtype)
        self.layers = nn.ModuleList(
            [
                MTPDecoderLayer(
                    hidden_size,
                    intermediate_size,
                    num_attention_heads,
                    num_key_value_heads,
                    head_dim,
                    rms_norm_eps=rms_norm_eps,
                    rope_theta=rope_theta,
                    partial_rotary_factor=partial_rotary_factor,
                    qk_norm=qk_norm,
                    qkv_bias=qkv_bias,
                    o_proj_bias=o_proj_bias,
                    offset_rms_norm=offset_rms_norm,
                    attention_multiplier=attention_multiplier,
                    residual_multiplier=residual_multiplier,
                    device=device,
                    dtype=dtype,
                )
            ]
        )
        self.norm = _make_mtp_rms_norm(
            hidden_size, rms_norm_eps, offset=offset_rms_norm, device=device, dtype=dtype
        )

    def forward_stage(
        self,
        emb: tp.Tensor,
        prev_hidden: tp.Tensor,
        *,
        attention_mask: tp.Tensor | None = None,
        rotary: Any = None,
    ) -> tp.Tensor:
        emb_n = self.pre_fc_norm_embedding(emb) if self.pre_fc_norm_embedding is not None else emb
        hid_n = (
            self.pre_fc_norm_hidden(prev_hidden)
            if self.pre_fc_norm_hidden is not None
            else prev_hidden
        )
        fused = self.fc(tp.cat((emb_n, hid_n), dim=-1))
        decoded = self.layers[0](fused, attention_mask=attention_mask, rotary=rotary)
        return self.norm(decoded)


class MultiTokenPredictionHead(nn.Module):
    """Differentiable Multi-Token Prediction (MTP) head for ``k = 1..num_mtp_heads``.

    Depth 1 exposes the exact standard Qwen / Qwen4 parameter tree
    ``pre_fc_norm_embedding``, ``pre_fc_norm_hidden``, ``fc``, ``layers.0.*``,
    and ``norm`` directly on the module so ``state_dict()`` matches ``mtp.*``
    checkpoints 1-to-1. Additional depths ``k = 2..num_mtp_heads`` live in
    ``extra_stages[k - 2]`` with identical per-stage structure.

    At depth ``k`` (``1 <= k <= num_mtp_heads``), position ``t`` fuses
    ``norm(embed(input_ids[:, t + k]))`` and ``norm(prev_hidden[:, t])`` through
    ``fc`` (in ``[emb, hidden]`` order matching ``MegaInfer`` serving), runs one
    causal MTP decoder layer, and applies final ``norm`` to predict
    ``input_ids[:, t + 1 + k]``.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        *,
        num_mtp_heads: int = 1,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 10_000.0,
        partial_rotary_factor: float = 1.0,
        qk_norm: bool = False,
        qkv_bias: bool = False,
        o_proj_bias: bool = False,
        offset_rms_norm: bool = False,
        has_pre_fc_norms: bool = True,
        embedding_multiplier: float = 1.0,
        attention_multiplier: float = 0.0,
        residual_multiplier: float = 1.0,
        logit_scale: float = 1.0,
        draft_vocab_size: int | None = None,
        has_d2t: bool = False,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        super().__init__()
        if num_mtp_heads < 1:
            raise MTPConfigError("num_mtp_heads must be >= 1")
        if hidden_size <= 0:
            raise MTPConfigError("hidden_size must be positive")
        if draft_vocab_size is not None and draft_vocab_size <= 0:
            raise MTPConfigError("draft_vocab_size must be positive when set")

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.num_mtp_heads = num_mtp_heads
        self.rms_norm_eps = rms_norm_eps
        self.offset_rms_norm = offset_rms_norm
        self.has_pre_fc_norms = has_pre_fc_norms
        self.embedding_multiplier = embedding_multiplier
        self.logit_scale = logit_scale
        self.draft_vocab_size = draft_vocab_size

        self.pre_fc_norm_embedding: nn.Module | None = (
            _make_mtp_rms_norm(
                hidden_size, rms_norm_eps, offset=offset_rms_norm, device=device, dtype=dtype
            )
            if has_pre_fc_norms
            else None
        )
        self.pre_fc_norm_hidden: nn.Module | None = (
            _make_mtp_rms_norm(
                hidden_size, rms_norm_eps, offset=offset_rms_norm, device=device, dtype=dtype
            )
            if has_pre_fc_norms
            else None
        )
        self.fc = nn.Linear(2 * hidden_size, hidden_size, bias=False, device=device, dtype=dtype)
        self.layers = nn.ModuleList(
            [
                MTPDecoderLayer(
                    hidden_size,
                    intermediate_size,
                    num_attention_heads,
                    num_key_value_heads,
                    head_dim,
                    rms_norm_eps=rms_norm_eps,
                    rope_theta=rope_theta,
                    partial_rotary_factor=partial_rotary_factor,
                    qk_norm=qk_norm,
                    qkv_bias=qkv_bias,
                    o_proj_bias=o_proj_bias,
                    offset_rms_norm=offset_rms_norm,
                    attention_multiplier=attention_multiplier,
                    residual_multiplier=residual_multiplier,
                    device=device,
                    dtype=dtype,
                )
            ]
        )
        self.norm = _make_mtp_rms_norm(
            hidden_size, rms_norm_eps, offset=offset_rms_norm, device=device, dtype=dtype
        )
        if num_mtp_heads > 1:
            self.extra_stages: nn.ModuleList | None = nn.ModuleList(
                [
                    _MTPDepthStage(
                        hidden_size,
                        intermediate_size,
                        num_attention_heads,
                        num_key_value_heads,
                        head_dim,
                        rms_norm_eps=rms_norm_eps,
                        rope_theta=rope_theta,
                        partial_rotary_factor=partial_rotary_factor,
                        qk_norm=qk_norm,
                        qkv_bias=qkv_bias,
                        o_proj_bias=o_proj_bias,
                        offset_rms_norm=offset_rms_norm,
                        has_pre_fc_norms=has_pre_fc_norms,
                        attention_multiplier=attention_multiplier,
                        residual_multiplier=residual_multiplier,
                        device=device,
                        dtype=dtype,
                    )
                    for _ in range(num_mtp_heads - 1)
                ]
            )
        else:
            self.extra_stages = None

        if draft_vocab_size is not None:
            self.lm_head: nn.Linear | None = nn.Linear(
                hidden_size, draft_vocab_size, bias=False, device=device, dtype=dtype
            )
        else:
            self.lm_head = None

        if has_d2t and draft_vocab_size is not None:
            self.register_buffer(
                "d2t_target_ids",
                tp.arange(draft_vocab_size, dtype=tp.long, device=device),
                persistent=True,
            )
        else:
            self.register_buffer("d2t_target_ids", None, persistent=False)

    @property
    def draft_lm_head(self) -> nn.Linear | None:
        """Dedicated MTP readout head when present, ``None`` when sharing trunk head."""
        return self.lm_head

    def _stage_modules(self, depth_index: int) -> Any:
        if depth_index == 0:
            return self
        assert self.extra_stages is not None
        return self.extra_stages[depth_index - 1]

    def _embed_step_tokens(
        self,
        token_ids: tp.Tensor,
        embed_tokens: nn.Module | tp.Tensor | Callable[[tp.Tensor], tp.Tensor],
    ) -> tp.Tensor:
        if isinstance(embed_tokens, tp.Tensor):
            emb = F.embedding(token_ids, embed_tokens)
        else:
            emb = embed_tokens(token_ids)
        if self.embedding_multiplier != 1.0:
            emb = emb * self.embedding_multiplier
        return emb

    def forward_single_stage(
        self,
        step_token_ids: tp.Tensor,
        step_hidden: tp.Tensor,
        *,
        embed_tokens: nn.Module | tp.Tensor | Callable[[tp.Tensor], tp.Tensor],
        depth_index: int = 0,
        attention_mask: tp.Tensor | None = None,
        rotary: Any = None,
    ) -> tp.Tensor:
        """Run one MTP depth stage on aligned ``[B, S]`` tokens and ``[B, S, H]`` states."""
        if int(step_token_ids.shape[1]) == 0:
            return step_hidden[:, :0, :]
        emb = self._embed_step_tokens(step_token_ids, embed_tokens)
        stage = self._stage_modules(depth_index)
        if stage is self:
            emb_n = (
                self.pre_fc_norm_embedding(emb) if self.pre_fc_norm_embedding is not None else emb
            )
            hid_n = (
                self.pre_fc_norm_hidden(step_hidden)
                if self.pre_fc_norm_hidden is not None
                else step_hidden
            )
            fused = self.fc(tp.cat((emb_n, hid_n), dim=-1))
            decoded = self.layers[0](fused, attention_mask=attention_mask, rotary=rotary)
            return self.norm(decoded)
        return stage.forward_stage(emb, step_hidden, attention_mask=attention_mask, rotary=rotary)

    def forward(
        self,
        input_ids: tp.Tensor,
        main_hidden: tp.Tensor,
        *,
        embed_tokens: nn.Module | tp.Tensor | Callable[[tp.Tensor], tp.Tensor],
        attention_mask: tp.Tensor | None = None,
        rotary: Any = None,
    ) -> tuple[tp.Tensor, ...]:
        """Compute normalized MTP hidden states for depths ``k = 1..num_mtp_heads``.

        Args:
            input_ids: ``[B, T]`` token IDs fed to the main trunk.
            main_hidden: ``[B, T, H]`` final pre-head hidden states from the trunk.
            embed_tokens: Embedding module or weight tensor shared with the trunk.
            attention_mask: Optional ``[B, T]`` mask (1 = valid token, 0 = padding).
            rotary: Optional :class:`~megainfer.contracts.rotary.RotaryCache`.

        Returns:
            Tuple of ``num_mtp_heads`` tensors where entry ``k - 1`` has shape
            ``[B, max(0, T - k), H]``. Position ``t`` of entry ``k - 1`` predicts
            ``input_ids[:, t + 1 + k]``.
        """
        seq_len = int(input_ids.shape[1])
        prev_hidden = main_hidden
        outputs: list[tp.Tensor] = []
        for depth_idx in range(self.num_mtp_heads):
            k = depth_idx + 1
            if seq_len <= k or int(prev_hidden.shape[1]) <= 1:
                outputs.append(prev_hidden[:, :0, :])
                prev_hidden = outputs[-1]
                continue
            step_ids = input_ids[:, k:]
            step_hidden = prev_hidden[:, :-1, :]
            step_mask: tp.Tensor | None = None
            if attention_mask is not None:
                valid = attention_mask[:, :-k].ne(0)
                for offset in range(1, k + 1):
                    end = seq_len - k + offset
                    valid = valid.logical_and(attention_mask[:, offset:end].ne(0))
                step_mask = valid.to(main_hidden.dtype)
            out_k = self.forward_single_stage(
                step_ids,
                step_hidden,
                embed_tokens=embed_tokens,
                depth_index=depth_idx,
                attention_mask=step_mask,
                rotary=rotary,
            )
            outputs.append(out_k)
            prev_hidden = out_k
        return tuple(outputs)

    def compute_logits(
        self,
        mtp_hidden: tp.Tensor,
        head_weight: tp.Tensor | None = None,
        head_bias: tp.Tensor | None = None,
    ) -> tp.Tensor:
        """Project one MTP hidden tensor to vocabulary logits."""
        if self.lm_head is not None:
            draft_logits = self.lm_head(mtp_hidden)
            d2t = getattr(self, "d2t_target_ids", None)
            if d2t is not None and head_weight is not None:
                target_vocab = int(head_weight.shape[0])
                flat = draft_logits.reshape(-1, int(draft_logits.shape[-1]))
                full = tp.full(
                    (int(flat.shape[0]), target_vocab),
                    -1e4,
                    dtype=draft_logits.dtype,
                    device=draft_logits.device,
                )
                full = full.index_copy(-1, d2t, flat)
                logits = full.reshape(*mtp_hidden.shape[:-1], target_vocab)
            else:
                logits = draft_logits
        else:
            if head_weight is None:
                raise MTPConfigError(
                    "head_weight is required when MultiTokenPredictionHead has no draft_lm_head"
                )
            logits = F.linear(mtp_hidden, head_weight, head_bias)
        if self.logit_scale != 1.0:
            logits = logits * self.logit_scale
        return logits

    @classmethod
    def from_checkpoint(
        cls,
        package_root: str | Path,
        *,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        num_main_layers: int = 0,
        num_mtp_heads: int = 1,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 10_000.0,
        partial_rotary_factor: float = 1.0,
        offset_rms_norm: bool = False,
        embedding_multiplier: float = 1.0,
        attention_multiplier: float = 0.0,
        residual_multiplier: float = 1.0,
        logit_scale: float = 1.0,
        weight_prefix: str = "model.",
        mtp_model_path: str | Path | None = None,
        device: Any = "cpu",
        dtype: Any = tp.float32,
    ) -> tuple[MultiTokenPredictionHead, dict[str, int]]:
        """Discover MTP geometry from ``mtp.safetensors`` or main shards and load weights."""
        root = Path(package_root)
        source, prefix, layer_prefix = _discover_mtp_layout(
            root,
            num_main_layers=num_main_layers,
            weight_prefix=weight_prefix,
            mtp_model_path=mtp_model_path,
        )
        tensors = _load_safetensors_dict(source)
        down_key = f"{layer_prefix}mlp.down_proj.weight"
        if down_key not in tensors:
            raise MTPConfigError(f"MTP checkpoint missing {down_key!r}")
        inter_size = int(tensors[down_key].shape[1])
        has_qk_norm = (
            f"{layer_prefix}self_attn.q_norm.weight" in tensors
            and f"{layer_prefix}self_attn.k_norm.weight" in tensors
        )
        has_qkv_bias = (
            f"{layer_prefix}self_attn.qkv_proj.bias" in tensors
            or f"{layer_prefix}self_attn.q_proj.bias" in tensors
        )
        has_o_bias = f"{layer_prefix}self_attn.o_proj.bias" in tensors
        has_pre_fc_norms = (
            f"{prefix}pre_fc_norm_embedding.weight" in tensors or f"{prefix}enorm.weight" in tensors
        ) and (
            f"{prefix}pre_fc_norm_hidden.weight" in tensors or f"{prefix}hnorm.weight" in tensors
        )
        lm_head_t = tensors.get(f"{prefix}lm_head.weight")
        draft_vocab_size = int(lm_head_t.shape[0]) if lm_head_t is not None else None
        has_d2t = f"{prefix}d2t" in tensors

        head = cls(
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            num_mtp_heads=num_mtp_heads,
            rms_norm_eps=rms_norm_eps,
            rope_theta=rope_theta,
            partial_rotary_factor=partial_rotary_factor,
            qk_norm=has_qk_norm,
            qkv_bias=has_qkv_bias,
            o_proj_bias=has_o_bias,
            offset_rms_norm=offset_rms_norm,
            has_pre_fc_norms=has_pre_fc_norms,
            embedding_multiplier=embedding_multiplier,
            attention_multiplier=attention_multiplier,
            residual_multiplier=residual_multiplier,
            logit_scale=logit_scale,
            draft_vocab_size=draft_vocab_size,
            has_d2t=has_d2t,
            device=device,
            dtype=dtype,
        )
        report = load_mtp_weights(
            head,
            tensors,
            num_main_layers=num_main_layers,
            weight_prefix=weight_prefix,
        )
        return head, report


def _read_single_safetensors_shapes(shard: Path) -> dict[str, tuple[int, ...]]:
    with shard.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) < 8:
            return {}
        (header_len,) = struct.unpack("<Q", raw_len)
        header = json.loads(fh.read(header_len).decode("utf-8"))
    return {
        str(k): tuple(int(d) for d in v["shape"])
        for k, v in header.items()
        if k != "__metadata__" and isinstance(v, dict) and isinstance(v.get("shape"), list)
    }


def _read_source_shapes(source: Path) -> dict[str, tuple[int, ...]]:
    if source.is_file():
        return _read_single_safetensors_shapes(source)
    shapes: dict[str, tuple[int, ...]] = {}
    for shard in sorted(source.glob("*.safetensors")):
        if shard.name.startswith("adapter_"):
            continue
        shapes.update(_read_single_safetensors_shapes(shard))
    return shapes


def _candidate_prefixes(num_main_layers: int, weight_prefix: str) -> tuple[str, ...]:
    wp = weight_prefix or "model."
    prefixes: list[str] = ["mtp.", "model.mtp.", f"{wp}mtp."]
    if num_main_layers > 0:
        prefixes.extend(
            [
                f"{wp}layers.{num_main_layers}.",
                f"model.layers.{num_main_layers}.",
                f"model.language_model.layers.{num_main_layers}.",
                f"layers.{num_main_layers}.",
            ]
        )
    prefixes.append("")
    deduped: list[str] = []
    for p in prefixes:
        if p not in deduped:
            deduped.append(p)
    return tuple(deduped)


def _resolve_layer_prefix(keys: Mapping[str, Any], prefix: str, stage_idx: int = 0) -> str:
    if f"{prefix}layers.{stage_idx}.self_attn.o_proj.weight" in keys:
        return f"{prefix}layers.{stage_idx}."
    if stage_idx == 0 and f"{prefix}midlayer.self_attn.o_proj.weight" in keys:
        return f"{prefix}midlayer."
    return prefix


def _discover_mtp_layout(
    package_root: Path,
    *,
    num_main_layers: int = 0,
    weight_prefix: str = "model.",
    mtp_model_path: str | Path | None = None,
) -> tuple[Path, str, str]:
    candidates: list[Path] = []
    if mtp_model_path is not None:
        candidates.append(Path(mtp_model_path))
    if package_root.is_file():
        candidates.append(package_root)
    else:
        sidecar = package_root / "mtp.safetensors"
        if sidecar.is_file():
            candidates.append(sidecar)
        candidates.append(package_root)

    probes = _candidate_prefixes(num_main_layers, weight_prefix)
    for cand in candidates:
        if not cand.exists():
            continue
        shapes = _read_source_shapes(cand)
        if not shapes:
            continue
        for p in probes:
            if f"{p}fc.weight" in shapes or f"{p}eh_proj.weight" in shapes:
                lp = _resolve_layer_prefix(shapes, p, stage_idx=0)
                return cand, p, lp
    raise MTPConfigError(
        f"no compatible MTP weights found under {package_root}"
        + (f" or {mtp_model_path}" if mtp_model_path else "")
    )


def _load_safetensors_dict(source: Path) -> dict[str, tp.Tensor]:
    if source.is_file():
        shards = [source]
    else:
        shards = sorted(
            p for p in source.glob("*.safetensors") if not p.name.startswith("adapter_")
        )
    if not shards:
        raise MTPConfigError(f"no safetensors files found in {source}")
    raw: dict[str, tp.Tensor] = {}
    scales: dict[str, tp.Tensor] = {}
    for shard in shards:
        data = tp.load(str(shard), map_location="cpu", mmap=True)
        for k, v in data.items():
            if k.endswith("_scale_inv"):
                scales[k[: -len("_scale_inv")]] = v
            else:
                raw[k] = v
    out: dict[str, tp.Tensor] = {}
    for k, v in raw.items():
        if "float8" in str(v.dtype).lower():
            from megainfer.contracts.quant import dequantize_fp8_blockwise

            sc = scales.get(k)
            out[k] = dequantize_fp8_blockwise(v, sc) if sc is not None else v.float()
        else:
            out[k] = v
    return out


def load_mtp_weights(
    mtp_head: MultiTokenPredictionHead,
    source: str | Path | Mapping[str, tp.Tensor],
    *,
    num_main_layers: int = 0,
    weight_prefix: str = "model.",
    mtp_model_path: str | Path | None = None,
) -> dict[str, int]:
    """Load MTP parameters from ``mtp.safetensors``, main checkpoint shards, or a dict."""
    if isinstance(source, Mapping):
        tensors: Mapping[str, tp.Tensor] = source
        base_prefix: str | None = None
        for p in _candidate_prefixes(num_main_layers, weight_prefix):
            if f"{p}fc.weight" in tensors or f"{p}eh_proj.weight" in tensors:
                base_prefix = p
                break
        if base_prefix is None:
            # Also check multi-stage prefixes such as extra_stages.0.fc.weight.
            if "fc.weight" in tensors:
                base_prefix = ""
            else:
                raise MTPConfigError("no MTP fc.weight or eh_proj.weight found in tensor mapping")
    else:
        resolved_source, base_prefix, _ = _discover_mtp_layout(
            Path(source),
            num_main_layers=num_main_layers,
            weight_prefix=weight_prefix,
            mtp_model_path=mtp_model_path,
        )
        tensors = _load_safetensors_dict(resolved_source)

    target_param = mtp_head.fc.weight
    dev = target_param.device
    dt = target_param.dtype
    q_width = mtp_head.num_attention_heads * mtp_head.head_dim
    kv_width = mtp_head.num_key_value_heads * mtp_head.head_dim
    loaded = 0

    def _copy_param(dst: nn.Parameter, *keys: str) -> None:
        nonlocal loaded
        for key in keys:
            if key in tensors:
                src = tensors[key]
                if tuple(dst.shape) != tuple(src.shape):
                    raise MTPConfigError(
                        f"MTP shape mismatch for {key}: expected {tuple(dst.shape)}, "
                        f"got {tuple(src.shape)}"
                    )
                with tp.no_grad():
                    dst.copy_(src.to(device=dev, dtype=dt))
                loaded += 1
                return
        raise MTPConfigError(f"MTP checkpoint missing any of {keys}")

    for stage_idx in range(mtp_head.num_mtp_heads):
        stage = mtp_head._stage_modules(stage_idx)
        # Resolve stage prefix across Qwen single/multi-stage and DeepSeek layers.{N+d}.
        if stage_idx == 0:
            sp = base_prefix
            lp = _resolve_layer_prefix(tensors, sp, stage_idx=0)
        elif f"{base_prefix}extra_stages.{stage_idx - 1}.fc.weight" in tensors:
            sp = f"{base_prefix}extra_stages.{stage_idx - 1}."
            lp = f"{sp}layers.0."
        elif (
            num_main_layers > 0
            and f"{weight_prefix or 'model.'}layers.{num_main_layers + stage_idx}.eh_proj.weight"
            in tensors
        ):
            sp = f"{weight_prefix or 'model.'}layers.{num_main_layers + stage_idx}."
            lp = _resolve_layer_prefix(tensors, sp, stage_idx=0)
        elif (
            num_main_layers > 0
            and f"model.layers.{num_main_layers + stage_idx}.eh_proj.weight" in tensors
        ):
            sp = f"model.layers.{num_main_layers + stage_idx}."
            lp = _resolve_layer_prefix(tensors, sp, stage_idx=0)
        elif f"{base_prefix}layers.{stage_idx}.self_attn.o_proj.weight" in tensors:
            sp = base_prefix
            lp = f"{base_prefix}layers.{stage_idx}."
        else:
            raise MTPConfigError(f"MTP checkpoint missing weights for stage {stage_idx}")

        if stage.pre_fc_norm_embedding is not None:
            _copy_param(
                stage.pre_fc_norm_embedding.weight,
                f"{sp}pre_fc_norm_embedding.weight",
                f"{sp}enorm.weight",
            )
        if stage.pre_fc_norm_hidden is not None:
            _copy_param(
                stage.pre_fc_norm_hidden.weight,
                f"{sp}pre_fc_norm_hidden.weight",
                f"{sp}hnorm.weight",
            )
        _copy_param(stage.fc.weight, f"{sp}fc.weight", f"{sp}eh_proj.weight")

        dec: MTPDecoderLayer = stage.layers[0]
        _copy_param(dec.input_layernorm.weight, f"{lp}input_layernorm.weight")
        _copy_param(dec.post_attention_layernorm.weight, f"{lp}post_attention_layernorm.weight")
        _copy_param(dec.self_attn.o_proj.weight, f"{lp}self_attn.o_proj.weight")
        if dec.self_attn.o_proj.bias is not None:
            _copy_param(dec.self_attn.o_proj.bias, f"{lp}self_attn.o_proj.bias")

        if f"{lp}self_attn.qkv_proj.weight" in tensors:
            qkv = tensors[f"{lp}self_attn.qkv_proj.weight"]
            q_w, k_w, v_w = qkv.split((q_width, kv_width, kv_width), dim=0)
            with tp.no_grad():
                dec.self_attn.q_proj.weight.copy_(q_w.to(device=dev, dtype=dt))
                dec.self_attn.k_proj.weight.copy_(k_w.to(device=dev, dtype=dt))
                dec.self_attn.v_proj.weight.copy_(v_w.to(device=dev, dtype=dt))
            loaded += 3
        else:
            _copy_param(dec.self_attn.q_proj.weight, f"{lp}self_attn.q_proj.weight")
            _copy_param(dec.self_attn.k_proj.weight, f"{lp}self_attn.k_proj.weight")
            _copy_param(dec.self_attn.v_proj.weight, f"{lp}self_attn.v_proj.weight")

        if dec.self_attn.q_proj.bias is not None:
            assert dec.self_attn.k_proj.bias is not None and dec.self_attn.v_proj.bias is not None
            if f"{lp}self_attn.qkv_proj.bias" in tensors:
                qkv_b = tensors[f"{lp}self_attn.qkv_proj.bias"]
                q_b, k_b, v_b = qkv_b.split((q_width, kv_width, kv_width), dim=0)
                with tp.no_grad():
                    dec.self_attn.q_proj.bias.copy_(q_b.to(device=dev, dtype=dt))
                    dec.self_attn.k_proj.bias.copy_(k_b.to(device=dev, dtype=dt))
                    dec.self_attn.v_proj.bias.copy_(v_b.to(device=dev, dtype=dt))
                loaded += 3
            else:
                _copy_param(dec.self_attn.q_proj.bias, f"{lp}self_attn.q_proj.bias")
                _copy_param(dec.self_attn.k_proj.bias, f"{lp}self_attn.k_proj.bias")
                _copy_param(dec.self_attn.v_proj.bias, f"{lp}self_attn.v_proj.bias")

        if dec.self_attn.q_norm is not None and dec.self_attn.k_norm is not None:
            _copy_param(dec.self_attn.q_norm.weight, f"{lp}self_attn.q_norm.weight")
            _copy_param(dec.self_attn.k_norm.weight, f"{lp}self_attn.k_norm.weight")

        if f"{lp}mlp.gate_up_proj.weight" in tensors:
            gu = tensors[f"{lp}mlp.gate_up_proj.weight"]
            inter = mtp_head.intermediate_size
            g_w, u_w = gu.split((inter, inter), dim=0)
            with tp.no_grad():
                dec.mlp.gate_proj.weight.copy_(g_w.to(device=dev, dtype=dt))
                dec.mlp.up_proj.weight.copy_(u_w.to(device=dev, dtype=dt))
            loaded += 2
        else:
            _copy_param(dec.mlp.gate_proj.weight, f"{lp}mlp.gate_proj.weight")
            _copy_param(dec.mlp.up_proj.weight, f"{lp}mlp.up_proj.weight")
        _copy_param(dec.mlp.down_proj.weight, f"{lp}mlp.down_proj.weight")
        _copy_param(stage.norm.weight, f"{sp}norm.weight", f"{sp}shared_head.norm.weight")

    if mtp_head.lm_head is not None:
        _copy_param(mtp_head.lm_head.weight, f"{base_prefix}lm_head.weight", "lm_head.weight")
    d2t_buf = getattr(mtp_head, "d2t_target_ids", None)
    if d2t_buf is not None:
        d2t_key = f"{base_prefix}d2t" if f"{base_prefix}d2t" in tensors else "d2t"
        if d2t_key not in tensors:
            raise MTPConfigError(f"MTP checkpoint missing {d2t_key!r}")
        raw_d2t = tensors[d2t_key].to(device=dev, dtype=tp.long)
        base_ids = tp.arange(int(raw_d2t.shape[0]), dtype=tp.long, device=dev)
        with tp.no_grad():
            d2t_buf.copy_(base_ids + raw_d2t)
        loaded += 1

    return {"loaded": loaded, "stages": mtp_head.num_mtp_heads}
