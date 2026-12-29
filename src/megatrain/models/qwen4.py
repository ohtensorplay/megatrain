# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Training forward for the Qwen4 hybrid sparse decoder.

The architecture follows the published Qwen4 geometry: a stack of gated delta
net (linear attention) layers and sparse-attention layers, mixture-of-experts
feed-forward blocks with one shared expert, four gated residual streams
(hyper-connections), a learned stream contraction before the language-model
head, Per-Layer N-gram Lexical Embeddings (PLE / Engram), and Multi-Token
Prediction (MTP) auxiliary heads. Rotation is partial and applied to the
attention queries and keys.

This module owns the autograd path only. The serving runtime lives in
``MegaInfer``; expert-parallel collectives live in :mod:`megatrain.moe`;
reusable MTP blocks live in :mod:`megatrain.models.mtp`.

For single-GPU training of large checkpoints (such as ``Qwen4-35B-A3B`` whose
frozen PLE n-gram tables total ~40 GB in BF16 / ~20 GB in FP8), PLE defaults to
CPU-resident sharded storage (``ple_cpu_offload=True`` above threshold, 0 bytes
GPU VRAM) with on-the-fly cast of only the gathered ``[batch, seq, ple_dim]``
slice to the accelerator while keeping all per-layer PLE projections, norms,
and causal dilated convolutions fully differentiable on GPU.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from tensorplay.nn.modules.container import ModuleList
from tensorplay.nn.modules.linear import Linear
from tensorplay.nn.modules.module import Module

from ..moe import MoE
from .mtp import MTPOutput, MultiTokenPredictionHead, load_mtp_weights

__all__ = [
    "GatedDeltaNet",
    "GatedResidualMixer",
    "MTPOutput",
    "MultiTokenPredictionHead",
    "Qwen4ConfigError",
    "Qwen4DecoderLayer",
    "Qwen4ForCausalLM",
    "Qwen4PLEEmbedding",
    "Qwen4PerLayerLexicalEmbedding",
    "Qwen4TextConfig",
    "QwenSparseAttention",
    "chunk_gated_delta_rule",
    "compute_ple_ngram_rows",
]

_LINEAR = "linear_attention"
_FULL = "full_attention"
_PLE_AUTO_OFFLOAD_THRESHOLD_BYTES = 16 * 1024 * 1024
_PLE_STRIP_PREFIXES = (
    "model.language_model.",
    "language_model.model.",
    "model.",
)


class Qwen4ConfigError(ValueError):
    """Raised when a checkpoint declares an unsupported Qwen4 geometry."""


@dataclass(frozen=True, slots=True)
class Qwen4TextConfig:
    model_type: str
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    layer_types: tuple[str, ...]
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    max_position_embeddings: int
    rms_norm_eps: float
    hidden_act: str
    attention_bias: bool
    tie_word_embeddings: bool
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    router_aux_loss_coef: float
    output_gate_type: str
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    mamba_ssm_dtype: str
    full_attention_interval: int
    indexer_n_heads: int
    indexer_kv_heads: int
    indexer_head_dim: int
    indexer_budget: int
    indexer_compress_ratio: int
    rope_theta: float
    partial_rotary_factor: float
    hc_count: int
    hc_lowrank: int
    ple_layer_ids: tuple[int, ...]
    ple_embed_dim: int
    ple_conv_kernel_size: int
    ngram_size: int
    ngram_vocab_size_base: int
    bos_token_id: int
    eos_token_id: int
    extra: dict[str, Any] = field(default_factory=dict)
    heads_per_ngram: int = 0
    split_ngram_parts: int = 0
    mtp_num_hidden_layers: int = 0
    make_ngram_vocab_size_divisible_by: int = 0

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def block_size(self) -> int:
        return self.indexer_compress_ratio

    @property
    def block_topk(self) -> int:
        return self.indexer_budget // self.indexer_compress_ratio

    @property
    def has_moe(self) -> bool:
        return self.num_experts > 1

    @property
    def effective_heads_per_ngram(self) -> int:
        explicit = self.heads_per_ngram or int(self.extra.get("heads_per_ngram", 0) or 0)
        return explicit if explicit > 0 else 1

    @property
    def effective_split_ngram_parts(self) -> int:
        explicit = self.split_ngram_parts or int(self.extra.get("split_ngram_parts", 0) or 0)
        return explicit if explicit > 0 else 1

    @property
    def effective_mtp_layers(self) -> int:
        return self.mtp_num_hidden_layers or int(self.extra.get("mtp_num_hidden_layers", 0) or 0)

    @property
    def effective_ngram_divisible_by(self) -> int:
        return self.make_ngram_vocab_size_divisible_by or int(
            self.extra.get("make_ngram_vocab_size_divisible_by", 0) or 0
        )

    @property
    def ple_num_heads(self) -> int:
        if self.ngram_size < 2:
            return 0
        return (self.ngram_size - 1) * self.effective_heads_per_ngram

    def is_linear(self, layer_index: int) -> bool:
        return self.layer_types[layer_index] == _LINEAR

    def has_indexer(self, layer_index: int) -> bool:
        return self.layer_types[layer_index] == _FULL

    def has_lexical_embedding(self, layer_index: int) -> bool:
        return 0 <= layer_index < self.num_hidden_layers and (layer_index + 1) in self.ple_layer_ids

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Qwen4TextConfig:
        text = payload.get("text_config", payload)
        if not isinstance(text, dict):
            raise Qwen4ConfigError("text_config must be a mapping")
        model_type = str(text.get("model_type", payload.get("model_type", "")))
        if model_type not in {"qwen4_moe_text", "qwen4_text"}:
            raise Qwen4ConfigError(
                f"unsupported model_type {model_type!r}; expected a Qwen4 text decoder"
            )
        layers = tuple(str(x) for x in text["layer_types"])
        num_layers = int(text["num_hidden_layers"])
        if len(layers) != num_layers:
            raise Qwen4ConfigError(
                f"layer_types has {len(layers)} entries but num_hidden_layers is {num_layers}"
            )
        unknown = set(layers) - {_LINEAR, _FULL}
        if unknown:
            raise Qwen4ConfigError(f"unsupported layer types {sorted(unknown)}")
        rope = text.get("rope_parameters", {})
        if not isinstance(rope, dict):
            raise Qwen4ConfigError("rope_parameters must be a mapping")

        def number(mapping: dict[str, Any], key: str, default: Any = None) -> Any:
            value = mapping.get(key, default)
            if value is None:
                raise Qwen4ConfigError(f"checkpoint is missing {key!r}")
            return value

        config = cls(
            model_type=model_type,
            vocab_size=int(number(text, "vocab_size")),
            hidden_size=int(number(text, "hidden_size")),
            num_hidden_layers=num_layers,
            layer_types=layers,
            num_attention_heads=int(number(text, "num_attention_heads")),
            num_key_value_heads=int(number(text, "num_key_value_heads")),
            head_dim=int(number(text, "head_dim")),
            max_position_embeddings=int(number(text, "max_position_embeddings")),
            rms_norm_eps=float(number(text, "rms_norm_eps")),
            hidden_act=str(number(text, "hidden_act")),
            attention_bias=bool(text.get("attention_bias", False)),
            tie_word_embeddings=bool(text.get("tie_word_embeddings", False)),
            num_experts=int(text.get("num_experts", 0)),
            num_experts_per_tok=int(text.get("num_experts_per_tok", 0)),
            moe_intermediate_size=int(text.get("moe_intermediate_size", 0)),
            shared_expert_intermediate_size=int(text.get("shared_expert_intermediate_size", 0)),
            router_aux_loss_coef=float(text.get("router_aux_loss_coef", 0.0)),
            output_gate_type=str(text.get("output_gate_type", "sigmoid")),
            linear_num_key_heads=int(number(text, "linear_num_key_heads")),
            linear_num_value_heads=int(number(text, "linear_num_value_heads")),
            linear_key_head_dim=int(number(text, "linear_key_head_dim")),
            linear_value_head_dim=int(number(text, "linear_value_head_dim")),
            linear_conv_kernel_dim=int(number(text, "linear_conv_kernel_dim")),
            mamba_ssm_dtype=str(text.get("mamba_ssm_dtype", "float32")),
            full_attention_interval=int(text.get("full_attention_interval", 4)),
            indexer_n_heads=int(number(text, "indexer_n_heads")),
            indexer_kv_heads=int(number(text, "indexer_kv_heads")),
            indexer_head_dim=int(number(text, "indexer_head_dim")),
            indexer_budget=int(number(text, "indexer_budget")),
            indexer_compress_ratio=int(number(text, "indexer_compress_ratio")),
            rope_theta=float(number(rope, "rope_theta", text.get("rope_theta"))),
            partial_rotary_factor=float(
                number(
                    rope,
                    "partial_rotary_factor",
                    text.get("partial_rotary_factor", 1.0),
                )
            ),
            hc_count=int(text.get("hc_count", 1)),
            hc_lowrank=int(text.get("hc_lowrank", text.get("hidden_size", 0))),
            ple_layer_ids=tuple(int(x) for x in text.get("ple_layer_ids", ())),
            ple_embed_dim=int(text.get("ple_embed_dim", 0)),
            ple_conv_kernel_size=int(text.get("ple_conv_kernel_size", 0)),
            ngram_size=int(text.get("ngram_size", 0)),
            ngram_vocab_size_base=int(text.get("ngram_vocab_size_base", 0)),
            bos_token_id=int(text.get("bos_token_id", 0)),
            eos_token_id=int(text.get("eos_token_id", 0)),
            extra={
                "mtp_num_hidden_layers": text.get("mtp_num_hidden_layers", 0),
                "mtp_intermediate_size": text.get("mtp_intermediate_size", 0),
                "intermediate_size": text.get("intermediate_size", 0),
                "split_ngram_parts": text.get("split_ngram_parts", 0),
                "heads_per_ngram": text.get("heads_per_ngram", 0),
                "make_ngram_vocab_size_divisible_by": text.get(
                    "make_ngram_vocab_size_divisible_by", 0
                ),
            },
            heads_per_ngram=int(text.get("heads_per_ngram", 0)),
            split_ngram_parts=int(text.get("split_ngram_parts", 0)),
            mtp_num_hidden_layers=int(text.get("mtp_num_hidden_layers", 0)),
            make_ngram_vocab_size_divisible_by=int(
                text.get("make_ngram_vocab_size_divisible_by", 0)
            ),
        )
        config._validate()
        return config

    @classmethod
    def from_path(cls, path: str | Path) -> Qwen4TextConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def _validate(self) -> None:
        if self.hidden_size <= 0:
            raise Qwen4ConfigError("hidden_size must be positive")
        if self.head_dim <= 0 or self.num_attention_heads <= 0:
            raise Qwen4ConfigError("attention geometry must be positive")
        if self.num_key_value_heads <= 0 or self.num_attention_heads % self.num_key_value_heads:
            raise Qwen4ConfigError("num_attention_heads must be a multiple of num_key_value_heads")
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise Qwen4ConfigError(
                "linear_num_value_heads must be a multiple of linear_num_key_heads"
            )
        if self.indexer_compress_ratio <= 0 or self.indexer_budget <= 0:
            raise Qwen4ConfigError("indexer geometry must be positive")
        if self.rotary_dim <= 0 or self.rotary_dim % 2:
            raise Qwen4ConfigError("rotary_dim must be a positive even number")
        if self.hc_count <= 0:
            raise Qwen4ConfigError("hc_count must be positive")
        if self.has_moe:
            if self.num_experts_per_tok <= 0 or self.num_experts_per_tok > self.num_experts:
                raise Qwen4ConfigError("num_experts_per_tok must be in [1, num_experts]")
            if self.moe_intermediate_size <= 0:
                raise Qwen4ConfigError("a mixture of experts needs a positive expert width")
        if self.output_gate_type not in ("sigmoid", "silu", "none"):
            raise Qwen4ConfigError(f"unsupported output_gate_type {self.output_gate_type!r}")
        active_ple = [lid for lid in self.ple_layer_ids if 1 <= lid <= self.num_hidden_layers]
        if active_ple and self.ple_embed_dim > 0:
            if self.ngram_size < 2:
                raise Qwen4ConfigError("PLE requires ngram_size >= 2 when ple_embed_dim > 0")
            if self.ple_embed_dim % self.ple_num_heads != 0:
                raise Qwen4ConfigError(
                    f"ple_embed_dim ({self.ple_embed_dim}) must be divisible by "
                    f"(ngram_size - 1) * heads_per_ngram ({self.ple_num_heads})"
                )


# -- normalization ---------------------------------------------------------
class OffsetRMSNorm(Module):
    """RMS norm whose gain is stored as an offset from one."""

    def __init__(self, width: int, eps: float, device=None, dtype=None) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(tp.zeros(width, device=device, dtype=dtype))

    def forward(self, x):
        return F.rms_norm(x, (self.weight.shape[0],), (1.0 + self.weight).to(x.dtype), self.eps)


class _GroupedRMSNorm(Module):
    """Zero-centred RMS norm applied independently to every residual stream."""

    def __init__(self, streams: int, width: int, eps: float, device=None, dtype=None) -> None:
        super().__init__()
        self.streams = streams
        self.width = width
        self.eps = eps
        self.weight = nn.Parameter(tp.zeros(streams * width, device=device, dtype=dtype))

    def forward(self, x):
        streams, width = self.streams, self.width
        parts = x.reshape(*x.shape[:-1], streams, width)
        xf = parts.float()
        scale = tp.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        gain = (1.0 + self.weight.float()).reshape(streams, width)
        return (xf * scale * gain).reshape(x.shape).to(x.dtype)


# -- rotary position embedding ---------------------------------------------
def _rotate_half(x):
    first, second = x.chunk(2, dim=-1)
    return tp.cat((-second, first), dim=-1)


def apply_partial_rope(x, positions, rotary_dim: int, theta: float):
    """Rotate the first ``rotary_dim`` channels of the last axis."""
    if rotary_dim <= 0:
        return x
    exponent = tp.arange(0, rotary_dim, 2, dtype=tp.float32, device=x.device) / rotary_dim
    inverse = 1.0 / (theta**exponent)
    angles = positions.reshape(-1, 1).float() * inverse.reshape(1, -1)
    half_cos = tp.cos(angles).to(x.dtype)
    half_sin = tp.sin(angles).to(x.dtype)
    # rotate_half pairs channel ``d`` with ``d + rotary_dim / 2``, so both halves
    # share one frequency.
    cos = tp.cat((half_cos, half_cos), dim=-1).reshape(1, 1, positions.shape[0], -1)
    sin = tp.cat((half_sin, half_sin), dim=-1).reshape(1, 1, positions.shape[0], -1)
    rotary, passthrough = x[..., :rotary_dim], x[..., rotary_dim:]
    rotated = rotary * cos + _rotate_half(rotary) * sin
    return tp.cat((rotated, passthrough), dim=-1)


# -- gated delta net -------------------------------------------------------
def _l2norm(x, eps: float = 1e-6):
    xf = x.float()
    return (xf / (xf.square().sum(dim=-1, keepdim=True) + eps).sqrt()).to(x.dtype)


def _invert_unit_lower_triangular(strict_lower):
    """Exact O(log C) inverse of ``(I - strict_lower)`` via block Schur complement.

    Avoids Neumann-series matrix powers ``A^k`` (whose binomial intermediates
    explode past ``1e17`` and overflow/cancel to NaN at ``chunk_size=64`` when
    keys are correlated on slow-decay heads). Every intermediate block is an
    exact ``O(1)`` sub-block inverse, using ``~15x`` fewer FLOPs with full
    autograd support.
    """
    c = strict_lower.shape[-1]
    lead = strict_lower.shape[:-2]
    if c <= 1:
        return tp.ones((*lead, c, c), dtype=strict_lower.dtype, device=strict_lower.device)
    p2 = 1 << (c - 1).bit_length()
    if p2 != c:
        pad = p2 - c
        padded = F.pad(strict_lower, (0, pad, 0, pad))
        return _invert_unit_lower_triangular(padded)[..., :c, :c]

    inv = tp.ones((*lead, p2, 1, 1), dtype=strict_lower.dtype, device=strict_lower.device)
    b = 1
    while b < p2:
        n_pairs = p2 // (2 * b)
        inv_pairs = inv.reshape(*lead, n_pairs, 2, b, b)
        inv_11 = inv_pairs[..., 0, :, :]
        inv_22 = inv_pairs[..., 1, :, :]
        blk = strict_lower.reshape(*lead, n_pairs, 2, b, n_pairs, 2, b)
        a_21 = blk.diagonal(dim1=-6, dim2=-3)[..., 1, :, 0, :, :].movedim(-1, -3)
        inv_21 = a_21 if b == 1 else (inv_22 @ a_21) @ inv_11
        zeros = tp.zeros_like(inv_11)
        top = tp.cat((inv_11, zeros), dim=-1)
        bot = tp.cat((inv_21, inv_22), dim=-1)
        inv = tp.cat((top, bot), dim=-2)
        b *= 2
    return inv.squeeze(-3)


def chunk_gated_delta_rule(
    q,
    k,
    v,
    g,
    beta,
    *,
    scale: float | None = None,
    chunk_size: int = 64,
    initial_state=None,
    return_final_state: bool = False,
):
    """Chunked gated delta rule.

    Shapes are ``[batch, heads, tokens, dim]`` for ``q``/``k``/``v`` and
    ``[batch, heads, tokens]`` for the log decay ``g`` and write strength
    ``beta``. The recurrence is

        S_t = exp(g_t) S_{t-1} + beta_t k_t (v_t - exp(g_t) S_{t-1}^T k_t)^T
        o_t = q_t^T S_t

    evaluated a chunk at a time. On CUDA/DCU devices with native fused GDN kernels,
    delegates to :func:`tensorplay.nn.modules.gated_delta.chunk_gated_delta_rule_fast`
    (fused decay + LDS triangular inverse + C++ MFMA/Tensor-Core chunk scan with exact
    FP32 recurrent state); on CPU or older builds, uses the exact bottom-up 2x2 block
    Schur complement fallback.
    """
    if getattr(q.device, "type", None) == "cuda":
        try:
            from tensorplay.nn.modules.gated_delta import chunk_gated_delta_rule_fast
        except ImportError:
            chunk_gated_delta_rule_fast = None
        if chunk_gated_delta_rule_fast is not None:
            return chunk_gated_delta_rule_fast(
                q,
                k,
                v,
                g,
                beta,
                scale=scale,
                chunk_size=chunk_size,
                initial_state=initial_state,
                return_final_state=return_final_state,
            )

    batch, heads, tokens, key_dim = k.shape
    value_dim = v.shape[-1]
    scale = key_dim**-0.5 if scale is None else scale
    if tokens == 0:
        empty = tp.empty((batch, heads, 0, value_dim), dtype=tp.float32, device=q.device)
        if return_final_state:
            st0 = (
                initial_state.to(dtype=tp.float32, device=q.device)
                if initial_state is not None
                else tp.zeros((batch, heads, key_dim, value_dim), dtype=tp.float32, device=q.device)
            )
            return empty, st0
        return empty
    if tokens < chunk_size:
        chunk_size = min(chunk_size, 1 << (tokens - 1).bit_length())
    pad = (-tokens) % chunk_size
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        g = F.pad(g, (0, pad))
        beta = F.pad(beta, (0, pad))
    total = tokens + pad
    chunks = total // chunk_size

    q = q.float() * scale
    k = k.float()
    v = v.float()
    beta_f = beta.float().unsqueeze(-1)
    v_beta = v * beta_f
    k_beta = k * beta_f

    shape = (batch, heads, chunks, chunk_size, -1)
    q, k, v, k_beta, v_beta = [x.reshape(shape) for x in (q, k, v, k_beta, v_beta)]
    g = g.float().reshape(batch, heads, chunks, chunk_size).cumsum(dim=-1)

    decay = (g.unsqueeze(-1) - g.unsqueeze(-2)).tril().clamp(max=0.0).exp().tril()
    inner = -(k_beta @ k.transpose(-1, -2) * decay).tril(diagonal=-1)
    inverse = _invert_unit_lower_triangular(inner)

    g_exp = g.clamp(max=0.0).exp()
    value = inverse @ v_beta
    k_cumdecay = inverse @ (k_beta * g_exp.unsqueeze(-1))

    # Hoist all state-independent per-chunk ops outside the sequential state loop.
    attn_all = q @ k.transpose(-1, -2) * decay
    q_scaled = q * g_exp.unsqueeze(-1)
    last_exp = g_exp[..., -1].unsqueeze(-1).unsqueeze(-1)
    k_decay_t = (k * (g[..., -1:] - g).clamp(max=0.0).exp().unsqueeze(-1)).transpose(-1, -2)

    state = (
        initial_state.to(dtype=q.dtype, device=q.device)
        if initial_state is not None
        else tp.zeros((batch, heads, key_dim, value_dim), dtype=q.dtype, device=q.device)
    )
    outputs = []
    for v_c, kc_c, qs_c, attn_c, le_c, kd_c in zip(
        value.unbind(dim=2),
        k_cumdecay.unbind(dim=2),
        q_scaled.unbind(dim=2),
        attn_all.unbind(dim=2),
        last_exp.unbind(dim=2),
        k_decay_t.unbind(dim=2),
        strict=True,
    ):
        v_new = v_c - kc_c @ state
        outputs.append(qs_c @ state + attn_c @ v_new)
        state = state * le_c + kd_c @ v_new

    out = tp.stack(outputs, dim=2).reshape(batch, heads, total, value_dim)[:, :, :tokens]
    if return_final_state:
        return out, state
    return out


class GatedDeltaNet(Module):
    """Linear-attention layer: causal conv, gated delta rule, gated norm."""

    def __init__(self, config: Qwen4TextConfig, device=None, dtype=None) -> None:
        super().__init__()
        self.hidden = config.hidden_size
        self.num_key_heads = config.linear_num_key_heads
        self.num_value_heads = config.linear_num_value_heads
        self.key_dim = config.linear_key_head_dim
        self.value_dim = config.linear_value_head_dim
        self.key_width = self.num_key_heads * self.key_dim
        self.value_width = self.num_value_heads * self.value_dim
        self.conv_width = 2 * self.key_width + self.value_width
        self.kernel = config.linear_conv_kernel_dim
        self.scale = self.key_dim**-0.5

        self.in_proj = Linear(
            self.hidden,
            2 * self.key_width + 2 * self.value_width + 2 * self.num_value_heads,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.conv = nn.Conv1d(
            self.conv_width,
            self.conv_width,
            self.kernel,
            groups=self.conv_width,
            padding=self.kernel - 1,
            device=device,
            dtype=dtype,
        )
        self.a_log = nn.Parameter(tp.zeros(self.num_value_heads, device=device, dtype=tp.float32))
        self.dt_bias = nn.Parameter(tp.ones(self.num_value_heads, device=device, dtype=tp.float32))
        self.norm = OffsetRMSNorm(self.value_dim, config.rms_norm_eps, device=device, dtype=dtype)
        self.out_proj = Linear(
            self.value_width, self.hidden, bias=False, device=device, dtype=dtype
        )

    def forward(self, x):
        batch, tokens, _ = x.shape
        project = self.in_proj(x)
        q_width, v_width = self.key_width, self.value_width
        q = project[..., :q_width]
        k = project[..., q_width : 2 * q_width]
        v = project[..., 2 * q_width : 2 * q_width + v_width]
        z = project[..., 2 * q_width + v_width : 2 * q_width + 2 * v_width]
        beta = project[
            ..., 2 * q_width + 2 * v_width : 2 * q_width + 2 * v_width + self.num_value_heads
        ]
        alpha = project[..., 2 * q_width + 2 * v_width + self.num_value_heads :]

        convolved = F.silu(self.conv(tp.cat((q, k, v), dim=-1).transpose(1, 2))[..., :tokens])
        convolved = convolved.transpose(1, 2)
        q, k, v = (
            convolved[..., :q_width],
            convolved[..., q_width : 2 * q_width],
            convolved[..., 2 * q_width :],
        )

        q = q.reshape(batch, tokens, self.num_key_heads, self.key_dim).transpose(1, 2)
        k = k.reshape(batch, tokens, self.num_key_heads, self.key_dim).transpose(1, 2)
        v = v.reshape(batch, tokens, self.num_value_heads, self.value_dim).transpose(1, 2)
        q, k = _l2norm(q), _l2norm(k)
        repeat = self.num_value_heads // self.num_key_heads
        if repeat > 1:
            q = (
                q.unsqueeze(2)
                .expand(batch, self.num_key_heads, repeat, tokens, self.key_dim)
                .reshape(batch, self.num_value_heads, tokens, self.key_dim)
            )
            k = (
                k.unsqueeze(2)
                .expand(batch, self.num_key_heads, repeat, tokens, self.key_dim)
                .reshape(batch, self.num_value_heads, tokens, self.key_dim)
            )

        beta = beta.sigmoid().transpose(1, 2)
        decay = -self.a_log.float().exp().reshape(1, -1, 1) * F.softplus(
            alpha.float().transpose(1, 2) + self.dt_bias.float().reshape(1, -1, 1)
        )

        core = chunk_gated_delta_rule(q, k, v, decay, beta, scale=self.scale)
        gate = z.reshape(batch, tokens, self.num_value_heads, self.value_dim).transpose(1, 2)
        gated = self.norm(core.to(x.dtype)) * F.silu(gate)
        return self.out_proj(gated.transpose(1, 2).reshape(batch, tokens, self.value_width))


# -- sparse attention ------------------------------------------------------
class QwenSparseAttention(Module):
    """Gated grouped-query attention over indexer-selected key blocks.

    The indexer is frozen and its hard top-k selection carries no gradient, so
    the language-model objective only sees the attention over the selected
    tokens. Short sequences (``tokens <= budget + block - 1``) select every
    visible token, which is exactly causal attention.
    """

    def __init__(self, config: Qwen4TextConfig, device=None, dtype=None) -> None:
        super().__init__()
        self.hidden = config.hidden_size
        self.query_heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.rotary_dim = config.rotary_dim
        self.theta = config.rope_theta
        self.heads_per_kv = self.query_heads // self.kv_heads
        self.gate_type = config.output_gate_type

        self.q_proj = Linear(
            self.hidden,
            self.query_heads * self.head_dim,
            bias=config.attention_bias,
            device=device,
            dtype=dtype,
        )
        self.k_proj = Linear(
            self.hidden,
            self.kv_heads * self.head_dim,
            bias=config.attention_bias,
            device=device,
            dtype=dtype,
        )
        self.v_proj = Linear(
            self.hidden,
            self.kv_heads * self.head_dim,
            bias=config.attention_bias,
            device=device,
            dtype=dtype,
        )
        self.o_proj = Linear(
            self.query_heads * self.head_dim,
            self.hidden,
            bias=config.attention_bias,
            device=device,
            dtype=dtype,
        )
        self.gate_proj = Linear(
            self.hidden, self.query_heads * self.head_dim, bias=False, device=device, dtype=dtype
        )

        self.ratio = config.indexer_compress_ratio
        self.block_topk = config.block_topk
        self.budget = config.indexer_budget
        self.index_heads = config.indexer_n_heads
        self.index_dim = config.indexer_head_dim
        self.index_qk = Linear(
            self.hidden,
            (self.index_heads + config.indexer_kv_heads) * self.index_dim,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.index_q_norm = OffsetRMSNorm(
            self.index_dim, config.rms_norm_eps, device=device, dtype=dtype
        )
        self.index_k_norm = OffsetRMSNorm(
            self.index_dim, config.rms_norm_eps, device=device, dtype=dtype
        )
        for parameter in self.index_qk.parameters():
            parameter.requires_grad = False
        for parameter in list(self.index_q_norm.parameters()) + list(
            self.index_k_norm.parameters()
        ):
            parameter.requires_grad = False

    def _selection_mask(self, x, positions):
        """Boolean key mask ``[batch, 1, tokens, tokens]`` or ``None`` for causal."""
        batch, tokens, _ = x.shape
        if tokens <= self.budget + self.ratio - 1:
            return None
        blocks = (tokens + self.ratio - 1) // self.ratio

        with tp.no_grad():
            projected = self.index_qk(x)
            q_width = self.index_heads * self.index_dim
            q = projected[..., :q_width].reshape(batch, tokens, self.index_heads, self.index_dim)
            k = projected[..., q_width:].reshape(batch, tokens, 1, self.index_dim)
            q = self.index_q_norm(q).transpose(1, 2)
            k = self.index_k_norm(k).transpose(1, 2)
            rotary = min(self.rotary_dim, self.index_dim)
            q = apply_partial_rope(q, positions, rotary, self.theta)
            k = apply_partial_rope(k, positions, rotary, self.theta)

            pad = blocks * self.ratio - tokens
            if pad:
                k = F.pad(k, (0, 0, 0, pad))
            pooled = k.reshape(batch, 1, blocks, self.ratio, self.index_dim).mean(dim=3)
            block_positions = tp.arange(0, blocks * self.ratio, self.ratio, device=positions.device)
            pooled = apply_partial_rope(pooled, block_positions, rotary, self.theta)

            scores = (q.unsqueeze(3) * pooled.reshape(1, 1, 1, blocks, self.index_dim)).sum(-1)
            scores = scores.clamp(min=0.0).sum(dim=1) / math.sqrt(self.index_dim)

            block_of_token = tp.arange(0, tokens, device=x.device) // self.ratio
            block_index = tp.arange(0, blocks, device=x.device).reshape(1, -1)
            visible = ((positions + 1) // self.ratio).clamp(max=blocks).reshape(-1, 1)
            candidates = block_index < visible
            keep = min(self.block_topk, blocks)
            ranked = scores.masked_fill(candidates.logical_not(), float("-inf"))
            selected = tp.topk(ranked, keep, dim=-1).indices
            onehot = tp.zeros((batch, tokens, blocks), dtype=tp.bool, device=x.device).scatter(
                2, selected, tp.ones_like(selected, dtype=tp.bool)
            )
            allowed = (onehot & candidates.reshape(1, tokens, blocks)) | (
                block_index == block_of_token.reshape(-1, 1)
            )

        visible_blocks = allowed.index_select(2, block_of_token.reshape(-1))
        causal = tp.arange(0, tokens, device=x.device).reshape(-1, 1) >= tp.arange(
            0, tokens, device=x.device
        ).reshape(1, -1)
        mask = visible_blocks & causal.reshape(1, tokens, tokens)
        return mask.unsqueeze(1)

    def forward(self, x, positions):
        batch, tokens, _ = x.shape
        query = self.q_proj(x).reshape(batch, tokens, self.query_heads, self.head_dim)
        key = self.k_proj(x).reshape(batch, tokens, self.kv_heads, self.head_dim)
        value = self.v_proj(x).reshape(batch, tokens, self.kv_heads, self.head_dim)
        query = apply_partial_rope(query.transpose(1, 2), positions, self.rotary_dim, self.theta)
        key = apply_partial_rope(key.transpose(1, 2), positions, self.rotary_dim, self.theta)
        value = value.transpose(1, 2)

        mask = self._selection_mask(x, positions)
        out = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=mask,
            is_causal=mask is None,
            enable_gqa=self.heads_per_kv > 1,
        )
        out = out.transpose(1, 2).reshape(batch, tokens, -1)
        gate = self.gate_proj(x).sigmoid()
        return self.o_proj(out * gate)


# -- gated residual streams ------------------------------------------------
class GatedResidualMixer(Module):
    """Read and write gates for the residual streams of one sub-layer."""

    def __init__(
        self,
        hidden: int,
        streams: int,
        rank: int,
        eps: float,
        *,
        with_write: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.hidden = hidden
        self.streams = streams
        self.rank = rank
        self.with_write = with_write
        self.norm = _GroupedRMSNorm(streams, hidden, eps, device=device, dtype=dtype)
        self.down = Linear(streams * hidden, rank, bias=False, device=device, dtype=dtype)
        self.up = Linear(rank, streams * hidden, bias=False, device=device, dtype=dtype)
        self.inject = (
            Linear(streams * hidden, streams, bias=False, device=device, dtype=dtype)
            if with_write
            else None
        )

    def read(self, x):
        normalized = self.norm(x)
        down = F.silu(self.down(normalized) / self.streams)
        gates = self.up(down).sigmoid()
        block_input = (
            (gates * normalized).reshape(*x.shape[:-1], self.streams, self.hidden).mean(dim=-2)
        )
        inject = None
        if self.inject is not None:
            inject = 2.0 * (self.inject(normalized) / self.streams).sigmoid()
        return block_input, inject

    def write(self, x, inject, update):
        if inject is None:
            return update
        return x + (inject.unsqueeze(-1) * update.unsqueeze(-2)).reshape(x.shape)


# -- per-layer n-gram lexical embedding (PLE / Engram) ---------------------
def compute_ple_ngram_rows(
    input_ids: tp.Tensor | np.ndarray,
    *,
    ngram_size: int,
    heads_per_ngram: int,
    eos_token_id: int,
    layer_multipliers: np.ndarray,
    ngram_heads_offsets: np.ndarray,
    ngram_heads_vocab_sizes: np.ndarray,
) -> np.ndarray:
    """Compute PLE n-gram table row indices matching ``MegaInfer`` serving bit-for-bit.

    At each token position ``t``, walks backwards up to ``ngram_size - 1`` tokens
    and clamps all context positions at and beyond the first ``< 0`` or
    ``eos_token_id`` boundary to ``eos_token_id``. Hashes orders
    ``n = 2..ngram_size`` via 64-bit unsigned XOR-multiply
    ``XOR_{j=0}^{n-1} ((ctx[j] * mult[j]) & 0xFFFFFFFFFFFFFFFF)`` and maps each
    head ``hi = (n - 2) * heads_per_ngram + g`` to
    ``(mixed % vocab_sizes[hi]) + offsets[hi]``.

    Returns:
        ``int64`` NumPy array of shape ``[batch, tokens, (ngram_size - 1) * heads_per_ngram]``.
    """
    if isinstance(input_ids, tp.Tensor):
        cpu_ids = input_ids if input_ids.device.type == "cpu" else input_ids.to(device="cpu")
        toks = cpu_ids.numpy().astype(np.int64, copy=False)
    else:
        toks = np.asarray(input_ids, dtype=np.int64)
    squeeze_batch = False
    if toks.ndim == 1:
        toks = toks.reshape(1, -1)
        squeeze_batch = True

    b_sz, t_len = toks.shape
    n_heads = (ngram_size - 1) * heads_per_ngram
    if t_len == 0:
        empty = np.empty((b_sz, 0, n_heads), dtype=np.int64)
        return empty[0] if squeeze_batch else empty

    ctx = np.empty((b_sz, t_len, ngram_size), dtype=np.int64)
    ctx[:, :, 0] = toks
    cut = np.zeros((b_sz, t_len), dtype=bool)
    for s in range(1, ngram_size):
        shifted = np.full((b_sz, t_len), eos_token_id, dtype=np.int64)
        if s < t_len:
            shifted[:, s:] = toks[:, : t_len - s]
        bad = (shifted < 0) | (shifted == eos_token_id)
        bad[:, : min(s, t_len)] = True
        cut = cut | bad
        ctx[:, :, s] = np.where(cut, eos_token_id, shifted)

    ctx_u64 = ctx.view(np.uint64)
    mult_u64 = np.asarray(layer_multipliers, dtype=np.int64).reshape(-1).view(np.uint64)
    off_u64 = np.asarray(ngram_heads_offsets, dtype=np.int64).reshape(-1).view(np.uint64)
    voc_u64 = np.asarray(ngram_heads_vocab_sizes, dtype=np.int64).reshape(-1).view(np.uint64)

    rows = np.empty((b_sz, t_len, n_heads), dtype=np.int64)
    with np.errstate(over="ignore"):
        mixed = ctx_u64[:, :, 0] * mult_u64[0]
        for n in range(2, ngram_size + 1):
            mixed = mixed ^ (ctx_u64[:, :, n - 1] * mult_u64[n - 1])
            base = (n - 2) * heads_per_ngram
            for g in range(heads_per_ngram):
                hi = base + g
                rows[:, :, hi] = ((mixed % voc_u64[hi]) + off_u64[hi]).astype(np.int64)
    return rows[0] if squeeze_batch else rows


def _default_ple_hash_metadata(
    config: Qwen4TextConfig,
    layer_index: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    n_heads = config.ple_num_heads
    base_vocab = max(1, config.ngram_vocab_size_base or config.vocab_size)
    multipliers = np.asarray(
        [
            1_000_003 * (j + 1) + 2_000_003 * layer_index + (2 * j + 1)
            for j in range(config.ngram_size)
        ],
        dtype=np.int64,
    )
    vocab_sizes = np.full((n_heads,), base_vocab, dtype=np.int64)
    offsets = np.arange(n_heads, dtype=np.int64) * base_vocab
    total_rows = int(n_heads * base_vocab)
    div = config.effective_ngram_divisible_by
    if div > 1 and total_rows % div != 0:
        total_rows += div - (total_rows % div)
    parts = config.effective_split_ngram_parts
    if parts > 1 and total_rows % parts != 0:
        total_rows += parts - (total_rows % parts)
    return multipliers, offsets, vocab_sizes, total_rows


def _elem_size_bytes(dtype: Any) -> int:
    name = str(dtype).lower() if dtype is not None else "float32"
    if "float8" in name or "int8" in name or "uint8" in name:
        return 1
    if "float16" in name or "bfloat16" in name or "half" in name:
        return 2
    if "float64" in name or "double" in name:
        return 8
    return 4


def _resolve_ple_cpu_dtype(cpu_dtype: Any) -> Any:
    if cpu_dtype is None:
        return None
    if isinstance(cpu_dtype, str):
        key = cpu_dtype.lower()
        if key in {"fp8", "float8", "float8_e4m3fn"}:
            return tp.float8_e4m3fn
        if key in {"bf16", "bfloat16"}:
            return tp.bfloat16
        if key in {"fp16", "float16", "half"}:
            return tp.float16
        if key in {"fp32", "float32", "float"}:
            return tp.float32
        raise Qwen4ConfigError(f"unsupported ple_cpu_dtype {cpu_dtype!r}")
    return cpu_dtype


class Qwen4PLEEmbedding(Module):
    """N-gram table supporting 0-VRAM CPU offload (FP8/BF16/FP32) or on-device Embedding."""

    def __init__(
        self,
        config: Qwen4TextConfig,
        layer_index: int,
        *,
        cpu_offload: bool,
        trainable_ple: bool = False,
        cpu_dtype: Any = None,
        pin_memory: bool = False,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        super().__init__()
        if cpu_offload and trainable_ple:
            raise Qwen4ConfigError(
                "ple_cpu_offload=True cannot be combined with trainable_ple=True"
            )
        self.ngram_size = config.ngram_size
        self.heads_per_ngram = config.effective_heads_per_ngram
        self.num_heads = config.ple_num_heads
        self.ple_embed_dim = config.ple_embed_dim
        self.ple_head_dim = config.ple_embed_dim // self.num_heads
        self.eos_token_id = config.eos_token_id
        self.cpu_offload = cpu_offload
        self.trainable_ple = trainable_ple
        self.cpu_dtype = _resolve_ple_cpu_dtype(cpu_dtype)
        self.pin_memory = bool(pin_memory)

        mult, offsets, vocab_sizes, total_rows = _default_ple_hash_metadata(config, layer_index)
        self.total_rows = total_rows

        if self.cpu_offload:
            self.ngram_embedding: nn.Embedding | None = None
            self._cpu_layer_multipliers = mult
            self._cpu_heads_offsets = offsets
            self._cpu_heads_vocab_sizes = vocab_sizes
            self._weight_scale: float = 1.0
            self._cpu_shards: dict[int, tuple[tp.Tensor, bool]] = {}
            self._ordered_shards: list[tuple[tp.Tensor, bool]] | None = None
            self._shard_starts: np.ndarray | None = None
            self._shard_ends: np.ndarray | None = None
            init_dtype = self.cpu_dtype if self.cpu_dtype is not None else (dtype or tp.float32)
            if "float8" in str(init_dtype).lower():
                init_t = tp.zeros((total_rows, self.ple_head_dim), dtype=tp.float32).to(
                    tp.float8_e4m3fn
                )
            else:
                init_t = tp.zeros((total_rows, self.ple_head_dim), dtype=init_dtype)
            self.set_cpu_shard(0, init_t, clear_existing=True)
        else:
            self.register_buffer(
                "layer_multipliers",
                tp.tensor(mult.tolist(), dtype=tp.long, device=device),
            )
            self.register_buffer(
                "ngram_heads_offsets",
                tp.tensor(offsets.tolist(), dtype=tp.long, device=device),
            )
            self.register_buffer(
                "ngram_heads_vocab_sizes",
                tp.tensor(vocab_sizes.tolist(), dtype=tp.long, device=device),
            )
            self.ngram_embedding = nn.Embedding(
                total_rows,
                self.ple_head_dim,
                device=device,
                dtype=dtype,
            )
            self.ngram_embedding.weight.requires_grad_(trainable_ple)

    def _maybe_pin(self, cpu_tensor: tp.Tensor) -> tp.Tensor:
        if self.pin_memory and tp.cuda.is_available() and hasattr(cpu_tensor, "pin_memory"):
            return cpu_tensor.pin_memory()
        return cpu_tensor

    def set_hash_metadata(
        self,
        *,
        layer_multipliers: tp.Tensor | np.ndarray | None = None,
        ngram_heads_offsets: tp.Tensor | np.ndarray | None = None,
        ngram_heads_vocab_sizes: tp.Tensor | np.ndarray | None = None,
    ) -> None:
        def _to_np(val: tp.Tensor | np.ndarray) -> np.ndarray:
            if isinstance(val, tp.Tensor):
                cpu_v = val if val.device.type == "cpu" else val.to(device="cpu")
                return cpu_v.numpy().astype(np.int64, copy=True)
            return np.asarray(val, dtype=np.int64).copy()

        if self.cpu_offload:
            if layer_multipliers is not None:
                self._cpu_layer_multipliers = _to_np(layer_multipliers)
            if ngram_heads_offsets is not None:
                self._cpu_heads_offsets = _to_np(ngram_heads_offsets)
            if ngram_heads_vocab_sizes is not None:
                self._cpu_heads_vocab_sizes = _to_np(ngram_heads_vocab_sizes)
            return

        dev = self.ngram_embedding.weight.device if self.ngram_embedding is not None else "cpu"
        with tp.no_grad():
            if layer_multipliers is not None:
                arr = _to_np(layer_multipliers)
                self.layer_multipliers = tp.tensor(arr.tolist(), dtype=tp.long, device=dev)
            if ngram_heads_offsets is not None:
                arr = _to_np(ngram_heads_offsets)
                self.ngram_heads_offsets = tp.tensor(arr.tolist(), dtype=tp.long, device=dev)
            if ngram_heads_vocab_sizes is not None:
                arr = _to_np(ngram_heads_vocab_sizes)
                self.ngram_heads_vocab_sizes = tp.tensor(arr.tolist(), dtype=tp.long, device=dev)

    def set_weight_scale(self, weight_scale: float | tp.Tensor) -> None:
        if isinstance(weight_scale, tp.Tensor):
            val = float(weight_scale.to(device="cpu").float().reshape(-1)[0].item())
        else:
            val = float(weight_scale)
        if self.cpu_offload:
            self._weight_scale = val

    def set_cpu_shard(
        self,
        shard_index: int,
        tensor: tp.Tensor,
        *,
        weight_scale: float | None = None,
        clear_existing: bool = False,
    ) -> None:
        if not self.cpu_offload:
            raise Qwen4ConfigError("set_cpu_shard requires cpu_offload=True")
        if clear_existing:
            self._cpu_shards.clear()
        if weight_scale is not None:
            self._weight_scale = float(weight_scale)

        cpu_t = tensor.detach()
        if cpu_t.device.type != "cpu":
            cpu_t = cpu_t.to(device="cpu")

        src_is_fp8 = "float8" in str(cpu_t.dtype).lower()
        target_dt = self.cpu_dtype
        if src_is_fp8:
            u8_t = self._maybe_pin(cpu_t.contiguous().view(tp.uint8))
            self._cpu_shards[shard_index] = (u8_t, True)
        elif target_dt is not None and "float8" in str(target_dt).lower():
            if len(self._cpu_shards) > 0 and shard_index not in self._cpu_shards:
                raise Qwen4ConfigError(
                    "on-the-fly FP8 PLE quantization requires one table or pre-quantized shards"
                )
            max_abs = float(cpu_t.float().abs().max().item()) if cpu_t.numel() > 0 else 0.0
            scale = max(max_abs / 448.0, 1e-12)
            self._weight_scale = scale
            q_fp8 = (cpu_t.float() / scale).clamp(-448.0, 448.0).to(tp.float8_e4m3fn)
            u8_t = self._maybe_pin(q_fp8.contiguous().view(tp.uint8))
            self._cpu_shards[shard_index] = (u8_t, True)
        else:
            if target_dt is not None and cpu_t.dtype != target_dt:
                cpu_t = cpu_t.to(dtype=target_dt)
            self._cpu_shards[shard_index] = (self._maybe_pin(cpu_t.contiguous()), False)
        self._ordered_shards = None

    def _finalize_cpu_shards(self) -> None:
        if self._ordered_shards is not None:
            return
        if not self._cpu_shards:
            raise Qwen4ConfigError("CPU-offloaded PLE table has no loaded shards")
        ordered: list[tuple[tp.Tensor, bool]] = []
        starts: list[int] = []
        ends: list[int] = []
        cursor = 0
        for idx in sorted(self._cpu_shards):
            shard_t, is_fp8 = self._cpu_shards[idx]
            ordered.append((shard_t, is_fp8))
            starts.append(cursor)
            cursor += int(shard_t.shape[0])
            ends.append(cursor)
        self._ordered_shards = ordered
        self._shard_starts = np.asarray(starts, dtype=np.int64)
        self._shard_ends = np.asarray(ends, dtype=np.int64)
        self.total_rows = cursor

    def _decode_cpu_piece(self, raw: tp.Tensor, is_fp8: bool) -> tp.Tensor:
        if not is_fp8:
            return raw
        f32 = tp.nan_to_num(raw.view(tp.float8_e4m3fn).to(tp.float32), nan=0.0)
        scale = float(np.float32(self._weight_scale))
        return f32 * scale if scale != 1.0 else f32

    def _lookup_cpu_offloaded(
        self,
        flat_rows: np.ndarray,
        *,
        target_device: Any,
        target_dtype: Any,
    ) -> tp.Tensor:
        self._finalize_cpu_shards()
        assert self._ordered_shards is not None
        assert self._shard_starts is not None and self._shard_ends is not None

        n_rows = int(flat_rows.shape[0])
        is_cuda_target = getattr(target_device, "type", str(target_device)) == "cuda"
        all_fp8 = all(is_fp8 for _, is_fp8 in self._ordered_shards)
        use_async = self.pin_memory and tp.cuda.is_available() and is_cuda_target

        # Fast path: transfer compact 1-byte FP8 uint8 payload over PCIe (4x less H2D bandwidth)
        # and decode float8_e4m3fn -> target_dtype directly on GPU!
        if is_cuda_target and all_fp8:
            if len(self._ordered_shards) == 1:
                shard_t, _ = self._ordered_shards[0]
                idx_t = tp.from_numpy(np.ascontiguousarray(flat_rows, dtype=np.int64))
                gathered_u8 = shard_t.index_select(0, idx_t)
            else:
                shard_ids = np.searchsorted(self._shard_ends, flat_rows, side="right")
                gathered_u8 = tp.empty((n_rows, self.ple_head_dim), dtype=tp.uint8, device="cpu")
                for s_val in np.unique(shard_ids):
                    s_idx = int(s_val)
                    pos_np = np.ascontiguousarray(np.nonzero(shard_ids == s_idx)[0], dtype=np.int64)
                    local_np = np.ascontiguousarray(
                        flat_rows[pos_np] - self._shard_starts[s_idx], dtype=np.int64
                    )
                    shard_t, _ = self._ordered_shards[s_idx]
                    gathered_u8.index_copy_(
                        0, tp.from_numpy(pos_np), shard_t.index_select(0, tp.from_numpy(local_np))
                    )
            if use_async and hasattr(gathered_u8, "pin_memory"):
                gathered_u8 = gathered_u8.pin_memory()
            gpu_u8 = gathered_u8.to(device=target_device, non_blocking=use_async)
            gpu_f32 = tp.nan_to_num(gpu_u8.view(tp.float8_e4m3fn).to(tp.float32), nan=0.0)
            scale = float(np.float32(self._weight_scale))
            if scale != 1.0:
                gpu_f32 = gpu_f32 * scale
            return gpu_f32.to(dtype=target_dtype)

        if len(self._ordered_shards) == 1:
            shard_t, is_fp8 = self._ordered_shards[0]
            idx_t = tp.from_numpy(np.ascontiguousarray(flat_rows, dtype=np.int64))
            gathered_cpu = self._decode_cpu_piece(shard_t.index_select(0, idx_t), is_fp8)
        else:
            shard_ids = np.searchsorted(self._shard_ends, flat_rows, side="right")
            # Accumulate gathered rows in float32 on CPU (handles mixed shard dtypes cleanly).
            gathered_cpu = tp.empty((n_rows, self.ple_head_dim), dtype=tp.float32, device="cpu")
            for s_val in np.unique(shard_ids):
                s_idx = int(s_val)
                pos_np = np.ascontiguousarray(np.nonzero(shard_ids == s_idx)[0], dtype=np.int64)
                local_np = np.ascontiguousarray(
                    flat_rows[pos_np] - self._shard_starts[s_idx], dtype=np.int64
                )
                shard_t, is_fp8 = self._ordered_shards[s_idx]
                piece = self._decode_cpu_piece(
                    shard_t.index_select(0, tp.from_numpy(local_np)), is_fp8
                ).to(tp.float32)
                gathered_cpu.index_copy_(0, tp.from_numpy(pos_np), piece)

        if use_async and hasattr(gathered_cpu, "pin_memory"):
            gathered_cpu = gathered_cpu.pin_memory()
        return gathered_cpu.to(device=target_device, dtype=target_dtype, non_blocking=use_async)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        mult_k = f"{prefix}layer_multipliers"
        off_k = f"{prefix}ngram_heads_offsets"
        voc_k = f"{prefix}ngram_heads_vocab_sizes"
        scale_k = f"{prefix}ngram_embedding.weight_scale"
        full_w_k = f"{prefix}ngram_embedding.weight"
        shard_prefix = f"{prefix}ngram_embedding.shard_"

        shard_keys = [
            k
            for k in list(state_dict.keys())
            if k.startswith(shard_prefix) and k.endswith(".weight")
        ]

        if self.cpu_offload:
            mult_t = state_dict.pop(mult_k, None)
            off_t = state_dict.pop(off_k, None)
            voc_t = state_dict.pop(voc_k, None)
            self.set_hash_metadata(
                layer_multipliers=mult_t,
                ngram_heads_offsets=off_t,
                ngram_heads_vocab_sizes=voc_t,
            )
            scale_t = state_dict.pop(scale_k, None)
            if scale_t is not None:
                self.set_weight_scale(scale_t)
            if shard_keys:
                self._cpu_shards.clear()
                for sk in sorted(shard_keys):
                    s_idx = int(sk[len(shard_prefix) : -len(".weight")])
                    self.set_cpu_shard(s_idx, state_dict.pop(sk))
            elif full_w_k in state_dict:
                self.set_cpu_shard(0, state_dict.pop(full_w_k), clear_existing=True)
            return

        # On-device Embedding mode: also support loading sharded/FP8 checkpoints into state_dict!
        scale_t = state_dict.pop(scale_k, None)
        scale_val = (
            float(scale_t.to(device="cpu").float().reshape(-1)[0].item())
            if scale_t is not None
            else 1.0
        )
        if shard_keys and full_w_k not in state_dict:
            pieces: list[tp.Tensor] = []
            ordered_sk = sorted(
                shard_keys,
                key=lambda k: int(k[len(shard_prefix) : -len(".weight")]),
            )
            for sk in ordered_sk:
                st = state_dict.pop(sk).to(device="cpu")
                if "float8" in str(st.dtype).lower():
                    st = tp.nan_to_num(st.to(tp.float32), nan=0.0) * float(np.float32(scale_val))
                else:
                    st = st.float()
                pieces.append(st)
            merged = tp.cat(pieces, dim=0)
            assert self.ngram_embedding is not None
            if tuple(merged.shape) != tuple(self.ngram_embedding.weight.shape):
                dev = self.ngram_embedding.weight.device
                dt = self.ngram_embedding.weight.dtype
                self.ngram_embedding = nn.Embedding(
                    int(merged.shape[0]),
                    int(merged.shape[1]),
                    device=dev,
                    dtype=dt,
                )
                self.ngram_embedding.weight.requires_grad_(self.trainable_ple)
                self.total_rows = int(merged.shape[0])
            state_dict[full_w_k] = merged.to(
                device=self.ngram_embedding.weight.device,
                dtype=self.ngram_embedding.weight.dtype,
            )
        elif full_w_k in state_dict and self.ngram_embedding is not None:
            fw = state_dict[full_w_k]
            if "float8" in str(fw.dtype).lower():
                fw = tp.nan_to_num(fw.to(device="cpu").to(tp.float32), nan=0.0) * float(
                    np.float32(scale_val)
                )
                state_dict[full_w_k] = fw
            if tuple(state_dict[full_w_k].shape) != tuple(self.ngram_embedding.weight.shape):
                dev = self.ngram_embedding.weight.device
                dt = self.ngram_embedding.weight.dtype
                self.ngram_embedding = nn.Embedding(
                    int(state_dict[full_w_k].shape[0]),
                    int(state_dict[full_w_k].shape[1]),
                    device=dev,
                    dtype=dt,
                )
                self.ngram_embedding.weight.requires_grad_(self.trainable_ple)
                self.total_rows = int(state_dict[full_w_k].shape[0])

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def forward(self, input_ids: tp.Tensor, *, target_device: Any, target_dtype: Any) -> tp.Tensor:
        batch, tokens = int(input_ids.shape[0]), int(input_ids.shape[1])
        if tokens == 0:
            return tp.zeros(
                (batch, 0, self.ple_embed_dim), dtype=target_dtype, device=target_device
            )
        if self.cpu_offload:
            mult = self._cpu_layer_multipliers
            offsets = self._cpu_heads_offsets
            vocab_sizes = self._cpu_heads_vocab_sizes
        else:
            mult = self.layer_multipliers.to(device="cpu").numpy()
            offsets = self.ngram_heads_offsets.to(device="cpu").numpy()
            vocab_sizes = self.ngram_heads_vocab_sizes.to(device="cpu").numpy()

        rows = compute_ple_ngram_rows(
            input_ids,
            ngram_size=self.ngram_size,
            heads_per_ngram=self.heads_per_ngram,
            eos_token_id=self.eos_token_id,
            layer_multipliers=mult,
            ngram_heads_offsets=offsets,
            ngram_heads_vocab_sizes=vocab_sizes,
        )
        if self.cpu_offload:
            gathered = self._lookup_cpu_offloaded(
                rows.reshape(-1),
                target_device=target_device,
                target_dtype=target_dtype,
            )
            return gathered.reshape(batch, tokens, self.ple_embed_dim)

        assert self.ngram_embedding is not None
        idx_t = tp.from_numpy(np.ascontiguousarray(rows, dtype=np.int64)).to(
            device=self.ngram_embedding.weight.device, dtype=tp.long
        )
        emb = self.ngram_embedding(idx_t).reshape(batch, tokens, self.ple_embed_dim)
        return emb.to(device=target_device, dtype=target_dtype)


class Qwen4PerLayerLexicalEmbedding(Module):
    """Qwen4 Per-Layer N-gram Lexical Embedding (PLE / Engram) block.

    Matches ``MegaInfer`` ``ple_ngram`` forward math and parameter names:
    ``key_proj``, ``value_proj``, ``norm_key``, ``norm_query``, ``norm_conv``,
    ``conv1d`` (causal dilated depthwise 1D conv with dilation ``ngram_size``),
    and ``ple_embedding``.
    """

    def __init__(
        self,
        config: Qwen4TextConfig,
        layer_index: int,
        *,
        ple_cpu_offload: bool | None = None,
        trainable_ple: bool = False,
        ple_cpu_dtype: Any = None,
        ple_pin_memory: bool = False,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        super().__init__()
        self.layer_index = layer_index
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        self.hc_dim = config.hc_count * config.hidden_size
        self.ple_embed_dim = config.ple_embed_dim
        self.ngram_size = config.ngram_size
        self.conv_kernel_size = max(1, config.ple_conv_kernel_size)
        self.eps = config.rms_norm_eps

        _, _, _, est_rows = _default_ple_hash_metadata(config, layer_index)
        head_dim = config.ple_embed_dim // config.ple_num_heads
        est_bytes = est_rows * head_dim * _elem_size_bytes(ple_cpu_dtype or dtype)
        if trainable_ple:
            if ple_cpu_offload is True:
                raise Qwen4ConfigError(
                    "ple_cpu_offload=True cannot be combined with trainable_ple=True"
                )
            resolved_offload = False
        elif ple_cpu_offload is not None:
            resolved_offload = bool(ple_cpu_offload)
        else:
            resolved_offload = est_bytes >= _PLE_AUTO_OFFLOAD_THRESHOLD_BYTES

        self.ple_embedding = Qwen4PLEEmbedding(
            config,
            layer_index,
            cpu_offload=resolved_offload,
            trainable_ple=trainable_ple,
            cpu_dtype=ple_cpu_dtype,
            pin_memory=ple_pin_memory,
            device=device,
            dtype=dtype,
        )
        self.key_proj = Linear(
            self.ple_embed_dim, self.hc_dim, bias=False, device=device, dtype=dtype
        )
        self.value_proj = Linear(
            self.ple_embed_dim, self.hidden_size, bias=False, device=device, dtype=dtype
        )
        self.norm_key = _GroupedRMSNorm(
            self.hc_count, self.hidden_size, self.eps, device=device, dtype=dtype
        )
        self.norm_query = _GroupedRMSNorm(
            self.hc_count, self.hidden_size, self.eps, device=device, dtype=dtype
        )
        self.norm_conv = _GroupedRMSNorm(
            self.hc_count, self.hidden_size, self.eps, device=device, dtype=dtype
        )
        self.conv1d = nn.Conv1d(
            self.hc_dim,
            self.hc_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.hc_dim,
            dilation=self.ngram_size,
            bias=False,
            device=device,
            dtype=dtype,
        )

    @property
    def cpu_offload(self) -> bool:
        return self.ple_embedding.cpu_offload

    def _grouped_rms_fp32(self, x_4d: tp.Tensor, norm_mod: _GroupedRMSNorm) -> tp.Tensor:
        xf = x_4d.float()
        inv_rms = tp.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        gain = (1.0 + norm_mod.weight.float()).reshape(1, 1, self.hc_count, self.hidden_size)
        return xf * inv_rms * gain

    def forward(self, input_ids: tp.Tensor, streams: tp.Tensor) -> tp.Tensor:
        batch, tokens = int(input_ids.shape[0]), int(input_ids.shape[1])
        emb = self.ple_embedding(
            input_ids,
            target_device=streams.device,
            target_dtype=streams.dtype,
        )
        key = self.key_proj(emb).reshape(batch, tokens, self.hc_count, self.hidden_size)
        val = self.value_proj(emb)
        streams_4d = streams.reshape(batch, tokens, self.hc_count, self.hidden_size)

        key_n = self._grouped_rms_fp32(key, self.norm_key)
        qry_n = self._grouped_rms_fp32(streams_4d, self.norm_query)
        s_dot = (key_n * qry_n).sum(dim=-1, keepdim=True) * (
            1.0 / math.sqrt(float(self.hidden_size))
        )
        mag = tp.sqrt(tp.clamp(s_dot.abs(), min=1e-6))
        gate = tp.sigmoid(tp.sign(s_dot) * mag)
        gated = (val.float().unsqueeze(-2) * gate).to(streams.dtype)

        normed_c = self._grouped_rms_fp32(gated, self.norm_conv).reshape(batch, tokens, self.hc_dim)
        dil = self.ngram_size
        conv_k = self.conv_kernel_size
        hist_len = (conv_k - 1) * dil
        if hist_len > 0:
            pad = tp.zeros(
                (batch, hist_len, self.hc_dim),
                dtype=tp.float32,
                device=streams.device,
            )
            padded = tp.cat((pad, normed_c), dim=1)
        else:
            padded = normed_c

        w_conv = self.conv1d.weight.reshape(self.hc_dim, conv_k).float()
        acc: tp.Tensor | None = None
        for k_i in range(conv_k):
            tap_start = hist_len - (conv_k - 1 - k_i) * dil
            shifted = padded[:, tap_start : tap_start + tokens, :]
            term = shifted * w_conv[:, k_i].reshape(1, 1, self.hc_dim)
            acc = term if acc is None else (acc + term)
        assert acc is not None
        conv_out = (
            F.silu(acc).to(streams.dtype).reshape(batch, tokens, self.hc_count, self.hidden_size)
        )
        out_4d = streams_4d + gated + conv_out
        return out_4d.reshape(streams.shape)


# -- decoder ---------------------------------------------------------------
class Qwen4DecoderLayer(Module):
    def __init__(
        self,
        config: Qwen4TextConfig,
        layer_index: int,
        *,
        packed_moe: bool = False,
        enable_ple: bool = True,
        ple_cpu_offload: bool | None = None,
        trainable_ple: bool = False,
        ple_cpu_dtype: Any = None,
        ple_pin_memory: bool = False,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.layer_index = layer_index
        if enable_ple and config.has_lexical_embedding(layer_index) and config.ple_embed_dim > 0:
            self.ple: Qwen4PerLayerLexicalEmbedding | None = Qwen4PerLayerLexicalEmbedding(
                config,
                layer_index,
                ple_cpu_offload=ple_cpu_offload,
                trainable_ple=trainable_ple,
                ple_cpu_dtype=ple_cpu_dtype,
                ple_pin_memory=ple_pin_memory,
                device=device,
                dtype=dtype,
            )
        else:
            self.ple = None
        self.attention_mixer = GatedResidualMixer(
            config.hidden_size,
            config.hc_count,
            config.hc_lowrank,
            config.rms_norm_eps,
            device=device,
            dtype=dtype,
        )
        if config.is_linear(layer_index):
            self.attn = GatedDeltaNet(config, device=device, dtype=dtype)
            self.sparse_attention = False
        else:
            self.attn = QwenSparseAttention(config, device=device, dtype=dtype)
            self.sparse_attention = True
        self.mlp_mixer = GatedResidualMixer(
            config.hidden_size,
            config.hc_count,
            config.hc_lowrank,
            config.rms_norm_eps,
            device=device,
            dtype=dtype,
        )
        self.moe = MoE(
            config.hidden_size,
            config.num_experts,
            top_k=config.num_experts_per_tok,
            ffn_hidden=config.moe_intermediate_size,
            activation="silu",
            gated=True,
            shared_experts=max(1, int(bool(config.shared_expert_intermediate_size))),
            bias=False,
            packed=packed_moe,
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        streams,
        positions,
        input_ids=None,
        *,
        routed_experts: tp.Tensor | None = None,
        record_routing: bool = False,
    ):
        if self.ple is not None:
            if input_ids is None:
                raise ValueError("Qwen4DecoderLayer with PLE enabled requires input_ids")
            streams = self.ple(input_ids, streams)
        block_input, inject = self.attention_mixer.read(streams)
        attended = (
            self.attn(block_input, positions) if self.sparse_attention else self.attn(block_input)
        )
        streams = self.attention_mixer.write(streams, inject, attended)
        block_input, inject = self.mlp_mixer.read(streams)
        return self.mlp_mixer.write(
            streams,
            inject,
            self.moe(
                block_input,
                routed_experts=routed_experts,
                record_routing=record_routing,
            ),
        )


def _default_qwen4_mtp_intermediate_size(config: Qwen4TextConfig) -> int:
    for key in ("mtp_intermediate_size", "intermediate_size"):
        val = int(config.extra.get(key, 0) or 0)
        if val > 0:
            return val
    if config.shared_expert_intermediate_size > 0:
        return config.shared_expert_intermediate_size
    if config.moe_intermediate_size > 0:
        return config.moe_intermediate_size
    return 4 * config.hidden_size


class Qwen4ForCausalLM(Module):
    """Training forward of a Qwen4 text decoder with PLE and optional MTP heads."""

    def __init__(
        self,
        config: Qwen4TextConfig,
        *,
        packed_moe: bool = False,
        enable_ple: bool = True,
        ple_cpu_offload: bool | None = None,
        trainable_ple: bool = False,
        ple_cpu_dtype: Any = None,
        ple_pin_memory: bool = False,
        enable_mtp: bool = True,
        num_mtp_heads: int | None = None,
        mtp_intermediate_size: int | None = None,
        mtp_qk_norm: bool = False,
        mtp_draft_vocab_size: int | None = None,
        return_mtp: bool = False,
        return_hidden: bool = False,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.config = config
        self.return_mtp = bool(return_mtp)
        self.return_hidden = bool(return_hidden)
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size, device=device, dtype=dtype)
        self.layers = ModuleList(
            [
                Qwen4DecoderLayer(
                    config,
                    index,
                    packed_moe=packed_moe,
                    enable_ple=enable_ple,
                    ple_cpu_offload=ple_cpu_offload,
                    trainable_ple=trainable_ple,
                    ple_cpu_dtype=ple_cpu_dtype,
                    ple_pin_memory=ple_pin_memory,
                    device=device,
                    dtype=dtype,
                )
                for index in range(config.num_hidden_layers)
            ]
        )
        self.mixer = GatedResidualMixer(
            config.hidden_size,
            config.hc_count,
            config.hc_lowrank,
            config.rms_norm_eps,
            with_write=False,
            device=device,
            dtype=dtype,
        )
        self.head = Linear(
            config.hidden_size, config.vocab_size, bias=False, device=device, dtype=dtype
        )
        if config.tie_word_embeddings:
            self.head.weight = self.embed.weight

        resolved_mtp_heads = (
            int(num_mtp_heads)
            if num_mtp_heads is not None
            else (config.effective_mtp_layers if enable_mtp else 0)
        )
        if enable_mtp and resolved_mtp_heads > 0:
            inter = mtp_intermediate_size or _default_qwen4_mtp_intermediate_size(config)
            self.mtp: MultiTokenPredictionHead | None = MultiTokenPredictionHead(
                hidden_size=config.hidden_size,
                intermediate_size=inter,
                num_attention_heads=config.num_attention_heads,
                num_key_value_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
                num_mtp_heads=resolved_mtp_heads,
                rms_norm_eps=config.rms_norm_eps,
                rope_theta=config.rope_theta,
                partial_rotary_factor=config.partial_rotary_factor,
                qk_norm=mtp_qk_norm,
                qkv_bias=config.attention_bias,
                o_proj_bias=config.attention_bias,
                offset_rms_norm=True,
                draft_vocab_size=mtp_draft_vocab_size,
                device=device,
                dtype=dtype,
            )
        else:
            self.mtp = None

    def load_ple_weights(
        self,
        source: str | Path | Mapping[str, tp.Tensor],
        *,
        cpu_dtype: Any = None,
        pin_memory: bool | None = None,
    ) -> dict[str, int]:
        """Stream PLE CPU n-gram shards and GPU projection weights from safetensors or a dict."""
        resolved_cpu_dt = _resolve_ple_cpu_dtype(cpu_dtype)
        for layer in self.layers:
            if layer.ple is not None:
                if resolved_cpu_dt is not None:
                    layer.ple.ple_embedding.cpu_dtype = resolved_cpu_dt
                if pin_memory is not None:
                    layer.ple.ple_embedding.pin_memory = bool(pin_memory)

        if isinstance(source, Mapping):
            shard_iter = [source]
        else:
            root = Path(source)
            shards = (
                [root]
                if root.is_file()
                else sorted(
                    p
                    for p in root.glob("*.safetensors")
                    if p.name != "mtp.safetensors" and not p.name.startswith("adapter_")
                )
            )
            if not shards:
                raise Qwen4ConfigError(f"no safetensors files found in {root}")
            shard_iter = [tp.load(str(s), map_location="cpu", mmap=True) for s in shards]

        cleared_layers: set[int] = set()
        loaded_proj = 0
        loaded_table_tensors = 0

        for data in shard_iter:
            for raw_name, tensor in data.items():
                name = raw_name
                for pfx in _PLE_STRIP_PREFIXES:
                    if name.startswith(pfx):
                        name = name[len(pfx) :]
                        break
                if not name.startswith("layers.") or ".ple." not in name:
                    continue
                after_layers = name[len("layers.") :]
                idx_str, ple_tail = after_layers.split(".", 1)
                if not idx_str.isdigit() or not ple_tail.startswith("ple."):
                    continue
                li = int(idx_str)
                if li >= len(self.layers) or self.layers[li].ple is None:
                    continue
                ple_mod = self.layers[li].ple
                assert ple_mod is not None
                sub_key = ple_tail[len("ple.") :]

                if sub_key.startswith("ple_embedding."):
                    emb_mod = ple_mod.ple_embedding
                    ekey = sub_key[len("ple_embedding.") :]
                    if ekey == "layer_multipliers":
                        emb_mod.set_hash_metadata(layer_multipliers=tensor)
                        loaded_table_tensors += 1
                    elif ekey == "ngram_heads_offsets":
                        emb_mod.set_hash_metadata(ngram_heads_offsets=tensor)
                        loaded_table_tensors += 1
                    elif ekey == "ngram_heads_vocab_sizes":
                        emb_mod.set_hash_metadata(ngram_heads_vocab_sizes=tensor)
                        loaded_table_tensors += 1
                    elif ekey == "ngram_embedding.weight_scale":
                        emb_mod.set_weight_scale(tensor)
                        loaded_table_tensors += 1
                    elif (
                        ekey.startswith("ngram_embedding.shard_")
                        and ekey.endswith(".weight")
                        and emb_mod.cpu_offload
                    ):
                        s_idx = int(ekey[len("ngram_embedding.shard_") : -len(".weight")])
                        clear = li not in cleared_layers
                        cleared_layers.add(li)
                        emb_mod.set_cpu_shard(s_idx, tensor, clear_existing=clear)
                        loaded_table_tensors += 1
                    elif ekey == "ngram_embedding.weight":
                        if emb_mod.cpu_offload:
                            cleared_layers.add(li)
                            emb_mod.set_cpu_shard(0, tensor, clear_existing=True)
                        else:
                            assert emb_mod.ngram_embedding is not None
                            dev = emb_mod.ngram_embedding.weight.device
                            dt = emb_mod.ngram_embedding.weight.dtype
                            if tuple(tensor.shape) != tuple(emb_mod.ngram_embedding.weight.shape):
                                emb_mod.ngram_embedding = nn.Embedding(
                                    int(tensor.shape[0]),
                                    int(tensor.shape[1]),
                                    device=dev,
                                    dtype=dt,
                                )
                                emb_mod.ngram_embedding.weight.requires_grad_(emb_mod.trainable_ple)
                                emb_mod.total_rows = int(tensor.shape[0])
                            with tp.no_grad():
                                emb_mod.ngram_embedding.weight.copy_(
                                    tensor.to(device=dev, dtype=dt)
                                )
                        loaded_table_tensors += 1
                else:
                    params = dict(ple_mod.named_parameters())
                    dst = params.get(sub_key)
                    if dst is not None:
                        if tuple(dst.shape) != tuple(tensor.shape):
                            raise Qwen4ConfigError(
                                f"PLE shape mismatch for {raw_name}: expected {tuple(dst.shape)}, "
                                f"got {tuple(tensor.shape)}"
                            )
                        with tp.no_grad():
                            dst.copy_(tensor.to(device=dst.device, dtype=dst.dtype))
                        loaded_proj += 1

        return {"loaded_projections": loaded_proj, "loaded_table_tensors": loaded_table_tensors}

    def load_mtp_weights(
        self,
        source: str | Path | Mapping[str, tp.Tensor],
        *,
        mtp_model_path: str | Path | None = None,
    ) -> dict[str, int]:
        """Load or attach MTP head weights from ``mtp.safetensors`` or main shards."""
        if self.mtp is None:
            if isinstance(source, Mapping):
                raise Qwen4ConfigError(
                    "instantiate Qwen4ForCausalLM with num_mtp_heads >= 1 before loading MTP dict"
                )
            self.mtp, report = MultiTokenPredictionHead.from_checkpoint(
                source,
                hidden_size=self.config.hidden_size,
                num_attention_heads=self.config.num_attention_heads,
                num_key_value_heads=self.config.num_key_value_heads,
                head_dim=self.config.head_dim,
                num_main_layers=self.config.num_hidden_layers,
                num_mtp_heads=max(1, self.config.effective_mtp_layers),
                rms_norm_eps=self.config.rms_norm_eps,
                rope_theta=self.config.rope_theta,
                partial_rotary_factor=self.config.partial_rotary_factor,
                offset_rms_norm=True,
                mtp_model_path=mtp_model_path,
                device=self.head.weight.device,
                dtype=self.head.weight.dtype,
            )
            return report
        return load_mtp_weights(
            self.mtp,
            source,
            num_main_layers=self.config.num_hidden_layers,
            mtp_model_path=mtp_model_path,
        )

    def get_recorded_routed_experts(self) -> list[tp.Tensor]:
        """Return per-layer recorded ``[B, T, top_k]`` routing indices."""
        return [
            layer.moe.last_routed_experts
            for layer in self.layers
            if layer.moe.last_routed_experts is not None
        ]

    def clear_recorded_routed_experts(self) -> None:
        """Clear cached per-layer R3 routing traces."""
        for layer in self.layers:
            layer.moe.last_routed_experts = None

    def _resolve_layer_routed_experts(
        self,
        routed_experts: Any,
        layer_idx: int,
    ) -> tp.Tensor | None:
        if routed_experts is None:
            return None
        if isinstance(routed_experts, (list, tuple)):
            if not routed_experts:
                return None
            if isinstance(routed_experts[0], tp.Tensor):
                return (
                    routed_experts[layer_idx]
                    if layer_idx < len(routed_experts)
                    else routed_experts[-1]
                )
            routed_experts = tp.tensor(routed_experts, dtype=tp.int64)
        if not isinstance(routed_experts, tp.Tensor):
            return None
        top_k = int(self.config.num_experts_per_tok)
        num_layers = len(self.layers)
        if routed_experts.dim() == 4:
            idx = min(layer_idx, int(routed_experts.shape[2]) - 1)
            return routed_experts[:, :, idx, :]
        if routed_experts.dim() == 3:
            last_dim = int(routed_experts.shape[-1])
            if last_dim == top_k:
                return routed_experts
            if num_layers > 0 and last_dim == num_layers * top_k:
                start = layer_idx * top_k
                return routed_experts[:, :, start : start + top_k]
        return routed_experts

    def forward_trunk(
        self,
        input_ids: tp.Tensor,
        *,
        routed_experts: Any = None,
        record_routing: bool = False,
    ) -> tp.Tensor:
        """Run embedding, decoder stack (including PLE), and stream contraction -> ``[B, T, H]``."""
        batch, tokens = input_ids.shape
        hidden = self.embed(input_ids)
        streams = hidden.unsqueeze(-2).expand(
            batch, tokens, self.config.hc_count, self.config.hidden_size
        )
        streams = streams.reshape(batch, tokens, -1)
        positions = tp.arange(0, tokens, device=input_ids.device)
        for layer_idx, layer in enumerate(self.layers):
            layer_routed = self._resolve_layer_routed_experts(routed_experts, layer_idx)
            streams = layer(
                streams,
                positions,
                input_ids,
                routed_experts=layer_routed,
                record_routing=record_routing,
            )
        contracted, _ = self.mixer.read(streams)
        return contracted

    def forward(
        self,
        input_ids: tp.Tensor,
        *,
        attention_mask: tp.Tensor | None = None,
        return_mtp: bool | None = None,
        return_hidden: bool | None = None,
        routed_experts: Any = None,
        record_routing: bool = False,
    ) -> tp.Tensor | MTPOutput:
        if (
            not isinstance(input_ids, tp.Tensor)
            and type(input_ids).__name__ != "Proxy"
            and hasattr(input_ids, "input_ids")
        ):
            batch_obj = input_ids
            input_ids = batch_obj.input_ids
            if attention_mask is None:
                attention_mask = getattr(batch_obj, "attention_mask", None)

        use_mtp = self.return_mtp if return_mtp is None else bool(return_mtp)
        use_hidden = self.return_hidden if return_hidden is None else bool(return_hidden)
        contracted = self.forward_trunk(
            input_ids,
            routed_experts=routed_experts,
            record_routing=record_routing,
        )

        if not use_mtp:
            return contracted if use_hidden else self.head(contracted)
        if self.mtp is None:
            raise Qwen4ConfigError(
                "return_mtp=True requires Qwen4ForCausalLM with num_mtp_heads >= 1"
            )

        mtp_hidden = self.mtp(
            input_ids,
            contracted,
            embed_tokens=self.embed,
            attention_mask=attention_mask,
        )
        if use_hidden and self.mtp.draft_lm_head is None:
            return MTPOutput(
                main=contracted,
                mtp_hidden=mtp_hidden,
                mtp_logits=None,
                is_hidden=True,
            )
        mtp_logits = tuple(
            self.mtp.compute_logits(h_k, head_weight=self.head.weight) for h_k in mtp_hidden
        )
        main_out = contracted if use_hidden else self.head(contracted)
        return MTPOutput(
            main=main_out,
            mtp_hidden=mtp_hidden,
            mtp_logits=mtp_logits,
            is_hidden=use_hidden,
        )


Qwen4ForTraining = Qwen4ForCausalLM
