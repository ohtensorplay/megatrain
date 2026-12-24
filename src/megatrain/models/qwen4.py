# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Training forward for the Qwen4 hybrid sparse decoder.

The architecture follows the published Qwen4 geometry: a stack of gated delta
net (linear attention) layers and sparse-attention layers, mixture-of-experts
feed-forward blocks with one shared expert, four gated residual streams
(hyper-connections) and a learned stream contraction before the language-model
head. Rotation is partial and applied to the attention queries and keys.

This module owns the autograd path only. The checkpoint contract (config
parsing) and the serving forward live in the serving model package; the expert
parallel collectives live in :mod:`megatrain.moe`.

Not implemented here: the lexical (per-layer n-gram) embedding and multi-token
prediction heads. Both are frozen or auxiliary parameters that do not take part
in the language-model gradient, and their tables are far larger than a
single-device training run, so a scaled run is not a faithful reproduction of
their behaviour.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from tensorplay.nn.modules.container import ModuleList
from tensorplay.nn.modules.linear import Linear
from tensorplay.nn.modules.module import Module

from ..moe import MoE

__all__ = [
    "GatedDeltaNet",
    "GatedResidualMixer",
    "Qwen4ConfigError",
    "Qwen4ForCausalLM",
    "Qwen4TextConfig",
    "QwenSparseAttention",
    "chunk_gated_delta_rule",
]

_LINEAR = "linear_attention"
_FULL = "full_attention"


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

    def is_linear(self, layer_index: int) -> bool:
        return self.layer_types[layer_index] == _LINEAR

    def has_indexer(self, layer_index: int) -> bool:
        return self.layer_types[layer_index] == _FULL

    def has_lexical_embedding(self, layer_index: int) -> bool:
        return layer_index + 1 in self.ple_layer_ids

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
                "split_ngram_parts": text.get("split_ngram_parts", 0),
                "heads_per_ngram": text.get("heads_per_ngram", 0),
                "make_ngram_vocab_size_divisible_by": text.get(
                    "make_ngram_vocab_size_divisible_by", 0
                ),
            },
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


# -- normalization ---------------------------------------------------------
class OffsetRMSNorm(Module):
    """RMS norm whose gain is stored as an offset from one."""

    def __init__(self, width: int, eps: float, device=None, dtype=None) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(tp.zeros(width, device=device, dtype=dtype))

    def forward(self, x):
        xf = x.float()
        scale = 1.0 / (xf.square().mean(dim=-1, keepdim=True) + self.eps).sqrt()
        gain = (1.0 + self.weight.float()).to(x.dtype)
        return (xf * scale).to(x.dtype) * gain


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
        scale = 1.0 / (xf.square().mean(dim=-1, keepdim=True) + self.eps).sqrt()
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


def chunk_gated_delta_rule(
    q,
    k,
    v,
    g,
    beta,
    *,
    scale: float | None = None,
    chunk_size: int = 64,
):
    """Chunked gated delta rule.

    Shapes are ``[batch, heads, tokens, dim]`` for ``q``/``k``/``v`` and
    ``[batch, heads, tokens]`` for the log decay ``g`` and write strength
    ``beta``. The recurrence is

        S_t = exp(g_t) S_{t-1} + beta_t k_t (v_t - exp(g_t) S_{t-1}^T k_t)^T
        o_t = q_t^T S_t

    evaluated a chunk at a time. The within-chunk inverse of the unit lower
    triangular system is built by repeated squaring instead of row substitution,
    which turns a 64-step Python loop into ``log2(chunk_size)`` matrix products.
    """
    batch, heads, tokens, key_dim = k.shape
    value_dim = v.shape[-1]
    scale = key_dim**-0.5 if scale is None else scale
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
    v_beta = v * beta.float().unsqueeze(-1)
    k_beta = k * beta.float().unsqueeze(-1)

    shape = (batch, heads, chunks, chunk_size, -1)
    q, k, v, k_beta, v_beta = [x.reshape(shape) for x in (q, k, v, k_beta, v_beta)]
    g = g.float().reshape(batch, heads, chunks, chunk_size).cumsum(dim=-1)

    decay = (g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().tril()
    inner = -(k_beta @ k.transpose(-1, -2) * decay).tril(diagonal=-1)

    # (I - inner)^-1 = (I + inner)(I + inner^2)(I + inner^4)... since inner is
    # nilpotent with index chunk_size.
    inverse = tp.eye(chunk_size, dtype=inner.dtype, device=inner.device) + inner
    power = inner
    for _ in range(int(math.ceil(math.log2(chunk_size)))):
        power = power @ power
        inverse = inverse + inverse @ power

    value = inverse @ v_beta
    k_cumdecay = inverse @ (k_beta * g.exp().unsqueeze(-1))

    state = tp.zeros((batch, heads, key_dim, value_dim), dtype=q.dtype, device=q.device)
    outputs = []
    causal = tp.ones((chunk_size, chunk_size), dtype=tp.bool, device=q.device).tril()
    for index in range(chunks):
        q_i, k_i = q[:, :, index], k[:, :, index]
        attn = (q_i @ k_i.transpose(-1, -2) * decay[:, :, index]).masked_fill(
            causal.logical_not(), 0.0
        )
        v_new = value[:, :, index] - k_cumdecay[:, :, index] @ state
        attn_inter = (q_i * g[:, :, index].exp().unsqueeze(-1)) @ state
        outputs.append(attn_inter + attn @ v_new)
        last = g[:, :, index, -1].exp()
        state = (
            state * last.unsqueeze(-1).unsqueeze(-1)
            + (
                k_i * (g[:, :, index, -1].unsqueeze(-1) - g[:, :, index]).exp().unsqueeze(-1)
            ).transpose(-1, -2)
            @ v_new
        )

    out = tp.stack(outputs, dim=2).reshape(batch, heads, total, value_dim)
    return out[:, :, :tokens]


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
            q = q.repeat_interleave(repeat, dim=1)
            k = k.repeat_interleave(repeat, dim=1)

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


# -- decoder ---------------------------------------------------------------
class Qwen4DecoderLayer(Module):
    def __init__(
        self,
        config: Qwen4TextConfig,
        layer_index: int,
        *,
        packed_moe: bool = False,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.layer_index = layer_index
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

    def forward(self, streams, positions):
        block_input, inject = self.attention_mixer.read(streams)
        attended = (
            self.attn(block_input, positions) if self.sparse_attention else self.attn(block_input)
        )
        streams = self.attention_mixer.write(streams, inject, attended)
        block_input, inject = self.mlp_mixer.read(streams)
        return self.mlp_mixer.write(streams, inject, self.moe(block_input))


class Qwen4ForCausalLM(Module):
    """Training forward of a Qwen4 text decoder."""

    def __init__(
        self,
        config: Qwen4TextConfig,
        *,
        packed_moe: bool = False,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size, device=device, dtype=dtype)
        self.layers = ModuleList(
            [
                Qwen4DecoderLayer(config, index, packed_moe=packed_moe, device=device, dtype=dtype)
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

    def forward(self, input_ids):
        batch, tokens = input_ids.shape
        hidden = self.embed(input_ids)
        streams = hidden.unsqueeze(-2).expand(
            batch, tokens, self.config.hc_count, self.config.hidden_size
        )
        streams = streams.reshape(batch, tokens, -1)
        positions = tp.arange(0, tokens, device=input_ids.device)
        for layer in self.layers:
            streams = layer(streams, positions)
        contracted, _ = self.mixer.read(streams)
        return self.head(contracted)
