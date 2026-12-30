# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Next-generation Day-0 training model built on the shared ``megainfer.contracts`` SSOT.

Zero duplicated config/RoPE code and zero dependency on serving runtime
internals (``megainfer.runtime``, ``megainfer.kernels``, ``megainfer.gateway``, or
serving model implementations): imports only :class:`CausalLMGeometry` and
:class:`RotaryCache` from :mod:`megainfer.contracts`.

Supports full Day-0 architectural parity with ``megaInfer`` ``ManifestModel``:
DeepSeek-V2/V3/R1/Kimi-K2 MLA, Sigmoid MoE + ``e_score_correction_bias``,
``first_k_dense_replace``, Qwen3.5 Attention Output Gate, Block-wise FP8
(``weight_scale_inv``) dequant on load, Shared Experts (+ optional sigmoid
gate), 3D pre-stacked experts, GeGLU & SwiGLU, Offset-RMSNorm, LayerNorm +
bias, 4-norm sandwich, non-gated 2-layer MLPs, parallel Attn+MLP, softcap,
Looped decoders, and Llama-3 / YaRN / Linear / LongRoPE scaling.
"""

from __future__ import annotations

import gc
import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from mega_models.llm import RotaryCache
from mega_models.llm import dequantize_fp8_blockwise as _dequantize_fp8
from mega_spec.geometry import CausalLMGeometry

from ..pipeline import StagePlacement
from .mtp import MTPOutput, MultiTokenPredictionHead, load_mtp_weights
from .qwen4 import chunk_gated_delta_rule as _qwen4_chunk_gated_delta_rule

chunk_gated_delta_rule = getattr(F, "chunk_gated_delta_rule_fast", _qwen4_chunk_gated_delta_rule)

GenericCausalLMConfig = CausalLMGeometry
GenericTrainingRotary = RotaryCache
PortableRotaryCache = RotaryCache

_STRIP_PREFIXES = (
    "language_model.model.",
    "model.language_model.",
    "model.decoder.",
    "transformer.",
    "gpt_neox.",
    "model.",
)


class GenericTrainingModelError(RuntimeError):
    """Raised when a checkpoint violates the generic causal-LM training contract."""


class OffsetRMSNorm(nn.Module):
    """Gemma / Qwen3.5 / Qwen4 style RMSNorm with ``(1 + weight)`` gain."""

    def __init__(
        self,
        width: int,
        eps: float,
        *,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        super().__init__()
        self.width = width
        self.eps = eps
        self.weight = nn.Parameter(tp.zeros(width, device=device, dtype=dtype))

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        return F.rms_norm(x, (self.width,), self.weight + 1.0, self.eps)


def _make_norm(
    width: int,
    eps: float,
    *,
    norm_type: str = "rms_norm",
    norm_bias: bool = False,
    offset: bool = False,
    device: Any,
    dtype: Any,
) -> nn.Module:
    if norm_type == "layer_norm":
        return nn.LayerNorm(width, eps=eps, bias=norm_bias, device=device, dtype=dtype)
    if offset:
        return OffsetRMSNorm(width, eps, device=device, dtype=dtype)
    return nn.RMSNorm(width, eps=eps, device=device, dtype=dtype)


_CAUSAL_MASKS: dict[tuple[int, str, str], Any] = {}
_CAUSAL_MASK_CACHE_MAX = 8


def _causal_mask(length: int, dtype: Any, device: Any) -> Any:
    key = (length, str(dtype), str(device))
    mask = _CAUSAL_MASKS.get(key)
    if mask is None:
        if len(_CAUSAL_MASKS) >= _CAUSAL_MASK_CACHE_MAX:
            _CAUSAL_MASKS.pop(next(iter(_CAUSAL_MASKS)))
        idx = tp.arange(0, length, device=device)
        allowed = idx.unsqueeze(0) <= idx.unsqueeze(1)
        zero = tp.zeros((1, 1), dtype=dtype, device=device)
        neg = tp.full((1, 1), -1e4, dtype=dtype, device=device)
        mask = tp.where(allowed, zero, neg)
        _CAUSAL_MASKS[key] = mask
    return mask


def _nf4_absmax(base: Any, raw_base: Any) -> tp.Tensor:
    rows = raw_base.out_features
    n_blocks = raw_base.in_features // raw_base.block_size
    if raw_base.double_quant:
        sb = raw_base.scaler_block_size
        n_sb = n_blocks // sb
        scales = base.nf4_scalers.to(tp.float32).reshape(
            rows, n_sb, sb
        ) / base.nf4_factor.unsqueeze(-1)
        return (scales.reshape(rows, n_blocks) + base.nf4_mean).clamp(min=1.0e-8)
    return base.nf4_scalers.to(tp.float32).clamp(min=1.0e-8)


def _unwrap_module_proxy(mod: Any) -> Any:
    while hasattr(mod, "_child") and isinstance(getattr(mod, "_child", None), nn.Module):
        mod = mod._child
    return mod


def _split_last_dim(tensor: tp.Tensor, sizes: Sequence[int]) -> tuple[tp.Tensor, ...]:
    out: list[tp.Tensor] = []
    offset = 0
    for size in sizes:
        out.append(tensor.narrow(-1, offset, size))
        offset += size
    return tuple(out)


_MAX_FUSED_BASE_CAT_ELEMENTS = 4_000_000


def _fused_multi_linear(
    x: tp.Tensor,
    projs: tuple[nn.Module, ...],
) -> tuple[tp.Tensor, ...] | None:
    """Horizontally fuse sibling linear / LoRA(Linear|NF4Linear) projections on shared ``x``.

    Concatenates small base weights (<= 4M elements, e.g. GDN ``in_proj_b`` +
    ``in_proj_a``) into a single GEMM while keeping large base weights (e.g.
    27B MLP ``gate_proj`` + ``up_proj``) separate to avoid copying hundreds of
    MB on every forward/checkpoint-recompute, while always fusing the low-rank
    LoRA-A projection (and equal-width LoRA-B via ``bmm``).
    """
    from ..lora.base import LoRALinear
    from ..lora.qlora import NF4Linear, _is_tracing_or_compiling

    raw_projs = tuple(_unwrap_module_proxy(p) for p in projs)

    if all(type(rp) is nn.Linear and rp.bias is None for rp in raw_projs):
        if sum(int(rp.weight.numel()) for rp in raw_projs) > _MAX_FUSED_BASE_CAT_ELEMENTS:
            return None
        w_cat = tp.cat([p.weight for p in projs], dim=0)
        sizes = [int(rp.weight.shape[0]) for rp in raw_projs]
        return _split_last_dim(F.linear(x, w_cat), sizes)

    if not all(isinstance(rp, LoRALinear) and rp.dropout is None for rp in raw_projs):
        return None
    raw_bases = [_unwrap_module_proxy(rp.base) for rp in raw_projs]
    if not all(rb.bias is None for rb in raw_bases):
        return None
    scaling0 = raw_projs[0].scaling
    if not all(rp.scaling == scaling0 for rp in raw_projs):
        return None

    bases = [p.base for p in projs]
    sizes = [int(rp.lora_B.shape[0]) for rp in raw_projs]
    ranks = [int(rp.lora_A.shape[0]) for rp in raw_projs]

    if all(type(rb) is nn.Linear for rb in raw_bases):
        if sum(int(rb.weight.numel()) for rb in raw_bases) <= _MAX_FUSED_BASE_CAT_ELEMENTS:
            w_cat = tp.cat([b.weight for b in bases], dim=0)
            base_outs = _split_last_dim(F.linear(x, w_cat), sizes)
        else:
            base_outs = tuple(b(x) for b in bases)
    elif (
        _is_tracing_or_compiling(x)
        and all(isinstance(rb, NF4Linear) for rb in raw_bases)
        and all(
            rb.in_features == raw_bases[0].in_features and rb.block_size == raw_bases[0].block_size
            for rb in raw_bases
        )
    ):
        cols = raw_bases[0].in_features
        block = raw_bases[0].block_size
        n_blocks = cols // block
        total_rows = sum(sizes)
        packed = tp.cat([b.nf4_packed for b in bases], dim=0).reshape(
            total_rows, n_blocks, block // 2
        )
        codes = (
            tp.stack(((packed >> 4), (packed & 15)), dim=-1)
            .reshape(total_rows, n_blocks, block)
            .long()
        )
        absmax = tp.cat([_nf4_absmax(b, rb) for b, rb in zip(bases, raw_bases, strict=True)], dim=0)
        values = F.embedding(codes, bases[0].nf4_codebook.unsqueeze(-1)).squeeze(-1)
        w_cat = (values * absmax.unsqueeze(-1)).reshape(total_rows, cols)
        if w_cat.dtype != x.dtype:
            w_cat = w_cat.to(x.dtype)
        base_outs = _split_last_dim(F.linear(x, w_cat), sizes)
    else:
        return None

    src = x if x.dtype == raw_projs[0].lora_A.dtype else x.to(raw_projs[0].lora_A.dtype)
    a_cat = tp.cat([p.lora_A for p in projs], dim=0)
    a_out = F.linear(src, a_cat)
    if scaling0 != 1.0:
        a_out = a_out * scaling0
    lr_splits = _split_last_dim(a_out, ranks)

    if len(set(sizes)) == 1 and len(set(ranks)) == 1:
        lead = tuple(x.shape[:-1])
        lr_stack = tp.stack([lr.reshape(-1, ranks[0]) for lr in lr_splits], dim=0)
        b_stack = tp.stack([p.lora_B.t() for p in projs], dim=0)
        if b_stack.dtype != lr_stack.dtype:
            b_stack = b_stack.to(lr_stack.dtype)
        deltas = tp.bmm(lr_stack, b_stack)
        return tuple(base_outs[i] + deltas[i].reshape(*lead, sizes[0]) for i in range(len(projs)))

    return tuple(base_outs[i] + F.linear(lr_splits[i], projs[i].lora_B) for i in range(len(projs)))


class GenericTrainingAttention(nn.Module):
    def __init__(
        self,
        config: CausalLMGeometry,
        layer_index: int,
        *,
        device: Any,
        dtype: Any,
        empty_experts: bool = False,
    ) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.eps = config.rms_norm_eps
        self.attention_multiplier = config.attention_multiplier
        self.attn_output_gate = config.attn_output_gate
        self.use_rope = layer_index not in set(config.no_rope_layers)
        self.qk_l2_norm = config.qk_l2_norm and self.use_rope
        self.attn_temp_scale = (
            config.attn_scale if (config.attn_temperature_tuning and not self.use_rope) else 0.0
        )
        self.attn_temp_floor = config.floor_scale
        layer_is_sliding = config.sliding_window > 0 and (
            not config.layer_types
            or (
                layer_index < len(config.layer_types)
                and config.layer_types[layer_index] == "sliding_attention"
            )
        )
        self.sliding_window = config.sliding_window if layer_is_sliding else 0
        q_out = (2 if config.attn_output_gate else 1) * self.num_heads * self.head_dim
        self.q_proj = nn.Linear(
            config.hidden_size,
            q_out,
            bias=config.qkv_bias,
            device=device,
            dtype=dtype,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=config.qkv_bias,
            device=device,
            dtype=dtype,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=config.qkv_bias,
            device=device,
            dtype=dtype,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim,
            config.hidden_size,
            bias=config.o_proj_bias,
            device=device,
            dtype=dtype,
        )
        if config.attention_sinks:
            self.sinks: nn.Parameter | None = nn.Parameter(
                tp.zeros(self.num_heads, device=device, dtype=dtype)
            )
        else:
            self.sinks = None
        if config.qk_norm:
            self.q_norm: nn.Module | None = _make_norm(
                self.head_dim,
                config.rms_norm_eps,
                offset=config.offset_rms_norm,
                device=device,
                dtype=dtype,
            )
            self.k_norm: nn.Module | None = _make_norm(
                self.head_dim,
                config.rms_norm_eps,
                offset=config.offset_rms_norm,
                device=device,
                dtype=dtype,
            )
        else:
            self.q_norm = None
            self.k_norm = None

    def forward(
        self,
        hidden: tp.Tensor,
        rotary: RotaryCache,
        position_ids: tp.Tensor | None,
        attention_mask: tp.Tensor | None,
        *,
        past_key_value: tuple[tp.Tensor, tp.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tp.Tensor | tuple[tp.Tensor, tuple[tp.Tensor, tp.Tensor]]:
        batch, length, _ = hidden.shape
        fused_qkv = _fused_multi_linear(hidden, (self.q_proj, self.k_proj, self.v_proj))
        if fused_qkv is not None:
            q_raw, k_raw, v_raw = fused_qkv
        else:
            q_raw = self.q_proj(hidden)
            k_raw = self.k_proj(hidden)
            v_raw = self.v_proj(hidden)
        attn_gate = None
        if self.attn_output_gate:
            q_pair = q_raw.reshape(batch, length, self.num_heads, 2, self.head_dim)
            q = q_pair[:, :, :, 0, :]
            attn_gate = q_pair[:, :, :, 1, :].reshape(batch, length, self.num_heads * self.head_dim)
        else:
            q = q_raw.reshape(batch, length, self.num_heads, self.head_dim)
        k = k_raw.reshape(batch, length, self.num_kv_heads, self.head_dim)
        v = v_raw.reshape(batch, length, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        if self.use_rope:
            start_pos = (
                (int(past_key_value[0].shape[2]) if past_key_value is not None else 0)
                if position_ids is None
                else None
            )
            if hasattr(rotary, "apply_qk"):
                q, k = rotary.apply_qk(q, k, position_ids, start_pos=start_pos)
            else:
                if position_ids is None:
                    assert start_pos is not None
                    position_ids = tp.broadcast_to(
                        tp.arange(
                            start_pos, start_pos + length, dtype=tp.long, device=hidden.device
                        ).reshape(1, -1),
                        (batch, length),
                    )
                q = rotary.apply(q, position_ids)
                k = rotary.apply(k, position_ids)
            if self.qk_l2_norm:
                q = (
                    q.float() * tp.rsqrt(q.float().square().mean(dim=-1, keepdim=True) + self.eps)
                ).to(q.dtype)
                k = (
                    k.float() * tp.rsqrt(k.float().square().mean(dim=-1, keepdim=True) + self.eps)
                ).to(k.dtype)
        elif self.attn_temp_scale > 0.0:
            pos_f = position_ids.float()
            scales = (
                (
                    tp.log(tp.floor((pos_f + 1.0) / self.attn_temp_floor) + 1.0)
                    * self.attn_temp_scale
                    + 1.0
                )
                .to(q.dtype)
                .reshape(batch, 1, length, 1)
            )
            q = q * scales

        if past_key_value is not None:
            if len(past_key_value) == 3:
                k_buf, v_buf, kv_pos_t = past_key_value
                kv_upd = getattr(F, "kv_cache_update", None)
                if callable(kv_upd):
                    kv_upd(k_buf, v_buf, k, v, kv_pos_t)
                else:
                    k_buf.index_copy_(2, kv_pos_t, k)
                    v_buf.index_copy_(2, kv_pos_t, v)
                k, v = k_buf, v_buf
                present_kv = past_key_value if use_cache else None
            else:
                k = tp.cat((past_key_value[0], k), dim=2)
                v = tp.cat((past_key_value[1], v), dim=2)
                present_kv = (k, v) if use_cache else None
        else:
            present_kv = (k, v) if use_cache else None
        kv_length = int(k.shape[2])

        scale = self.attention_multiplier or (self.head_dim**-0.5)
        if self.sinks is not None or self.sliding_window > 0:
            repeats = self.num_heads // self.num_kv_heads
            k_full = k.repeat_interleave(repeats, dim=1) if repeats > 1 else k
            v_full = v.repeat_interleave(repeats, dim=1) if repeats > 1 else v
            q_offset = kv_length - length
            q_pos = (tp.arange(length, device=hidden.device) + q_offset).unsqueeze(1)
            kv_pos = tp.arange(kv_length, device=hidden.device).unsqueeze(0)
            allowed = kv_pos <= q_pos
            if self.sliding_window > 0:
                allowed = allowed & (kv_pos > (q_pos - self.sliding_window))
            pad_ok = attention_mask.to(tp.bool).reshape(batch, 1, 1, kv_length)
            allowed = allowed.reshape(1, 1, length, kv_length) & pad_ok
            scores = (q.float() @ k_full.float().transpose(-2, -1)) * scale
            scores = tp.where(allowed, scores, tp.full_like(scores, -1e9))
            if self.sinks is not None:
                sink_col = (
                    self.sinks.float()
                    .reshape(1, self.num_heads, 1, 1)
                    .expand(batch, self.num_heads, length, 1)
                )
                probs = tp.softmax(tp.cat((scores, sink_col), dim=-1), dim=-1)[..., :-1]
            else:
                probs = tp.softmax(scores, dim=-1)
            attended = probs.to(v_full.dtype) @ v_full
        else:
            cp_group = getattr(self, "cp_group", None)
            if cp_group is not None:
                attended = tp.nn.parallel.context_parallel_attention(
                    q, k, v, cp_group, is_causal=True
                )
            elif use_cache and past_key_value is not None and length == 1:
                sdpa_kwargs: dict[str, Any] = {"is_causal": False, "enable_gqa": True}
                if attention_mask is not None and not getattr(self, "_unpadded_fast_path", False):
                    sdpa_kwargs["attn_mask"] = (
                        (1.0 - attention_mask.to(hidden.dtype)) * -1e4
                    ).reshape(batch, 1, 1, kv_length)
                if self.attention_multiplier:
                    sdpa_kwargs["scale"] = self.attention_multiplier
                attended = F.scaled_dot_product_attention(q, k, v, **sdpa_kwargs)
            elif attention_mask is None or getattr(self, "_unpadded_fast_path", False):
                sdpa_kwargs = {"is_causal": True, "enable_gqa": True}
                if self.attention_multiplier:
                    sdpa_kwargs["scale"] = self.attention_multiplier
                attended = F.scaled_dot_product_attention(q, k, v, **sdpa_kwargs)
            else:
                causal = _causal_mask(length, hidden.dtype, hidden.device)
                if kv_length > length:
                    prefix_zeros = tp.zeros(
                        (length, kv_length - length), dtype=hidden.dtype, device=hidden.device
                    )
                    causal = tp.cat((prefix_zeros, causal), dim=1)
                padding = (1.0 - attention_mask.to(hidden.dtype)) * -1e4
                mask = causal.reshape(1, 1, length, kv_length) + padding.reshape(
                    batch, 1, 1, kv_length
                )
                sdpa_kwargs = {"attn_mask": mask, "enable_gqa": True}
                if self.attention_multiplier:
                    sdpa_kwargs["scale"] = self.attention_multiplier
                attended = F.scaled_dot_product_attention(q, k, v, **sdpa_kwargs)
        flat = attended.transpose(1, 2).reshape(batch, length, -1)
        if attn_gate is not None:
            flat = flat * tp.sigmoid(attn_gate)
        out = self.o_proj(flat)
        if use_cache:
            assert present_kv is not None
            return out, present_kv
        return out


class GenericTrainingMLA(nn.Module):
    """DeepSeek-V2 / V3 / R1 / Kimi-K2 Multi-Head Latent Attention (autograd)."""

    def __init__(self, config: CausalLMGeometry, *, device: Any, dtype: Any) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.q_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = config.effective_v_head_dim
        self.attention_multiplier = config.attention_multiplier or (self.q_head_dim**-0.5)

        if self.q_lora_rank > 0:
            self.q_a_proj: nn.Linear | None = nn.Linear(
                config.hidden_size, self.q_lora_rank, bias=False, device=device, dtype=dtype
            )
            self.q_a_layernorm: nn.RMSNorm | None = nn.RMSNorm(
                self.q_lora_rank, eps=config.rms_norm_eps, device=device, dtype=dtype
            )
            self.q_b_proj: nn.Linear | None = nn.Linear(
                self.q_lora_rank,
                self.num_heads * self.q_head_dim,
                bias=False,
                device=device,
                dtype=dtype,
            )
            self.q_proj: nn.Linear | None = None
        else:
            self.q_a_proj = None
            self.q_a_layernorm = None
            self.q_b_proj = None
            self.q_proj = nn.Linear(
                config.hidden_size,
                self.num_heads * self.q_head_dim,
                bias=False,
                device=device,
                dtype=dtype,
            )

        self.kv_a_proj_with_mqa = nn.Linear(
            config.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.kv_a_layernorm = nn.RMSNorm(
            self.kv_lora_rank, eps=config.rms_norm_eps, device=device, dtype=dtype
        )
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim,
            config.hidden_size,
            bias=config.o_proj_bias,
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        hidden: tp.Tensor,
        rotary: RotaryCache,
        position_ids: tp.Tensor,
        attention_mask: tp.Tensor,
    ) -> tp.Tensor:
        batch, length, _ = hidden.shape
        if self.q_a_proj is not None:
            assert self.q_a_layernorm is not None and self.q_b_proj is not None
            q_full = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden)))
        else:
            assert self.q_proj is not None
            q_full = self.q_proj(hidden)
        q_full = q_full.reshape(batch, length, self.num_heads, self.q_head_dim).transpose(1, 2)
        q_nope, q_pe = q_full.split((self.qk_nope_head_dim, self.qk_rope_head_dim), dim=-1)

        kv_comp = self.kv_a_proj_with_mqa(hidden)
        c_kv, k_pe = kv_comp.split((self.kv_lora_rank, self.qk_rope_head_dim), dim=-1)
        kv_up = (
            self.kv_b_proj(self.kv_a_layernorm(c_kv))
            .reshape(batch, length, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
            .transpose(1, 2)
        )
        k_nope, v = kv_up.split((self.qk_nope_head_dim, self.v_head_dim), dim=-1)

        q_pe = rotary.apply(q_pe, position_ids)
        k_pe = rotary.apply(k_pe.unsqueeze(1), position_ids).expand(
            batch, self.num_heads, length, self.qk_rope_head_dim
        )
        q = tp.cat((q_nope, q_pe), dim=-1)
        k = tp.cat((k_nope, k_pe), dim=-1)
        attn_dim = max(self.q_head_dim, self.v_head_dim)
        if attn_dim > self.q_head_dim:
            pad_q = tp.zeros(
                (batch, self.num_heads, length, attn_dim - self.q_head_dim),
                dtype=q.dtype,
                device=q.device,
            )
            q = tp.cat((q, pad_q), dim=-1)
            k = tp.cat((k, pad_q), dim=-1)
        if attn_dim > self.v_head_dim:
            pad_v = tp.zeros(
                (batch, self.num_heads, length, attn_dim - self.v_head_dim),
                dtype=v.dtype,
                device=v.device,
            )
            v = tp.cat((v, pad_v), dim=-1)

        if attention_mask is None or getattr(self, "_unpadded_fast_path", False):
            attended = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, scale=self.attention_multiplier
            )
        else:
            causal_bool = tp.tril(
                tp.ones((length, length), dtype=tp.bool, device=hidden.device)
            ).reshape(1, 1, length, length)
            pad_bool = attention_mask.to(tp.bool).reshape(batch, 1, 1, length)
            mask = causal_bool & pad_bool
            attended = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, scale=self.attention_multiplier
            )
        if attn_dim > self.v_head_dim:
            attended = attended[..., : self.v_head_dim]
        return self.o_proj(attended.transpose(1, 2).reshape(batch, length, -1))


class GenericTrainingMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        uses_gelu: bool = False,
        gelu_approximate: str = "tanh",
        swiglu_limit: float = 0.0,
        swiglu_alpha: float = 1.702,
        bias: bool = False,
        device: Any,
        dtype: Any,
    ) -> None:
        super().__init__()
        self.uses_gelu = uses_gelu
        self.gelu_approximate = gelu_approximate
        self.swiglu_limit = swiglu_limit
        self.swiglu_alpha = swiglu_alpha
        self.gate_proj = nn.Linear(
            hidden_size, intermediate_size, bias=bias, device=device, dtype=dtype
        )
        self.up_proj = nn.Linear(
            hidden_size, intermediate_size, bias=bias, device=device, dtype=dtype
        )
        self.down_proj = nn.Linear(
            intermediate_size, hidden_size, bias=bias, device=device, dtype=dtype
        )

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        fused_gu = _fused_multi_linear(x, (self.gate_proj, self.up_proj))
        if fused_gu is not None:
            gate, up = fused_gu
        else:
            gate = self.gate_proj(x)
            up = self.up_proj(x)
        if self.swiglu_limit > 0.0:
            gate = tp.clamp(gate, max=self.swiglu_limit)
            up = tp.clamp(up, min=-self.swiglu_limit, max=self.swiglu_limit)
            return self.down_proj((gate * tp.sigmoid(gate * self.swiglu_alpha)) * (up + 1.0))
        act = F.gelu(gate, approximate=self.gelu_approximate) if self.uses_gelu else F.silu(gate)
        return self.down_proj(act * up)


class GenericTrainingPlainMLP(nn.Module):
    """Non-gated 2-layer MLP (StarCoder2, Phi-2, Falcon, GPT-NeoX, OPT)."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        hidden_act: str = "gelu_pytorch_tanh",
        bias: bool = True,
        device: Any,
        dtype: Any,
    ) -> None:
        super().__init__()
        self.hidden_act = hidden_act
        self.fc1 = nn.Linear(hidden_size, intermediate_size, bias=bias, device=device, dtype=dtype)
        self.down_proj = nn.Linear(
            intermediate_size, hidden_size, bias=bias, device=device, dtype=dtype
        )

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        h = self.fc1(x)
        if self.hidden_act in {"gelu_pytorch_tanh", "gelu_new", "gelu_fast"}:
            h = F.gelu(h, approximate="tanh")
        elif self.hidden_act == "gelu":
            h = F.gelu(h, approximate="none")
        elif self.hidden_act == "relu":
            h = F.relu(h)
        else:
            h = F.silu(h)
        return self.down_proj(h)


class GenericTrainingMoE(nn.Module):
    """Differentiable top-k routed MoE (softmax or DeepSeek-V3 sigmoid+bias) + shared expert."""

    def __init__(
        self,
        config: CausalLMGeometry,
        *,
        device: Any,
        dtype: Any,
        empty_experts: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.moe_intermediate_size = int(config.moe_intermediate_size)
        self.num_experts = config.num_experts
        self.top_k = config.experts_per_token
        self.norm_topk_prob = config.norm_topk_prob
        self.scoring_func = config.moe_scoring_func
        self.routed_scaling_factor = config.routed_scaling_factor
        self.uses_gelu = config.uses_gelu
        self.swiglu_limit = config.swiglu_limit
        self.moe_expert_bias = config.moe_expert_bias
        self._packed_w_gate_up: tp.Tensor | None = None
        self._packed_w_down: tp.Tensor | None = None
        self._packed_base_quant: str | None = None  # "w4a16" | "fp8"
        self._packed_w4_group_size: int = 128
        self._packed_adapter_kind: str | None = None  # "lora" | "dora"
        self._packed_adapter_scaling: float = 1.0
        self._packed_adapter_rank: int = 0
        self.packed_lora_A_gu: nn.Parameter | None = None
        self.packed_lora_B_g: nn.Parameter | None = None
        self.packed_lora_B_u: nn.Parameter | None = None
        self.packed_lora_A_d: nn.Parameter | None = None
        self.packed_lora_B_d: nn.Parameter | None = None
        self.packed_dora_mag_g: nn.Parameter | None = None
        self.packed_dora_mag_u: nn.Parameter | None = None
        self.packed_dora_mag_d: nn.Parameter | None = None
        self._packed_base_norm_sq_g: tp.Tensor | None = None
        self._packed_base_norm_sq_u: tp.Tensor | None = None
        self._packed_base_norm_sq_d: tp.Tensor | None = None
        self.group = None
        self.world = 1
        self.rank = 0
        self.local_experts = config.num_experts
        self.expert_start = 0
        self.num_expert_groups = int(getattr(config, "num_expert_groups", 0) or 0)
        self.record_routing: bool = False
        self.last_routed_experts: tp.Tensor | None = None
        gelu_approx = (
            "tanh"
            if config.hidden_act in {"gelu_pytorch_tanh", "gelu_new", "gelu_fast"}
            else "none"
        )
        self.gate = nn.Linear(
            config.hidden_size,
            config.num_experts,
            bias=config.moe_router_bias,
            device=device,
            dtype=dtype,
        )
        if config.moe_use_score_bias:
            self.gate.e_score_correction_bias = nn.Parameter(
                tp.zeros(config.num_experts, device=device, dtype=dtype)
            )
        self.experts = nn.ModuleList(
            []
            if empty_experts
            else [
                GenericTrainingMLP(
                    config.hidden_size,
                    config.moe_intermediate_size,
                    uses_gelu=config.uses_gelu,
                    gelu_approximate=gelu_approx,
                    swiglu_limit=config.swiglu_limit,
                    swiglu_alpha=config.swiglu_alpha,
                    bias=config.moe_expert_bias,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(config.num_experts)
            ]
        )
        if config.shared_expert_intermediate_size > 0:
            self.shared_expert: GenericTrainingMLP | None = GenericTrainingMLP(
                config.hidden_size,
                config.shared_expert_intermediate_size,
                uses_gelu=config.uses_gelu,
                gelu_approximate=gelu_approx,
                device=device,
                dtype=dtype,
            )
            if config.shared_expert_gate:
                self.shared_expert_gate: nn.Linear | None = nn.Linear(
                    config.hidden_size, 1, bias=False, device=device, dtype=dtype
                )
            else:
                self.shared_expert_gate = None
        else:
            self.shared_expert = None
            self.shared_expert_gate = None

    def shard_for_ep(self, group) -> None:
        """Partition routed experts across ``group`` for expert parallelism."""
        from megatrain.moe import _group_rank, _group_size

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
        self._packed_w_gate_up = None
        self._packed_w_down = None

    def pack_frozen_experts(self) -> bool:
        """Pack frozen expert base weights into contiguous 3D buffers for ``F.grouped_mm``.

        Rebinds each expert's base ``nn.Linear.weight`` to a zero-copy slice view of the
        packed 3D tensor so steady-state VRAM overhead is exactly 0 bytes while eliminating
        the 160-expert Python dispatch loop on CUDA.
        """
        if (
            self.uses_gelu
            or self.swiglu_limit > 0.0
            or self.moe_expert_bias
            or self.local_experts < 2
        ):
            return False

        def _base_linear(proj: Any) -> nn.Linear | None:
            if isinstance(proj, nn.Linear):
                return proj
            base = getattr(proj, "base", None)
            if isinstance(base, nn.Linear):
                return base
            return None

        gate_linears: list[nn.Linear] = []
        up_linears: list[nn.Linear] = []
        down_linears: list[nn.Linear] = []
        for exp in self.experts:
            g_l = _base_linear(exp.gate_proj)
            u_l = _base_linear(exp.up_proj)
            d_l = _base_linear(exp.down_proj)
            if g_l is None or u_l is None or d_l is None:
                return False
            if g_l.bias is not None or u_l.bias is not None or d_l.bias is not None:
                return False
            if g_l.weight.requires_grad or u_l.weight.requires_grad or d_l.weight.requires_grad:
                return False
            gate_linears.append(g_l)
            up_linears.append(u_l)
            down_linears.append(d_l)

        with tp.no_grad():
            inter = int(gate_linears[0].weight.shape[0])
            w_gu = (
                tp.stack(
                    [
                        tp.cat((g.weight.detach(), u.weight.detach()), dim=0)
                        for g, u in zip(gate_linears, up_linears, strict=True)
                    ]
                )
                .transpose(1, 2)
                .contiguous()
            )
            w_dn = tp.stack([d.weight.detach() for d in down_linears]).transpose(1, 2).contiguous()
            # Rebind each frozen base weight to a zero-copy slice view so the scattered
            # per-expert tensors can be freed immediately (0 bytes steady-state overhead).
            for idx in range(self.local_experts):
                gate_linears[idx].weight = nn.Parameter(
                    w_gu[idx, :, :inter].t(), requires_grad=False
                )
                up_linears[idx].weight = nn.Parameter(w_gu[idx, :, inter:].t(), requires_grad=False)
                down_linears[idx].weight = nn.Parameter(w_dn[idx].t(), requires_grad=False)

        self._packed_w_gate_up = w_gu
        self._packed_w_down = w_dn
        return True

    def pack_frozen_experts_quantized(
        self,
        quant_mode: str = "w4a16",
        *,
        group_size: int = 128,
    ) -> bool:
        """Pack frozen expert bases into compact 3D quantized CUDA-ready buffers (W4A16 or FP8).

        Releases all scattered per-expert BF16 base weights immediately after packing so
        15B MoE models fit comfortably inside a single 22.5 GB L4 / 24 GB RTX 3090 with
        full ``F.grouped_mm`` Tensor Core throughput.
        """
        qmode = quant_mode.lower().strip()
        if qmode not in ("w4a16", "fp8"):
            raise ValueError(f"Unsupported quantized MoE mode: {quant_mode!r}")
        if (
            self.uses_gelu
            or self.swiglu_limit > 0.0
            or self.moe_expert_bias
            or self.local_experts < 2
        ):
            return False

        from megatrain.moe import quantize_3d_fp8, quantize_3d_w4a16

        def _base_linear(proj: Any) -> nn.Linear | None:
            if isinstance(proj, nn.Linear):
                return proj
            base = getattr(proj, "base", None)
            if isinstance(base, nn.Linear):
                return base
            return None

        gate_linears: list[nn.Linear] = []
        up_linears: list[nn.Linear] = []
        down_linears: list[nn.Linear] = []
        for exp in self.experts:
            g_l = _base_linear(exp.gate_proj)
            u_l = _base_linear(exp.up_proj)
            d_l = _base_linear(exp.down_proj)
            if g_l is None or u_l is None or d_l is None:
                return False
            if g_l.bias is not None or u_l.bias is not None or d_l.bias is not None:
                return False
            if g_l.weight.requires_grad or u_l.weight.requires_grad or d_l.weight.requires_grad:
                return False
            gate_linears.append(g_l)
            up_linears.append(u_l)
            down_linears.append(d_l)

        with tp.no_grad():
            w_gu = (
                tp.stack(
                    [
                        tp.cat((g.weight.detach(), u.weight.detach()), dim=0)
                        for g, u in zip(gate_linears, up_linears, strict=True)
                    ]
                )
                .transpose(1, 2)
                .contiguous()
            )
            w_dn = tp.stack([d.weight.detach() for d in down_linears]).transpose(1, 2).contiguous()

            orig_dev = w_gu.device
            # Accelerate quantization on CUDA when available (~250x faster than CPU for 15B+ MoE)
            q_dev = (
                tp.device("cuda")
                if (orig_dev.type == "cpu" and tp.cuda.is_available())
                else orig_dev
            )
            if q_dev != orig_dev:
                w_gu = w_gu.to(q_dev)
                w_dn = w_dn.to(q_dev)

            if qmode == "w4a16":
                q_gu, s_gu = quantize_3d_w4a16(w_gu, group_size=group_size)
                q_dn, s_dn = quantize_3d_w4a16(w_dn, group_size=group_size)
                if q_dev != orig_dev:
                    q_gu, s_gu = q_gu.to(orig_dev), s_gu.to(orig_dev)
                    q_dn, s_dn = q_dn.to(orig_dev), s_dn.to(orig_dev)
                self.register_buffer("_packed_w4_gu", q_gu)
                self.register_buffer("_packed_w4_s_gu", s_gu)
                self.register_buffer("_packed_w4_dn", q_dn)
                self.register_buffer("_packed_w4_s_dn", s_dn)
                self._packed_w4_group_size = int(group_size)
            else:
                fp8_gu, s_gu = quantize_3d_fp8(w_gu)
                fp8_dn, s_dn = quantize_3d_fp8(w_dn)
                if q_dev != orig_dev:
                    fp8_gu, s_gu = fp8_gu.to(orig_dev), s_gu.to(orig_dev)
                    fp8_dn, s_dn = fp8_dn.to(orig_dev), s_dn.to(orig_dev)
                self.register_buffer("_packed_fp8_gu", fp8_gu)
                self.register_buffer("_packed_fp8_s_gu", s_gu)
                self.register_buffer("_packed_fp8_dn", fp8_dn)
                self.register_buffer("_packed_fp8_s_dn", s_dn)

            del w_gu, w_dn
            if q_dev.type == "cuda" and orig_dev.type == "cpu":
                tp.cuda.empty_cache()
            empty_dev = gate_linears[0].weight.device
            empty_dt = gate_linears[0].weight.dtype
            for idx in range(self.local_experts):
                gate_linears[idx].weight = nn.Parameter(
                    tp.empty((0,), dtype=empty_dt, device=empty_dev), requires_grad=False
                )
                up_linears[idx].weight = nn.Parameter(
                    tp.empty((0,), dtype=empty_dt, device=empty_dev), requires_grad=False
                )
                down_linears[idx].weight = nn.Parameter(
                    tp.empty((0,), dtype=empty_dt, device=empty_dev), requires_grad=False
                )

        self._packed_w_gate_up = None
        self._packed_w_down = None
        self._packed_base_quant = qmode
        return True

    def init_packed_lora(
        self,
        *,
        rank: int,
        scaling: float,
        device: Any,
        dtype: Any,
        adapter_state: Any | None = None,
        moe_prefix: str = "",
    ) -> bool:
        """Initialize 3D packed LoRA parameters on ``device`` without per-expert Linears."""
        from tensorplay.nn import init as nn_init

        e_cnt = int(self.local_experts)
        h_dim = int(self.hidden_size)
        i_dim = int(self.moe_intermediate_size)
        r = int(rank)
        with tp.no_grad():
            a_g = tp.empty((e_cnt, r, h_dim), device=device, dtype=dtype)
            a_u = tp.empty((e_cnt, r, h_dim), device=device, dtype=dtype)
            a_d = tp.empty((e_cnt, r, i_dim), device=device, dtype=dtype)
            for idx in range(e_cnt):
                nn_init.kaiming_uniform_(a_g[idx], a=5**0.5)
                nn_init.kaiming_uniform_(a_u[idx], a=5**0.5)
                nn_init.kaiming_uniform_(a_d[idx], a=5**0.5)
            a_gu = tp.cat((a_g.transpose(1, 2), a_u.transpose(1, 2)), dim=-1).contiguous()
            a_d_t = a_d.transpose(1, 2).contiguous()
            self.packed_lora_A_gu = nn.Parameter(a_gu, requires_grad=True)
            self.packed_lora_B_g = nn.Parameter(
                tp.zeros((e_cnt, r, i_dim), device=device, dtype=dtype), requires_grad=True
            )
            self.packed_lora_B_u = nn.Parameter(
                tp.zeros((e_cnt, r, i_dim), device=device, dtype=dtype), requires_grad=True
            )
            self.packed_lora_A_d = nn.Parameter(a_d_t, requires_grad=True)
            self.packed_lora_B_d = nn.Parameter(
                tp.zeros((e_cnt, r, h_dim), device=device, dtype=dtype), requires_grad=True
            )
        self._packed_adapter_kind = "lora"
        self._packed_adapter_scaling = float(scaling)
        self._packed_adapter_rank = r
        if adapter_state is not None and hasattr(adapter_state, "packed_moes"):
            adapter_state.packed_moes[moe_prefix] = self
        return True

    def pack_experts_and_adapters(
        self,
        *,
        pack_adapters: bool = True,
        adapter_state: Any | None = None,
        moe_prefix: str = "",
        base_quant: str | None = None,
        group_size: int = 128,
    ) -> bool:
        """Pack frozen expert bases (BF16/FP8/W4A16) and optional LoRA/DoRA adapters into 3D.

        Eliminates 160-way ``tp.stack`` / ``unstack`` autograd overhead and shrinks MoE adapter
        optimizer state from ``O(3 * E)`` tiny scattered tensors to 5–8 contiguous 3D parameters,
        while preserving 100% PEFT-compatible export via :meth:`export_packed_adapter_state`.
        """
        if base_quant is not None:
            if not self.pack_frozen_experts_quantized(base_quant, group_size=group_size):
                return False
        else:
            if not self.pack_frozen_experts():
                return False
        if not pack_adapters:
            return True
        from megatrain.lora.base import LoRALinear
        from megatrain.lora.dora import DoRALinear

        e0 = self.experts[0]
        if not isinstance(e0.gate_proj, (LoRALinear, DoRALinear)):
            return True
        if base_quant is None and e0.gate_proj.lora_A.device.type != "cuda":
            return True
        is_dora = isinstance(e0.gate_proj, DoRALinear)
        if base_quant is not None and is_dora:
            return True
        cls_exp = DoRALinear if is_dora else LoRALinear
        if not all(
            isinstance(p, cls_exp)
            and isinstance(p.base, nn.Linear)
            and p.dropout is None
            and p.base.bias is None
            for e in self.experts
            for p in (e.gate_proj, e.up_proj, e.down_proj)
        ):
            return True

        g_projs = [e.gate_proj for e in self.experts]
        u_projs = [e.up_proj for e in self.experts]
        d_projs = [e.down_proj for e in self.experts]
        rank = int(g_projs[0].lora_A.shape[0])
        scaling = float(g_projs[0].scaling)
        if any(
            int(p.lora_A.shape[0]) != rank or float(p.scaling) != scaling
            for p in (*g_projs, *u_projs, *d_projs)
        ):
            return True

        with tp.no_grad():
            # A_gu: [E, H, 2*r], B_g/B_u: [E, r, I], A_d: [E, I, r], B_d: [E, r, H]
            a_g = tp.stack([p.lora_A.detach() for p in g_projs]).transpose(1, 2)  # [E, H, r]
            a_u = tp.stack([p.lora_A.detach() for p in u_projs]).transpose(1, 2)  # [E, H, r]
            a_gu = tp.cat((a_g, a_u), dim=-1).contiguous()
            b_g = tp.stack([p.lora_B.detach() for p in g_projs]).transpose(1, 2).contiguous()
            b_u = tp.stack([p.lora_B.detach() for p in u_projs]).transpose(1, 2).contiguous()
            a_d = tp.stack([p.lora_A.detach() for p in d_projs]).transpose(1, 2).contiguous()
            b_d = tp.stack([p.lora_B.detach() for p in d_projs]).transpose(1, 2).contiguous()

            self.packed_lora_A_gu = nn.Parameter(a_gu, requires_grad=True)
            self.packed_lora_B_g = nn.Parameter(b_g, requires_grad=True)
            self.packed_lora_B_u = nn.Parameter(b_u, requires_grad=True)
            self.packed_lora_A_d = nn.Parameter(a_d, requires_grad=True)
            self.packed_lora_B_d = nn.Parameter(b_d, requires_grad=True)

            if is_dora:
                self.packed_dora_mag_g = nn.Parameter(
                    tp.stack([p.magnitude.detach() for p in g_projs]).contiguous(),
                    requires_grad=True,
                )
                self.packed_dora_mag_u = nn.Parameter(
                    tp.stack([p.magnitude.detach() for p in u_projs]).contiguous(),
                    requires_grad=True,
                )
                self.packed_dora_mag_d = nn.Parameter(
                    tp.stack([p.magnitude.detach() for p in d_projs]).contiguous(),
                    requires_grad=True,
                )
                self._packed_base_norm_sq_g = (
                    tp.stack([p._base_weight_norm_sq.detach() for p in g_projs])
                    .to(tp.float32)
                    .contiguous()
                )
                self._packed_base_norm_sq_u = (
                    tp.stack([p._base_weight_norm_sq.detach() for p in u_projs])
                    .to(tp.float32)
                    .contiguous()
                )
                self._packed_base_norm_sq_d = (
                    tp.stack([p._base_weight_norm_sq.detach() for p in d_projs])
                    .to(tp.float32)
                    .contiguous()
                )

            # Freeze & release old scattered per-expert adapter storage so optimizer/backward/VRAM
            # only hold the 5–8 contiguous 3D packed parameters.
            empty_dev = g_projs[0].lora_A.device
            empty_dt = g_projs[0].lora_A.dtype
            for p in (*g_projs, *u_projs, *d_projs):
                p.lora_A = nn.Parameter(
                    tp.empty((0,), dtype=empty_dt, device=empty_dev), requires_grad=False
                )
                p.lora_B = nn.Parameter(
                    tp.empty((0,), dtype=empty_dt, device=empty_dev), requires_grad=False
                )
                if is_dora:
                    p.magnitude = nn.Parameter(
                        tp.empty((0,), dtype=empty_dt, device=empty_dev), requires_grad=False
                    )

        self._packed_adapter_kind = "dora" if is_dora else "lora"
        self._packed_adapter_scaling = scaling
        self._packed_adapter_rank = rank

        if adapter_state is not None and hasattr(adapter_state, "layers"):
            prefix_dot = f"{moe_prefix}.experts." if moe_prefix else "experts."
            for key in [k for k in list(adapter_state.layers) if k.startswith(prefix_dot)]:
                del adapter_state.layers[key]
            if hasattr(adapter_state, "packed_moes"):
                adapter_state.packed_moes[moe_prefix] = self
        return True

    def packed_adapter_param_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Return ``(a_and_mag_params, b_params)`` for LoRA+ / DoRA optimizers."""
        if self._packed_adapter_kind is None:
            return [], []
        assert self.packed_lora_A_gu is not None and self.packed_lora_A_d is not None
        assert (
            self.packed_lora_B_g is not None
            and self.packed_lora_B_u is not None
            and self.packed_lora_B_d is not None
        )
        a_group: list[nn.Parameter] = [self.packed_lora_A_gu, self.packed_lora_A_d]
        if self._packed_adapter_kind == "dora":
            assert (
                self.packed_dora_mag_g is not None
                and self.packed_dora_mag_u is not None
                and self.packed_dora_mag_d is not None
            )
            a_group.extend((self.packed_dora_mag_g, self.packed_dora_mag_u, self.packed_dora_mag_d))
        b_group: list[nn.Parameter] = [
            self.packed_lora_B_g,
            self.packed_lora_B_u,
            self.packed_lora_B_d,
        ]
        return a_group, b_group

    def export_packed_adapter_state(self, moe_prefix: str) -> dict[str, tp.Tensor]:
        """Slice contiguous 3D packed MoE adapters back into standard PEFT-compatible keys."""
        if self._packed_adapter_kind is None:
            return {}
        assert self.packed_lora_A_gu is not None and self.packed_lora_A_d is not None
        assert (
            self.packed_lora_B_g is not None
            and self.packed_lora_B_u is not None
            and self.packed_lora_B_d is not None
        )
        out: dict[str, tp.Tensor] = {}
        r = self._packed_adapter_rank
        p_base = f"{moe_prefix}.experts" if moe_prefix else "experts"
        is_dora = self._packed_adapter_kind == "dora"
        for local_idx in range(self.local_experts):
            e_idx = self.expert_start + local_idx
            ep = f"{p_base}.{e_idx}"
            out[f"{ep}.gate_proj.lora_A.default.weight"] = (
                self.packed_lora_A_gu.data[local_idx, :, :r].t().contiguous()
            )
            out[f"{ep}.gate_proj.lora_B.default.weight"] = (
                self.packed_lora_B_g.data[local_idx].t().contiguous()
            )
            out[f"{ep}.up_proj.lora_A.default.weight"] = (
                self.packed_lora_A_gu.data[local_idx, :, r:].t().contiguous()
            )
            out[f"{ep}.up_proj.lora_B.default.weight"] = (
                self.packed_lora_B_u.data[local_idx].t().contiguous()
            )
            out[f"{ep}.down_proj.lora_A.default.weight"] = (
                self.packed_lora_A_d.data[local_idx].t().contiguous()
            )
            out[f"{ep}.down_proj.lora_B.default.weight"] = (
                self.packed_lora_B_d.data[local_idx].t().contiguous()
            )
            if is_dora:
                assert (
                    self.packed_dora_mag_g is not None
                    and self.packed_dora_mag_u is not None
                    and self.packed_dora_mag_d is not None
                )
                out[f"{ep}.gate_proj.lora_magnitude_vector.default.weight"] = (
                    self.packed_dora_mag_g.data[local_idx].contiguous()
                )
                out[f"{ep}.up_proj.lora_magnitude_vector.default.weight"] = (
                    self.packed_dora_mag_u.data[local_idx].contiguous()
                )
                out[f"{ep}.down_proj.lora_magnitude_vector.default.weight"] = (
                    self.packed_dora_mag_d.data[local_idx].contiguous()
                )
        return out

    def load_packed_adapter_state(
        self,
        moe_prefix: str,
        weights: Any,
        *,
        strict: bool = True,
    ) -> int:
        """Restore standard PEFT-named LoRA/DoRA tensors back into 3D packed MoE parameters."""
        if self._packed_adapter_kind is None:
            return 0
        assert self.packed_lora_A_gu is not None and self.packed_lora_A_d is not None
        assert (
            self.packed_lora_B_g is not None
            and self.packed_lora_B_u is not None
            and self.packed_lora_B_d is not None
        )
        r = self._packed_adapter_rank
        p_base = f"{moe_prefix}.experts" if moe_prefix else "experts"
        is_dora = self._packed_adapter_kind == "dora"
        loaded = 0
        missing: list[str] = []
        with tp.no_grad():
            for local_idx in range(self.local_experts):
                e_idx = self.expert_start + local_idx
                ep = f"{p_base}.{e_idx}"
                entries = [
                    (
                        f"{ep}.gate_proj.lora_A.default.weight",
                        self.packed_lora_A_gu,
                        (local_idx, slice(None), slice(0, r)),
                        True,
                    ),
                    (
                        f"{ep}.gate_proj.lora_B.default.weight",
                        self.packed_lora_B_g,
                        (local_idx,),
                        True,
                    ),
                    (
                        f"{ep}.up_proj.lora_A.default.weight",
                        self.packed_lora_A_gu,
                        (local_idx, slice(None), slice(r, 2 * r)),
                        True,
                    ),
                    (
                        f"{ep}.up_proj.lora_B.default.weight",
                        self.packed_lora_B_u,
                        (local_idx,),
                        True,
                    ),
                    (
                        f"{ep}.down_proj.lora_A.default.weight",
                        self.packed_lora_A_d,
                        (local_idx,),
                        True,
                    ),
                    (
                        f"{ep}.down_proj.lora_B.default.weight",
                        self.packed_lora_B_d,
                        (local_idx,),
                        True,
                    ),
                ]
                if is_dora:
                    assert (
                        self.packed_dora_mag_g is not None
                        and self.packed_dora_mag_u is not None
                        and self.packed_dora_mag_d is not None
                    )
                    entries.extend(
                        [
                            (
                                f"{ep}.gate_proj.lora_magnitude_vector.default.weight",
                                self.packed_dora_mag_g,
                                (local_idx,),
                                False,
                            ),
                            (
                                f"{ep}.up_proj.lora_magnitude_vector.default.weight",
                                self.packed_dora_mag_u,
                                (local_idx,),
                                False,
                            ),
                            (
                                f"{ep}.down_proj.lora_magnitude_vector.default.weight",
                                self.packed_dora_mag_d,
                                (local_idx,),
                                False,
                            ),
                        ]
                    )
                for key, param, idx_spec, do_t in entries:
                    val = weights.get(key)
                    if val is None:
                        missing.append(key)
                        continue
                    src = val.t() if do_t else val
                    param.data[idx_spec].copy_(src.to(device=param.device, dtype=param.dtype))
                    loaded += 1
        if strict and missing:
            raise ValueError(f"Packed MoE adapter state missing {len(missing)} keys: {missing[:4]}")
        return loaded

    @staticmethod
    def _packed_dora_scale(
        a_ehr: tp.Tensor,
        b_eri: tp.Tensor,
        mag_ei: tp.Tensor,
        base_sq_ei: tp.Tensor,
        w_base_ehi: tp.Tensor,
        scaling: float,
    ) -> tp.Tensor:
        """Zero-stack batched low-rank DoRA ``magnitude / ||W + s BA||_2`` for 3D adapters."""
        with tp.no_grad():
            a_erh = a_ehr.detach().transpose(1, 2)  # [E, r, in]
            aw = tp.bmm(a_erh.to(w_base_ehi.dtype), w_base_ehi).to(tp.float32)  # [E, r, out]
            a_f = a_erh.to(tp.float32)
            b_f = b_eri.detach().to(tp.float32)  # [E, r, out]
            aa_t = tp.bmm(a_f, a_f.transpose(1, 2))  # [E, r, r]
            cross = (b_f * aw).sum(dim=1)  # [E, out]
            delta_sq = (tp.bmm(aa_t, b_f) * b_f).sum(dim=1)  # [E, out]
            denom = (
                (
                    base_sq_ei.to(device=b_f.device, dtype=tp.float32)
                    + (2.0 * scaling) * cross
                    + (scaling * scaling) * delta_sq
                )
                .clamp(min=1.0e-12)
                .sqrt()
            )
        return mag_ei / denom.to(mag_ei.dtype)

    def _classify_grouped_cuda_mode(self) -> str | None:
        """Detect which fused CUDA Grouped-GEMM kernel path applies to ``self.experts``."""
        if (
            self.uses_gelu
            or self.swiglu_limit > 0.0
            or self.moe_expert_bias
            or self.local_experts < 2
        ):
            return None
        if self._packed_base_quant == "w4a16" and getattr(self, "_packed_w4_gu", None) is not None:
            return (
                "lora_packed_3d_w4a16"
                if self._packed_adapter_kind == "lora"
                else "plain_frozen_w4a16"
            )
        if self._packed_base_quant == "fp8" and getattr(self, "_packed_fp8_gu", None) is not None:
            return (
                "lora_packed_3d_fp8" if self._packed_adapter_kind == "lora" else "plain_frozen_fp8"
            )
        if (
            self._packed_adapter_kind is not None
            and self._packed_w_gate_up is not None
            and self._packed_w_down is not None
        ):
            return "dora_packed_3d" if self._packed_adapter_kind == "dora" else "lora_packed_3d"
        from megatrain.lora.base import LoRALinear
        from megatrain.lora.dora import DoRALinear

        e0 = self.experts[0]
        if (
            isinstance(e0.gate_proj, nn.Linear)
            and isinstance(e0.up_proj, nn.Linear)
            and isinstance(e0.down_proj, nn.Linear)
            and all(
                isinstance(e.gate_proj, nn.Linear)
                and isinstance(e.up_proj, nn.Linear)
                and isinstance(e.down_proj, nn.Linear)
                for e in self.experts
            )
        ):
            any_grad = any(
                e.gate_proj.weight.requires_grad
                or e.up_proj.weight.requires_grad
                or e.down_proj.weight.requires_grad
                for e in self.experts
            )
            return "plain_trainable" if any_grad else "plain_frozen"
        if isinstance(e0.gate_proj, (LoRALinear, DoRALinear)):
            is_dora = isinstance(e0.gate_proj, DoRALinear)
            cls_expected = DoRALinear if is_dora else LoRALinear
            if all(
                isinstance(p, cls_expected)
                and isinstance(p.base, nn.Linear)
                and p.dropout is None
                and p.base.bias is None
                for e in self.experts
                for p in (e.gate_proj, e.up_proj, e.down_proj)
            ):
                return "dora_grouped" if is_dora else "lora_grouped"
        return None

    @staticmethod
    def _batched_dora_scale(
        projs: Sequence[Any],
        w_base_ehi: tp.Tensor,
    ) -> tp.Tensor:
        """Compute low-rank DoRA ``magnitude / ||W + s BA||_2`` for E experts in 2 bmm calls."""
        a_stack = tp.stack([p.lora_A.detach() for p in projs])  # [E, r, in]
        b_f = tp.stack([p.lora_B.detach() for p in projs]).to(tp.float32)  # [E, out, r]
        mag = tp.stack([p.magnitude for p in projs])  # [E, out] (requires_grad!)
        base_sq = tp.stack([p._base_weight_norm_sq for p in projs]).to(
            device=b_f.device, dtype=tp.float32
        )
        s = float(projs[0].scaling)
        with tp.no_grad():
            # w_base_ehi is [E, in, out]; A @ W_T -> [E, r, out]
            aw = tp.bmm(a_stack.to(w_base_ehi.dtype), w_base_ehi).to(tp.float32)
            a_f = a_stack.to(tp.float32)
            aa_t = tp.bmm(a_f, a_f.transpose(1, 2))  # [E, r, r]
            cross = (b_f * aw.transpose(1, 2)).sum(dim=-1)  # [E, out]
            delta_sq = (tp.bmm(b_f, aa_t) * b_f).sum(dim=-1)  # [E, out]
            denom = (base_sq + (2.0 * s) * cross + (s * s) * delta_sq).clamp(min=1.0e-12).sqrt()
        return mag / denom.to(mag.dtype)

    def _forward_grouped_cuda(
        self,
        mode: str,
        x_sorted: tp.Tensor,
        local_sorted_e: tp.Tensor,
        local_offs: tp.Tensor,
        local_counts: tp.Tensor | None = None,
    ) -> tp.Tensor:
        from megatrain.moe import (
            _get_triton_grouped_scale,
            _GroupedMM,
            _GroupedMMFrozenFP8Weight,
            _GroupedMMFrozenW4A16Weight,
            _GroupedMMFrozenWeight,
            _GroupedRowScale,
            dequantize_3d_fp8,
            dequantize_3d_w4a16,
        )

        use_triton_scale = _get_triton_grouped_scale() is not None
        grad_on = tp.is_grad_enabled()

        def _mm_train(x_in: tp.Tensor, w_in: tp.Tensor) -> tp.Tensor:
            return (
                _GroupedMM.apply(x_in, w_in, local_offs)
                if grad_on
                else F.grouped_mm(x_in, w_in, local_offs)
            )

        dtype = x_sorted.dtype
        if mode in (
            "plain_frozen_w4a16",
            "lora_packed_3d_w4a16",
            "plain_frozen_fp8",
            "lora_packed_3d_fp8",
        ):
            # Active-expert sparse compaction during no-grad decode/rollout:
            # When only a small subset of E experts received tokens (e.g. 16/160 at B=1),
            # dequantize & GEMM ONLY active experts (5x-10x less HBM traffic, bit-identical).
            active_e: tp.Tensor | None = None
            eff_offs = local_offs
            if (
                (not grad_on)
                and local_counts is not None
                and int(x_sorted.shape[0]) <= self.local_experts * 4
            ):
                nz = local_counts.nonzero().reshape(-1)
                if 0 < int(nz.shape[0]) < self.local_experts:
                    active_e = nz
                    eff_offs = local_counts.index_select(0, active_e).cumsum(0).to(tp.int32)

            def _sel(t: tp.Tensor) -> tp.Tensor:
                return t.index_select(0, active_e) if active_e is not None else t

            def _mm_eff(x_in: tp.Tensor, w_in: tp.Tensor) -> tp.Tensor:
                return (
                    _GroupedMM.apply(x_in, w_in, eff_offs)
                    if grad_on
                    else F.grouped_mm(x_in, _sel(w_in), eff_offs)
                )

            if "w4a16" in mode:
                q_gu = self._packed_w4_gu
                s_gu = self._packed_w4_s_gu
                q_dn = self._packed_w4_dn
                s_dn = self._packed_w4_s_dn
                gs = self._packed_w4_group_size
                if grad_on:
                    gu_base = _GroupedMMFrozenW4A16Weight.apply(x_sorted, q_gu, s_gu, eff_offs, gs)
                else:
                    w_tmp = dequantize_3d_w4a16(_sel(q_gu), _sel(s_gu), group_size=gs, dtype=dtype)
                    gu_base = F.grouped_mm(x_sorted, w_tmp, eff_offs)
                    del w_tmp
            else:
                fp8_gu = self._packed_fp8_gu
                s_gu = self._packed_fp8_s_gu
                fp8_dn = self._packed_fp8_dn
                s_dn = self._packed_fp8_s_dn
                if grad_on:
                    gu_base = _GroupedMMFrozenFP8Weight.apply(x_sorted, fp8_gu, s_gu, eff_offs)
                else:
                    w_tmp = dequantize_3d_fp8(_sel(fp8_gu), _sel(s_gu), dtype=dtype)
                    gu_base = F.grouped_mm(x_sorted, w_tmp, eff_offs)
                    del w_tmp

            g_base, u_base = gu_base.chunk(2, dim=-1)
            if mode.startswith("lora_packed_3d"):
                assert self.packed_lora_A_gu is not None and self.packed_lora_A_d is not None
                assert (
                    self.packed_lora_B_g is not None
                    and self.packed_lora_B_u is not None
                    and self.packed_lora_B_d is not None
                )
                s = self._packed_adapter_scaling
                x_a = x_sorted.to(self.packed_lora_A_gu.dtype)
                h_gu = _mm_eff(x_a, self.packed_lora_A_gu)
                h_g, h_u = h_gu.chunk(2, dim=-1)
                g_out = g_base + (_mm_eff(h_g.contiguous(), self.packed_lora_B_g) * s).to(dtype)
                u_out = u_base + (_mm_eff(h_u.contiguous(), self.packed_lora_B_u) * s).to(dtype)
                act = F.silu(g_out) * u_out
                if "w4a16" in mode:
                    if grad_on:
                        d_base = _GroupedMMFrozenW4A16Weight.apply(act, q_dn, s_dn, eff_offs, gs)
                    else:
                        w_tmp = dequantize_3d_w4a16(
                            _sel(q_dn), _sel(s_dn), group_size=gs, dtype=dtype
                        )
                        d_base = F.grouped_mm(act, w_tmp, eff_offs)
                        del w_tmp
                else:
                    if grad_on:
                        d_base = _GroupedMMFrozenFP8Weight.apply(act, fp8_dn, s_dn, eff_offs)
                    else:
                        w_tmp = dequantize_3d_fp8(_sel(fp8_dn), _sel(s_dn), dtype=dtype)
                        d_base = F.grouped_mm(act, w_tmp, eff_offs)
                        del w_tmp
                act_a = act.to(self.packed_lora_A_d.dtype)
                d_delta = _mm_eff(_mm_eff(act_a, self.packed_lora_A_d), self.packed_lora_B_d) * s
                return d_base + d_delta.to(dtype)

            act = F.silu(g_base) * u_base
            if "w4a16" in mode:
                if grad_on:
                    return _GroupedMMFrozenW4A16Weight.apply(act, q_dn, s_dn, eff_offs, gs)
                w_tmp = dequantize_3d_w4a16(_sel(q_dn), _sel(s_dn), group_size=gs, dtype=dtype)
                out = F.grouped_mm(act, w_tmp, eff_offs)
                del w_tmp
                return out
            if grad_on:
                return _GroupedMMFrozenFP8Weight.apply(act, fp8_dn, s_dn, eff_offs)
            w_tmp = dequantize_3d_fp8(_sel(fp8_dn), _sel(s_dn), dtype=dtype)
            out = F.grouped_mm(act, w_tmp, eff_offs)
            del w_tmp
            return out

        if mode in ("plain_frozen", "plain_trainable"):
            if (
                mode == "plain_frozen"
                and self._packed_w_gate_up is not None
                and self._packed_w_down is not None
            ):
                w_gu = self._packed_w_gate_up.to(device=x_sorted.device, dtype=dtype)
                w_dn = self._packed_w_down.to(device=x_sorted.device, dtype=dtype)
            else:
                w_gu = (
                    tp.stack(
                        [
                            tp.cat((e.gate_proj.weight, e.up_proj.weight), dim=0)
                            for e in self.experts
                        ]
                    )
                    .transpose(1, 2)
                    .to(dtype)
                    .contiguous()
                )
                w_dn = (
                    tp.stack([e.down_proj.weight for e in self.experts])
                    .transpose(1, 2)
                    .to(dtype)
                    .contiguous()
                )
            if not grad_on:
                gu = F.grouped_mm(x_sorted, w_gu, local_offs)
                g_part, u_part = gu.chunk(2, dim=-1)
                act = F.silu(g_part) * u_part
                return F.grouped_mm(act, w_dn, local_offs)
            mm_fn = _GroupedMMFrozenWeight.apply if mode == "plain_frozen" else _GroupedMM.apply
            gu = mm_fn(x_sorted, w_gu, local_offs)
            g_part, u_part = gu.chunk(2, dim=-1)
            act = F.silu(g_part) * u_part
            return mm_fn(act, w_dn, local_offs)

        if mode in ("lora_packed_3d", "dora_packed_3d"):
            assert self._packed_w_gate_up is not None and self._packed_w_down is not None
            assert self.packed_lora_A_gu is not None and self.packed_lora_A_d is not None
            assert (
                self.packed_lora_B_g is not None
                and self.packed_lora_B_u is not None
                and self.packed_lora_B_d is not None
            )
            w_gu = self._packed_w_gate_up.to(device=x_sorted.device, dtype=dtype)
            w_dn = self._packed_w_down.to(device=x_sorted.device, dtype=dtype)
            s = self._packed_adapter_scaling
            r = self._packed_adapter_rank

            if (not grad_on) and mode == "lora_packed_3d":
                # Lossless BF16 direct F.grouped_mm skips empty experts with zero host-sync
                # and zero index_select copy.
                gu_base = F.grouped_mm(x_sorted, w_gu, local_offs)
                g_base, u_base = gu_base.chunk(2, dim=-1)
                x_a = x_sorted.to(self.packed_lora_A_gu.dtype)
                h_gu = F.grouped_mm(x_a, self.packed_lora_A_gu, local_offs)
                h_g, h_u = h_gu.chunk(2, dim=-1)
                g_out = g_base + (
                    F.grouped_mm(h_g.contiguous(), self.packed_lora_B_g, local_offs) * s
                ).to(dtype)
                u_out = u_base + (
                    F.grouped_mm(h_u.contiguous(), self.packed_lora_B_u, local_offs) * s
                ).to(dtype)
                act = F.silu(g_out) * u_out
                d_base = F.grouped_mm(act, w_dn, local_offs)
                act_a = act.to(self.packed_lora_A_d.dtype)
                d_delta = (
                    F.grouped_mm(
                        F.grouped_mm(act_a, self.packed_lora_A_d, local_offs),
                        self.packed_lora_B_d,
                        local_offs,
                    )
                    * s
                )
                return d_base + d_delta.to(dtype)

            gu_base = (
                _GroupedMMFrozenWeight.apply(x_sorted, w_gu, local_offs)
                if grad_on
                else F.grouped_mm(x_sorted, w_gu, local_offs)
            )
            g_base, u_base = gu_base.chunk(2, dim=-1)

            x_a = x_sorted.to(self.packed_lora_A_gu.dtype)
            h_gu = _mm_train(x_a, self.packed_lora_A_gu)
            h_g, h_u = h_gu.chunk(2, dim=-1)
            g_delta = _mm_train(h_g.contiguous(), self.packed_lora_B_g) * s
            u_delta = _mm_train(h_u.contiguous(), self.packed_lora_B_u) * s

            g_out = g_base + g_delta.to(dtype)
            u_out = u_base + u_delta.to(dtype)
            if mode == "dora_packed_3d":
                assert (
                    self.packed_dora_mag_g is not None
                    and self.packed_dora_mag_u is not None
                    and self.packed_dora_mag_d is not None
                )
                assert (
                    self._packed_base_norm_sq_g is not None
                    and self._packed_base_norm_sq_u is not None
                    and self._packed_base_norm_sq_d is not None
                )
                inter = int(g_base.shape[-1])
                scale_g = self._packed_dora_scale(
                    self.packed_lora_A_gu[:, :, :r],
                    self.packed_lora_B_g,
                    self.packed_dora_mag_g,
                    self._packed_base_norm_sq_g,
                    w_gu[:, :, :inter],
                    s,
                ).to(dtype)
                scale_u = self._packed_dora_scale(
                    self.packed_lora_A_gu[:, :, r:],
                    self.packed_lora_B_u,
                    self.packed_dora_mag_u,
                    self._packed_base_norm_sq_u,
                    w_gu[:, :, inter:],
                    s,
                ).to(dtype)
                if use_triton_scale and grad_on:
                    g_out = _GroupedRowScale.apply(g_out, scale_g, local_offs)
                    u_out = _GroupedRowScale.apply(u_out, scale_u, local_offs)
                else:
                    g_out = g_out * scale_g.index_select(0, local_sorted_e)
                    u_out = u_out * scale_u.index_select(0, local_sorted_e)

            act = F.silu(g_out) * u_out
            d_base = (
                _GroupedMMFrozenWeight.apply(act, w_dn, local_offs)
                if grad_on
                else F.grouped_mm(act, w_dn, local_offs)
            )
            act_a = act.to(self.packed_lora_A_d.dtype)
            d_delta = (
                _mm_train(
                    _mm_train(act_a, self.packed_lora_A_d),
                    self.packed_lora_B_d,
                )
                * s
            )
            y_sorted = d_base + d_delta.to(dtype)
            if mode == "dora_packed_3d":
                assert (
                    self.packed_dora_mag_d is not None and self._packed_base_norm_sq_d is not None
                )
                scale_d = self._packed_dora_scale(
                    self.packed_lora_A_d,
                    self.packed_lora_B_d,
                    self.packed_dora_mag_d,
                    self._packed_base_norm_sq_d,
                    w_dn,
                    s,
                ).to(dtype)
                if use_triton_scale and grad_on:
                    y_sorted = _GroupedRowScale.apply(y_sorted, scale_d, local_offs)
                else:
                    y_sorted = y_sorted * scale_d.index_select(0, local_sorted_e)
            return y_sorted

        # mode in ("lora_grouped", "dora_grouped"): frozen 3D base + stacked LoRA A/B fallback
        if self._packed_w_gate_up is not None and self._packed_w_down is not None:
            w_gu = self._packed_w_gate_up.to(device=x_sorted.device, dtype=dtype)
            w_dn = self._packed_w_down.to(device=x_sorted.device, dtype=dtype)
        else:
            w_gu = (
                tp.stack(
                    [
                        tp.cat(
                            (e.gate_proj.base.weight.detach(), e.up_proj.base.weight.detach()),
                            dim=0,
                        )
                        for e in self.experts
                    ]
                )
                .transpose(1, 2)
                .to(dtype)
                .contiguous()
            )
            w_dn = (
                tp.stack([e.down_proj.base.weight.detach() for e in self.experts])
                .transpose(1, 2)
                .to(dtype)
                .contiguous()
            )

        gu_base = _GroupedMMFrozenWeight.apply(x_sorted, w_gu, local_offs)
        g_base, u_base = gu_base.chunk(2, dim=-1)

        g_projs = [e.gate_proj for e in self.experts]
        u_projs = [e.up_proj for e in self.experts]
        d_projs = [e.down_proj for e in self.experts]
        s_g = float(g_projs[0].scaling)
        s_u = float(u_projs[0].scaling)
        s_d = float(d_projs[0].scaling)

        x_a = x_sorted.to(g_projs[0].lora_A.dtype)
        a_g = tp.stack([p.lora_A for p in g_projs]).transpose(1, 2).contiguous()  # [E, H, r]
        b_g = tp.stack([p.lora_B for p in g_projs]).transpose(1, 2).contiguous()  # [E, r, I]
        g_delta = _GroupedMM.apply(_GroupedMM.apply(x_a, a_g, local_offs), b_g, local_offs) * s_g

        a_u = tp.stack([p.lora_A for p in u_projs]).transpose(1, 2).contiguous()
        b_u = tp.stack([p.lora_B for p in u_projs]).transpose(1, 2).contiguous()
        u_delta = _GroupedMM.apply(_GroupedMM.apply(x_a, a_u, local_offs), b_u, local_offs) * s_u

        g_out = g_base + g_delta.to(dtype)
        u_out = u_base + u_delta.to(dtype)
        if mode == "dora_grouped":
            inter = int(g_base.shape[-1])
            scale_g = self._batched_dora_scale(g_projs, w_gu[:, :, :inter]).to(dtype)
            scale_u = self._batched_dora_scale(u_projs, w_gu[:, :, inter:]).to(dtype)
            g_out = g_out * scale_g.index_select(0, local_sorted_e)
            u_out = u_out * scale_u.index_select(0, local_sorted_e)

        act = F.silu(g_out) * u_out
        d_base = _GroupedMMFrozenWeight.apply(act, w_dn, local_offs)
        act_a = act.to(d_projs[0].lora_A.dtype)
        a_d = tp.stack([p.lora_A for p in d_projs]).transpose(1, 2).contiguous()  # [E, I, r]
        b_d = tp.stack([p.lora_B for p in d_projs]).transpose(1, 2).contiguous()  # [E, r, H]
        d_delta = _GroupedMM.apply(_GroupedMM.apply(act_a, a_d, local_offs), b_d, local_offs) * s_d
        y_sorted = d_base + d_delta.to(dtype)
        if mode == "dora_grouped":
            scale_d = self._batched_dora_scale(d_projs, w_dn).to(dtype)
            y_sorted = y_sorted * scale_d.index_select(0, local_sorted_e)
        return y_sorted

    def forward(
        self,
        hidden: tp.Tensor,
        *,
        routed_experts: tp.Tensor | None = None,
        record_routing: bool = False,
    ) -> tp.Tensor:
        batch, seq_len, width = hidden.shape
        flat = hidden.reshape(-1, width)
        tokens = int(flat.shape[0])
        if self.group is not None and self.world > 1:
            from megatrain.moe import _AllReduceSum, _ExpertGateLinear, _SumGradAcrossGroup

            routed_input = _SumGradAcrossGroup.apply(flat, self.group)
            router_logits = _ExpertGateLinear.apply(routed_input, self.gate.weight, self.group)
            if self.gate.bias is not None:
                router_logits = router_logits + self.gate.bias
        else:
            router_logits = self.gate(flat)
        score_bias = getattr(self.gate, "e_score_correction_bias", None)

        def _select_topk(scores_t: tp.Tensor, choice_t: tp.Tensor) -> tuple[tp.Tensor, tp.Tensor]:
            g_cnt = self.num_expert_groups
            if g_cnt > 1 and self.num_experts % g_cnt == 0 and self.top_k % g_cnt == 0:
                per_g = self.num_experts // g_cnt
                k_per_g = self.top_k // g_cnt
                grouped = choice_t.reshape(-1, g_cnt, per_g)
                _, local_ids = tp.topk(grouped, k_per_g, dim=-1)
                offsets = (
                    tp.arange(g_cnt, device=choice_t.device, dtype=local_ids.dtype) * per_g
                ).reshape(1, g_cnt, 1)
                ids = (local_ids + offsets).reshape(-1, self.top_k)
                return scores_t.gather(-1, ids), ids
            _, ids = tp.topk(choice_t, self.top_k, dim=-1)
            return scores_t.gather(-1, ids), ids

        if self.scoring_func == "sigmoid":
            scores = tp.sigmoid(router_logits.float())
            if routed_experts is not None:
                from megatrain.moe import _resolve_replay_indices

                _, topk_ids = _resolve_replay_indices(
                    scores,
                    routed_experts,
                    top_k=self.top_k,
                    num_experts=self.num_experts,
                )
                topk_weights = scores.gather(-1, topk_ids)
            else:
                choice = scores + score_bias.float() if score_bias is not None else scores
                topk_weights, topk_ids = _select_topk(scores, choice)
        else:
            probs = tp.softmax(router_logits.float(), dim=-1)
            if routed_experts is not None:
                from megatrain.moe import _resolve_replay_indices

                topk_weights, topk_ids = _resolve_replay_indices(
                    probs,
                    routed_experts,
                    top_k=self.top_k,
                    num_experts=self.num_experts,
                    normalize=False,
                )
            else:
                topk_weights, topk_ids = _select_topk(probs, probs)
        if self.norm_topk_prob:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        if record_routing or self.record_routing:
            self.last_routed_experts = topk_ids.detach().reshape(batch, seq_len, self.top_k)
        topk_weights = topk_weights.to(hidden.dtype)

        # Single-sort token permutation on GPU: eliminates 160x per-layer nonzero() syncs.
        flat_e = topk_ids.reshape(-1)
        flat_w = topk_weights.reshape(-1)
        order = tp.argsort(flat_e)
        sorted_e = flat_e.index_select(0, order)
        tok_ids = (tp.arange(tokens * self.top_k, device=flat.device) // self.top_k).index_select(
            0, order
        )
        sorted_w = flat_w.index_select(0, order)
        counts = tp.bincount(sorted_e, minlength=self.num_experts)
        offs = counts.cumsum(0)

        if self.world == 1:
            local_tok = tok_ids
            local_w = sorted_w
            local_sorted_e = sorted_e
            local_offs = offs.to(tp.int32)
            local_counts = counts
            has_local = tokens > 0
        else:
            s0 = int(offs[self.expert_start - 1].item()) if self.expert_start > 0 else 0
            e0 = int(offs[self.expert_start + self.local_experts - 1].item())
            has_local = e0 > s0
            if has_local:
                local_tok = tok_ids[s0:e0]
                local_w = sorted_w[s0:e0]
                local_sorted_e = sorted_e[s0:e0] - self.expert_start
                local_offs = (
                    offs[self.expert_start : self.expert_start + self.local_experts] - s0
                ).to(tp.int32)
                local_counts = counts[self.expert_start : self.expert_start + self.local_experts]
            else:
                local_tok = tok_ids[:0]
                local_w = sorted_w[:0]
                local_sorted_e = sorted_e[:0]
                local_offs = offs[: self.local_experts].to(tp.int32)
                local_counts = counts[: self.local_experts]

        if not has_local:
            out = tp.zeros_like(flat)
        else:
            x_sorted = flat.index_select(0, local_tok)
            cuda_mode = None
            if flat.device.type == "cuda":
                from megatrain.moe import _get_triton_grouped_grad_w

                cand = self._classify_grouped_cuda_mode()
                if cand in ("plain_frozen", "plain_frozen_w4a16", "plain_frozen_fp8") or (
                    cand is not None and _get_triton_grouped_grad_w() is not None
                ):
                    cuda_mode = cand

            if cuda_mode is not None:
                y_sorted = self._forward_grouped_cuda(
                    cuda_mode, x_sorted, local_sorted_e, local_offs, local_counts=local_counts
                )
            else:
                # Single host histogram transfer (1 sync instead of E syncs) + contiguous slices.
                counts_host = [int(c) for c in local_counts.tolist()]
                pieces: list[tp.Tensor] = []
                cursor = 0
                for local_idx, cnt in enumerate(counts_host):
                    if cnt <= 0:
                        continue
                    pieces.append(self.experts[local_idx](x_sorted[cursor : cursor + cnt]))
                    cursor += cnt
                y_sorted = tp.cat(pieces, dim=0) if pieces else x_sorted[:0]

            out = tp.zeros_like(flat).index_add(0, local_tok, y_sorted * local_w.unsqueeze(-1))

        if self.group is not None and self.world > 1:
            from megatrain.moe import _AllReduceSum

            out = _AllReduceSum.apply(out, self.group)
        if self.routed_scaling_factor != 1.0:
            out = out * self.routed_scaling_factor
        if self.shared_expert is not None:
            shared_out = self.shared_expert(flat)
            if self.shared_expert_gate is not None:
                shared_out = shared_out * tp.sigmoid(self.shared_expert_gate(flat))
            out = out + shared_out
        return out.reshape(batch, seq_len, width)


class GenericTrainingGatedDeltaNet(nn.Module):
    """Differentiable Qwen3.5 / Qwen3.8 GatedDeltaNet linear-attention layer (chunked)."""

    def __init__(
        self,
        config: CausalLMGeometry,
        *,
        chunk_size: int = 64,
        device: Any,
        dtype: Any,
    ) -> None:
        super().__init__()
        self.num_key_heads = config.linear_num_key_heads
        self.num_value_heads = config.linear_num_value_heads
        self.key_head_dim = config.linear_key_head_dim
        self.value_head_dim = config.linear_value_head_dim
        self.conv_kernel_dim = config.linear_conv_kernel_dim
        self.eps = config.rms_norm_eps
        self.output_gate_type = str(getattr(config, "gdn_output_gate_type", "silu")).lower()
        self.chunk_size = chunk_size
        self.key_width = self.num_key_heads * self.key_head_dim
        self.value_width = self.num_value_heads * self.value_head_dim
        self.conv_width = 2 * self.key_width + self.value_width
        self.key_repeat = self.num_value_heads // self.num_key_heads
        self.scale = self.key_head_dim**-0.5

        self.in_proj_qkv = nn.Linear(
            config.hidden_size, self.conv_width, bias=False, device=device, dtype=dtype
        )
        self.in_proj_z = nn.Linear(
            config.hidden_size, self.value_width, bias=False, device=device, dtype=dtype
        )
        self.in_proj_b = nn.Linear(
            config.hidden_size, self.num_value_heads, bias=False, device=device, dtype=dtype
        )
        self.in_proj_a = nn.Linear(
            config.hidden_size, self.num_value_heads, bias=False, device=device, dtype=dtype
        )
        self.conv1d = nn.Conv1d(
            self.conv_width,
            self.conv_width,
            kernel_size=self.conv_kernel_dim,
            groups=self.conv_width,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.A_log = nn.Parameter(tp.zeros(self.num_value_heads, device=device, dtype=tp.float32))
        self.dt_bias = nn.Parameter(tp.zeros(self.num_value_heads, device=device, dtype=tp.float32))
        self.norm = _make_norm(
            self.value_head_dim,
            self.eps,
            device=device,
            dtype=tp.float32,
        )
        self.out_proj = nn.Linear(
            self.value_width, config.hidden_size, bias=False, device=device, dtype=dtype
        )
        self._unpadded_fast_path: bool = False

    def _recurrent_step(
        self,
        qt: tp.Tensor,
        kt: tp.Tensor,
        vt: tp.Tensor,
        log_decay_t: tp.Tensor,
        beta_t: tp.Tensor,
        state: tp.Tensor,
    ) -> tuple[tp.Tensor, tp.Tensor]:
        """Exact O(1) single-token recurrent GDN step (all inputs/output FP32, q/k L2-normed)."""
        decay = tp.exp(log_decay_t)
        state = state * decay[:, :, None, None]
        mem = tp.matmul(kt.unsqueeze(-2), state).squeeze(-2)
        delta = (vt - mem) * beta_t.unsqueeze(-1)
        state = state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
        out_t = tp.matmul((qt * self.scale).unsqueeze(-2), state).squeeze(-2)
        return out_t, state

    def _recurrent_core(
        self,
        q: tp.Tensor,
        k: tp.Tensor,
        v: tp.Tensor,
        log_decay: tp.Tensor,
        beta: tp.Tensor,
        *,
        initial_state: tp.Tensor | None = None,
        return_final_state: bool = False,
    ) -> tp.Tensor | tuple[tp.Tensor, tp.Tensor]:
        """Exact token-by-token reference recurrence (FP32, q/k L2-normed)."""
        batch, seq_len = int(q.shape[0]), int(q.shape[1])
        state = (
            initial_state.to(dtype=tp.float32, device=q.device)
            if initial_state is not None
            else tp.zeros(
                (batch, self.num_value_heads, self.key_head_dim, self.value_head_dim),
                dtype=tp.float32,
                device=q.device,
            )
        )
        outputs: list[tp.Tensor] = []
        for t in range(seq_len):
            out_t, state = self._recurrent_step(
                q[:, t],
                k[:, t],
                v[:, t],
                log_decay[:, t],
                beta[:, t],
                state,
            )
            outputs.append(out_t)
        out = (
            tp.stack(outputs, dim=1)
            if outputs
            else tp.empty(
                (batch, 0, self.num_value_heads, self.value_head_dim),
                dtype=tp.float32,
                device=q.device,
            )
        )
        if return_final_state:
            return out, state
        return out

    def _chunked_core(
        self,
        q: tp.Tensor,
        k: tp.Tensor,
        v: tp.Tensor,
        log_decay: tp.Tensor,
        beta: tp.Tensor,
        *,
        initial_state: tp.Tensor | None = None,
        return_final_state: bool = False,
    ) -> tp.Tensor | tuple[tp.Tensor, tp.Tensor]:
        res = chunk_gated_delta_rule(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            log_decay.transpose(1, 2),
            beta.transpose(1, 2),
            scale=self.scale,
            chunk_size=self.chunk_size,
            initial_state=initial_state,
            return_final_state=return_final_state,
        )
        if return_final_state:
            core, final_state = res
            return core.transpose(1, 2), final_state
        return res.transpose(1, 2)

    def forward(
        self,
        hidden: tp.Tensor,
        rotary: RotaryCache,
        position_ids: tp.Tensor,
        attention_mask: tp.Tensor | None,
        *,
        use_chunked: bool = True,
        past_key_value: tuple[tp.Tensor, tp.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tp.Tensor | tuple[tp.Tensor, tuple[tp.Tensor, tp.Tensor]]:
        del rotary, position_ids
        batch, seq_len, _ = hidden.shape
        fused_qkv_z = _fused_multi_linear(hidden, (self.in_proj_qkv, self.in_proj_z))
        if fused_qkv_z is not None:
            mixed_qkv, z = fused_qkv_z
        else:
            mixed_qkv = self.in_proj_qkv(hidden)
            z = self.in_proj_z(hidden)
        fused_ba = _fused_multi_linear(hidden, (self.in_proj_b, self.in_proj_a))
        if fused_ba is not None:
            b, a = fused_ba
        else:
            b = self.in_proj_b(hidden)
            a = self.in_proj_a(hidden)

        # Unpack optional cached rolling conv state & recurrent GDN matrix S.
        prior_conv: tp.Tensor | None = None
        prior_state: tp.Tensor | None = None
        if past_key_value is not None:
            raw_conv, prior_state = past_key_value
            if raw_conv is not None:
                prior_conv = raw_conv.squeeze(1) if raw_conv.ndim == 4 else raw_conv

        # Build active token mask for left-padded / masked sequences so padding
        # tokens NEVER corrupt the causal conv1d window or recurrent state S.
        cur_mask: tp.Tensor | None = None
        active_bool: tp.Tensor | None = None
        active_f32: tp.Tensor | None = None
        if attention_mask is not None and not getattr(self, "_unpadded_fast_path", False):
            cur_mask = (
                attention_mask[:, -seq_len:]
                if int(attention_mask.shape[1]) >= seq_len
                else attention_mask
            )

        # Fused single-token inference decode path (CUDA/DCU, Graph-safe, 4-18.6x faster):
        # replaces 37 Python/HIP launches + 6 full-state HBM passes with 2 fused in-place kernels.
        if (
            seq_len == 1
            and use_cache
            and (not self.training)
            and (not tp.is_grad_enabled())
            and getattr(hidden.device, "type", None) == "cuda"
            and prior_conv is not None
            and prior_state is not None
            and self.conv_kernel_dim > 1
            and hasattr(F, "gdn_conv1d_silu_step")
            and hasattr(F, "gdn_decode_step")
        ):
            conv_3d = prior_conv if prior_conv.is_contiguous() else prior_conv.contiguous()
            st0 = (
                prior_state
                if (prior_state.dtype == tp.float32 and prior_state.is_contiguous())
                else prior_state.to(dtype=tp.float32, device=hidden.device).contiguous()
            )
            conv_out = F.gdn_conv1d_silu_step(
                conv_3d,
                mixed_qkv,
                self.conv1d.weight,
                self.conv1d.bias,
                cur_mask,
            )
            q_s, k_s, v_s = conv_out.squeeze(1).split(
                (self.key_width, self.key_width, self.value_width), dim=-1
            )
            gated = F.gdn_decode_step(
                q_s.reshape(batch, self.num_key_heads, self.key_head_dim),
                k_s.reshape(batch, self.num_key_heads, self.key_head_dim),
                v_s.reshape(batch, self.num_value_heads, self.value_head_dim),
                a.reshape(batch, self.num_value_heads),
                b.reshape(batch, self.num_value_heads),
                self.A_log,
                self.dt_bias,
                st0,
                self.norm.weight,
                z.reshape(batch, self.num_value_heads, self.value_head_dim),
                cur_mask,
                scale=float(self.scale),
                eps=float(self.eps),
                output_gate_sigmoid=(self.output_gate_type == "sigmoid"),
            )
            out = self.out_proj(gated.reshape(batch, 1, self.value_width))
            return out, (conv_3d.unsqueeze(1), st0)

        if cur_mask is not None:
            active_bool = cur_mask.to(tp.bool)
            active_f32 = active_bool.to(tp.float32)
            mixed_qkv = mixed_qkv * active_bool.to(mixed_qkv.dtype).unsqueeze(-1)

        # Causal depthwise Conv1d + SiLU (O(1) single-step update when seq_len == 1 with cache).
        k_m1 = self.conv_kernel_dim - 1
        next_conv: tp.Tensor | None = None
        if seq_len == 1 and prior_conv is not None:
            if k_m1 > 0:
                combined = tp.cat((prior_conv, mixed_qkv.transpose(1, 2)), dim=-1)
                w_conv = self.conv1d.weight.squeeze(1)
                conv_out = (
                    F.silu((combined.float() * w_conv.float().unsqueeze(0)).sum(dim=-1))
                    .to(hidden.dtype)
                    .unsqueeze(1)
                )
                if use_cache:
                    shifted = combined[:, :, 1:]
                    if active_bool is not None:
                        next_conv = tp.where(active_bool.reshape(batch, 1, 1), shifted, prior_conv)
                    else:
                        next_conv = shifted
            else:
                conv_out = F.silu(mixed_qkv * self.conv1d.weight.reshape(1, 1, -1))
                if use_cache:
                    next_conv = prior_conv
        else:
            inp = mixed_qkv.transpose(1, 2)
            if k_m1 > 0:
                prefix = (
                    prior_conv
                    if prior_conv is not None
                    else tp.zeros(
                        (batch, self.conv_width, k_m1),
                        dtype=inp.dtype,
                        device=inp.device,
                    )
                )
                combined = tp.cat((prefix, inp), dim=-1)
                conv_out = F.silu(self.conv1d(combined).transpose(1, 2))
                if use_cache:
                    tail = combined[:, :, -k_m1:]
                    if active_bool is not None and seq_len == 1:
                        next_conv = tp.where(active_bool.reshape(batch, 1, 1), tail, prefix)
                    else:
                        next_conv = tail
            else:
                conv_out = F.silu(self.conv1d(inp).transpose(1, 2))
                if use_cache:
                    next_conv = tp.empty(
                        (batch, self.conv_width, 0), dtype=inp.dtype, device=inp.device
                    )

        q, k, v = conv_out.split((self.key_width, self.key_width, self.value_width), dim=-1)
        q = q.reshape(batch, seq_len, self.num_key_heads, self.key_head_dim).float()
        k = k.reshape(batch, seq_len, self.num_key_heads, self.key_head_dim).float()
        v = v.reshape(batch, seq_len, self.num_value_heads, self.value_head_dim).float()
        # L2-normalize q/k on key heads BEFORE repeat_interleave (3x less work on Qwen3.8-27B).
        q = q * tp.rsqrt(q.square().sum(dim=-1, keepdim=True) + 1e-6)
        k = k * tp.rsqrt(k.square().sum(dim=-1, keepdim=True) + 1e-6)
        if active_f32 is not None:
            m4 = active_f32.unsqueeze(-1).unsqueeze(-1)
            k = k * m4
            v = v * m4

        log_decay = -tp.exp(self.A_log.float()).reshape(1, 1, -1) * F.softplus(
            a.float() + self.dt_bias.float().reshape(1, 1, -1)
        )
        beta = tp.sigmoid(b.float())
        if active_f32 is not None:
            m3 = active_f32.unsqueeze(-1)
            log_decay = log_decay * m3
            beta = beta * m3

        next_state: tp.Tensor | None = None
        if seq_len == 1:
            if self.key_repeat > 1:
                q = q.repeat_interleave(self.key_repeat, dim=2)
                k = k.repeat_interleave(self.key_repeat, dim=2)
            st0 = (
                prior_state.to(dtype=tp.float32, device=q.device)
                if prior_state is not None
                else tp.zeros(
                    (batch, self.num_value_heads, self.key_head_dim, self.value_head_dim),
                    dtype=tp.float32,
                    device=q.device,
                )
            )
            out_0, next_state = self._recurrent_step(
                q[:, 0], k[:, 0], v[:, 0], log_decay[:, 0], beta[:, 0], st0
            )
            core = out_0.unsqueeze(1)
        elif use_chunked:
            # Transpose before head-repeat so expand+reshape produces contiguous
            # [B, H_v, L, D] in a single copy instead of repeat_interleave + transpose + reshape.
            q_h = q.transpose(1, 2)
            k_h = k.transpose(1, 2)
            if self.key_repeat > 1:
                q_h = (
                    q_h.unsqueeze(2)
                    .expand(batch, self.num_key_heads, self.key_repeat, seq_len, self.key_head_dim)
                    .reshape(batch, self.num_value_heads, seq_len, self.key_head_dim)
                )
                k_h = (
                    k_h.unsqueeze(2)
                    .expand(batch, self.num_key_heads, self.key_repeat, seq_len, self.key_head_dim)
                    .reshape(batch, self.num_value_heads, seq_len, self.key_head_dim)
                )
            q_in = q_h
            k_in = k_h
            v_in = v.transpose(1, 2)
            # On CUDA/DCU with BF16/FP16 hidden states, pass low-precision Q/K/V into
            # chunk_gated_delta_rule so native fused GDN kernels use Tensor Core / MFMA
            # GEMMs while preserving exact FP32 recurrent state and decay math (2.7x, -37% VRAM).
            if getattr(q_h.device, "type", None) == "cuda" and hidden.dtype in (
                tp.bfloat16,
                tp.float16,
            ):
                q_in = q_h.to(hidden.dtype)
                k_in = k_h.to(hidden.dtype)
                v_in = v_in.to(hidden.dtype)
            res = chunk_gated_delta_rule(
                q_in,
                k_in,
                v_in,
                log_decay.transpose(1, 2),
                beta.transpose(1, 2),
                scale=self.scale,
                chunk_size=self.chunk_size,
                initial_state=prior_state,
                return_final_state=use_cache,
            )
            if use_cache:
                core_h, next_state = res
                core = core_h.transpose(1, 2)
            else:
                core = res.transpose(1, 2)
        else:
            if self.key_repeat > 1:
                q = q.repeat_interleave(self.key_repeat, dim=2)
                k = k.repeat_interleave(self.key_repeat, dim=2)
            if use_cache:
                core, next_state = self._recurrent_core(
                    q,
                    k,
                    v,
                    log_decay,
                    beta,
                    initial_state=prior_state,
                    return_final_state=True,
                )
            else:
                core = self._recurrent_core(
                    q,
                    k,
                    v,
                    log_decay,
                    beta,
                    initial_state=prior_state,
                    return_final_state=False,
                )

        nf = F.rms_norm(
            core if core.dtype == tp.float32 else core.float(),
            (self.value_head_dim,),
            self.norm.weight.float(),
            self.eps,
        )
        zf = z.reshape(batch, seq_len, self.num_value_heads, self.value_head_dim).float()
        z_act = tp.sigmoid(zf) if self.output_gate_type == "sigmoid" else F.silu(zf)
        gated = (nf * z_act).to(hidden.dtype)
        out = self.out_proj(gated.reshape(batch, seq_len, self.value_width))
        if use_cache:
            assert next_conv is not None and next_state is not None
            # Store conv_state as 4D [B, 1, C, K-1] alongside 4D recurrent state [B, H_v, D_k, D_v]
            # so batch-expansion helpers (e.g. Dr.GRPO shared-prompt rollout) work uniformly.
            return out, (next_conv.unsqueeze(1), next_state)
        return out


class GenericTrainingDecoderLayer(nn.Module):
    def __init__(
        self,
        config: CausalLMGeometry,
        layer_index: int,
        *,
        device: Any,
        dtype: Any,
        empty_experts: bool = False,
    ) -> None:
        super().__init__()
        self.post_norm_sandwich = config.post_norm_sandwich
        self.parallel_attn_mlp = config.parallel_attn_mlp
        self.input_layernorm = _make_norm(
            config.hidden_size,
            config.rms_norm_eps,
            norm_type=config.norm_type,
            norm_bias=config.norm_bias,
            offset=config.offset_rms_norm,
            device=device,
            dtype=dtype,
        )
        is_gdn = (
            layer_index < len(config.layer_types)
            and config.layer_types[layer_index] == "linear_attention"
            and config.linear_num_value_heads > 0
        )
        self.is_gdn = is_gdn
        if is_gdn:
            self.linear_attn: nn.Module | None = GenericTrainingGatedDeltaNet(
                config, device=device, dtype=dtype
            )
            self.self_attn: nn.Module | None = None
        else:
            self.linear_attn = None
            self.self_attn = (
                GenericTrainingMLA(config, device=device, dtype=dtype)
                if config.is_mla
                else GenericTrainingAttention(config, layer_index, device=device, dtype=dtype)
            )
        if not config.parallel_attn_mlp:
            self.post_attention_layernorm: nn.Module | None = _make_norm(
                config.hidden_size,
                config.rms_norm_eps,
                norm_type=config.norm_type,
                norm_bias=config.norm_bias,
                offset=config.offset_rms_norm,
                device=device,
                dtype=dtype,
            )
        else:
            self.post_attention_layernorm = None

        if config.post_norm_sandwich:
            self.pre_feedforward_layernorm: nn.Module | None = _make_norm(
                config.hidden_size,
                config.rms_norm_eps,
                norm_type=config.norm_type,
                norm_bias=config.norm_bias,
                offset=config.offset_rms_norm,
                device=device,
                dtype=dtype,
            )
            self.post_feedforward_layernorm: nn.Module | None = _make_norm(
                config.hidden_size,
                config.rms_norm_eps,
                norm_type=config.norm_type,
                norm_bias=config.norm_bias,
                offset=config.offset_rms_norm,
                device=device,
                dtype=dtype,
            )
        else:
            self.pre_feedforward_layernorm = None
            self.post_feedforward_layernorm = None

        self.is_moe = config.is_moe_layer(layer_index)
        gelu_approx = (
            "tanh"
            if config.hidden_act in {"gelu_pytorch_tanh", "gelu_new", "gelu_fast"}
            else "none"
        )
        if self.is_moe:
            self.mlp: nn.Module = GenericTrainingMoE(
                config, device=device, dtype=dtype, empty_experts=empty_experts
            )
        elif not config.mlp_gated:
            self.mlp = GenericTrainingPlainMLP(
                config.hidden_size,
                config.intermediate_size,
                hidden_act=config.hidden_act,
                bias=config.mlp_bias,
                device=device,
                dtype=dtype,
            )
        else:
            self.mlp = GenericTrainingMLP(
                config.hidden_size,
                config.intermediate_size,
                uses_gelu=config.uses_gelu,
                gelu_approximate=gelu_approx,
                bias=config.mlp_bias,
                device=device,
                dtype=dtype,
            )
        self.residual_multiplier = config.residual_multiplier

    def forward(
        self,
        hidden: tp.Tensor,
        rotary: RotaryCache,
        position_ids: tp.Tensor,
        attention_mask: tp.Tensor,
        *,
        past_key_value: tuple[tp.Tensor, tp.Tensor] | None = None,
        use_cache: bool = False,
        routed_experts: tp.Tensor | None = None,
        record_routing: bool = False,
    ) -> tp.Tensor | tuple[tp.Tensor, tuple[tp.Tensor, tp.Tensor] | None]:
        def _run_mlp(mlp_in: tp.Tensor) -> tp.Tensor:
            if isinstance(self.mlp, GenericTrainingMoE):
                return self.mlp(
                    mlp_in,
                    routed_experts=routed_experts,
                    record_routing=record_routing,
                )
            return self.mlp(mlp_in)

        residual = hidden
        normed = self.input_layernorm(hidden)
        present_kv: tuple[tp.Tensor, tp.Tensor] | None = None
        if self.is_gdn:
            assert self.linear_attn is not None
            if use_cache:
                attn_out, present_kv = self.linear_attn(
                    normed,
                    rotary,
                    position_ids,
                    attention_mask,
                    past_key_value=past_key_value,
                    use_cache=True,
                )
            else:
                attn_out = self.linear_attn(normed, rotary, position_ids, attention_mask)
        else:
            assert self.self_attn is not None
            if use_cache and isinstance(self.self_attn, GenericTrainingAttention):
                attn_out, present_kv = self.self_attn(
                    normed,
                    rotary,
                    position_ids,
                    attention_mask,
                    past_key_value=past_key_value,
                    use_cache=True,
                )
            else:
                attn_out = self.self_attn(normed, rotary, position_ids, attention_mask)
        if self.parallel_attn_mlp:
            mlp_out = _run_mlp(normed)
            out = residual + (attn_out + mlp_out) * self.residual_multiplier
            return (out, present_kv) if use_cache else out
        assert self.post_attention_layernorm is not None
        if self.post_norm_sandwich:
            attn_out = self.post_attention_layernorm(attn_out)
            hidden = residual + attn_out * self.residual_multiplier
            residual = hidden
            assert self.pre_feedforward_layernorm is not None
            assert self.post_feedforward_layernorm is not None
            hidden = self.pre_feedforward_layernorm(hidden)
            hidden = _run_mlp(hidden)
            hidden = self.post_feedforward_layernorm(hidden)
            out = residual + hidden * self.residual_multiplier
            return (out, present_kv) if use_cache else out
        hidden = residual + attn_out * self.residual_multiplier
        residual = hidden
        hidden = self.post_attention_layernorm(hidden)
        hidden = _run_mlp(hidden)
        out = residual + hidden * self.residual_multiplier
        return (out, present_kv) if use_cache else out


class GenericCausalLMForTraining(nn.Module):
    """Standalone autograd-ready trainer model for any manifest or HF Day-0 LM."""

    def __init__(
        self,
        config: CausalLMGeometry,
        *,
        num_mtp_heads: int = 0,
        mtp_intermediate_size: int | None = None,
        return_mtp: bool = False,
        return_hidden: bool = False,
        device: Any = "cuda",
        dtype: Any = tp.bfloat16,
        empty_experts: bool = False,
        stage_placement: StagePlacement | None = None,
        gdn_chunk_size: int = 64,
    ) -> None:
        super().__init__()
        self.config = config
        self.dtype = dtype
        self.return_mtp = bool(return_mtp)
        self.return_hidden = bool(return_hidden)
        self.cp_group: Any = None
        self.gradient_checkpointing: bool = False
        self.gradient_checkpointing_stride: int = 1
        self._source_root: Path | None = None
        self._source_config_path: Path | None = None
        self._source_manifest_path: Path | None = None
        self._tied_lm_head_mirror: bool = False
        self.stage_placement: StagePlacement | None = stage_placement

        n_layers = int(config.num_hidden_layers)
        if stage_placement is not None:
            if stage_placement.boundaries[-1] >= n_layers:
                raise ValueError(
                    f"stage boundary {stage_placement.boundaries[-1]} must be "
                    f"< num_hidden_layers={n_layers}"
                )
            in_dev = stage_placement.input_device
            out_dev = stage_placement.output_device
            # Expose output device (where norm + lm_head + loss live) as self.device.
            self.device = out_dev
            layer_devs = [stage_placement.device_for_layer(idx) for idx in range(n_layers)]
        else:
            single = tp.device(device)
            in_dev = single
            out_dev = single
            self.device = single
            layer_devs = [single] * n_layers

        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, device=in_dev, dtype=dtype
        )
        self._rotary_by_device: dict[str, RotaryCache] = {}
        for dev in dict.fromkeys((in_dev, *layer_devs, out_dev)):
            self._rotary_by_device[str(dev)] = RotaryCache(config, device=dev)
        self.rotary = self._rotary_by_device[str(in_dev)]
        self.layers = nn.ModuleList(
            [
                GenericTrainingDecoderLayer(
                    config,
                    idx,
                    device=layer_devs[idx],
                    dtype=dtype,
                    empty_experts=empty_experts,
                )
                for idx in range(n_layers)
            ]
        )
        if gdn_chunk_size != 64:
            for layer in self.layers:
                if getattr(layer, "linear_attn", None) is not None:
                    layer.linear_attn.chunk_size = int(gdn_chunk_size)

        self.norm = _make_norm(
            config.hidden_size,
            config.rms_norm_eps,
            norm_type=config.norm_type,
            norm_bias=config.norm_bias,
            offset=config.offset_rms_norm,
            device=out_dev,
            dtype=dtype,
        )
        if config.tie_word_embeddings:
            if stage_placement is not None and out_dev != in_dev:
                # Mirror frozen embed_tokens onto output stage so readout & fused CE stay local.
                self._tied_lm_head_mirror = True
                self.lm_head: nn.Linear | None = nn.Linear(
                    config.hidden_size,
                    config.vocab_size,
                    bias=False,
                    device=out_dev,
                    dtype=dtype,
                )
                self.lm_head.weight.requires_grad_(False)
                with tp.no_grad():
                    self.lm_head.weight.copy_(
                        self.embed_tokens.weight.detach().to(device=out_dev, dtype=dtype)
                    )
            else:
                self.lm_head = None
        else:
            self.lm_head = nn.Linear(
                config.hidden_size,
                config.vocab_size,
                bias=False,
                device=out_dev,
                dtype=dtype,
            )
        if num_mtp_heads > 0:
            inter = mtp_intermediate_size or (
                config.intermediate_size
                or config.shared_expert_intermediate_size
                or config.moe_intermediate_size
                or 4 * config.hidden_size
            )
            self.mtp: MultiTokenPredictionHead | None = MultiTokenPredictionHead(
                hidden_size=config.hidden_size,
                intermediate_size=inter,
                num_attention_heads=config.num_attention_heads,
                num_key_value_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
                num_mtp_heads=num_mtp_heads,
                rms_norm_eps=config.rms_norm_eps,
                rope_theta=config.rope_theta,
                partial_rotary_factor=config.partial_rotary_factor,
                qk_norm=config.qk_norm,
                qkv_bias=config.qkv_bias,
                o_proj_bias=config.o_proj_bias,
                offset_rms_norm=config.offset_rms_norm,
                embedding_multiplier=config.embedding_multiplier,
                attention_multiplier=config.attention_multiplier,
                residual_multiplier=config.residual_multiplier,
                logit_scale=config.logit_scale,
                device=out_dev,
                dtype=dtype,
            )
        else:
            self.mtp = None

    def place_stages(self, placement: StagePlacement) -> None:
        """Move an existing model onto an N-stage :class:`~megatrain.StagePlacement`."""
        n_layers = len(self.layers)
        if placement.boundaries[-1] >= n_layers:
            raise ValueError(
                f"stage boundary {placement.boundaries[-1]} must be < num_layers={n_layers}"
            )
        in_dev = placement.input_device
        out_dev = placement.output_device
        self.embed_tokens.to(in_dev)
        for idx, layer in enumerate(self.layers):
            layer.to(placement.device_for_layer(idx))
        self.norm.to(out_dev)
        if self.lm_head is not None:
            self.lm_head.to(out_dev)
        elif self.config.tie_word_embeddings and out_dev != in_dev:
            self._tied_lm_head_mirror = True
            self.lm_head = nn.Linear(
                self.config.hidden_size,
                self.config.vocab_size,
                bias=False,
                device=out_dev,
                dtype=self.dtype,
            )
            self.lm_head.weight.requires_grad_(False)
            with tp.no_grad():
                self.lm_head.weight.copy_(
                    self.embed_tokens.weight.detach().to(device=out_dev, dtype=self.dtype)
                )
        if self.mtp is not None:
            self.mtp.to(out_dev)

        self._rotary_by_device = {
            str(dev): RotaryCache(self.config, device=dev)
            for dev in dict.fromkeys(placement.devices)
        }
        self.rotary = self._rotary_by_device[str(in_dev)]
        self.stage_placement = placement
        self.device = out_dev

    @property
    def output_head_weight(self) -> tp.Tensor:
        """Vocabulary readout weight (dedicated ``lm_head`` or tied ``embed_tokens``)."""
        return self.lm_head.weight if self.lm_head is not None else self.embed_tokens.weight

    def attach_mtp_from_checkpoint(
        self,
        source: str | Path,
        *,
        num_mtp_heads: int = 1,
        mtp_model_path: str | Path | None = None,
    ) -> dict[str, int]:
        """Discover and attach a ``MultiTokenPredictionHead`` from ``mtp.safetensors`` or shards."""
        self.mtp, report = MultiTokenPredictionHead.from_checkpoint(
            source,
            hidden_size=self.config.hidden_size,
            num_attention_heads=self.config.num_attention_heads,
            num_key_value_heads=self.config.num_key_value_heads,
            head_dim=self.config.head_dim,
            num_main_layers=self.config.num_hidden_layers,
            num_mtp_heads=num_mtp_heads,
            rms_norm_eps=self.config.rms_norm_eps,
            rope_theta=self.config.rope_theta,
            partial_rotary_factor=self.config.partial_rotary_factor,
            offset_rms_norm=self.config.offset_rms_norm,
            embedding_multiplier=self.config.embedding_multiplier,
            attention_multiplier=self.config.attention_multiplier,
            residual_multiplier=self.config.residual_multiplier,
            logit_scale=self.config.logit_scale,
            weight_prefix=self.config.weight_prefix or "model.",
            mtp_model_path=mtp_model_path,
            device=self.device,
            dtype=self.dtype,
        )
        return report

    def load_mtp_weights(
        self,
        source: str | Path | dict[str, tp.Tensor],
        *,
        mtp_model_path: str | Path | None = None,
    ) -> dict[str, int]:
        """Load MTP parameters into ``self.mtp`` (attaching from checkpoint if ``None``)."""
        if self.mtp is None:
            if isinstance(source, dict):
                raise GenericTrainingModelError(
                    "instantiate GenericCausalLMForTraining with num_mtp_heads >= 1 "
                    "before loading MTP dict"
                )
            return self.attach_mtp_from_checkpoint(source, mtp_model_path=mtp_model_path)
        return load_mtp_weights(
            self.mtp,
            source,
            num_main_layers=self.config.num_hidden_layers,
            weight_prefix=self.config.weight_prefix or "model.",
            mtp_model_path=mtp_model_path,
        )

    def enable_gradient_checkpointing(self, enabled: bool = True, *, stride: int = 1) -> None:
        """Toggle activation recomputation per decoder layer (stride=2 checkpoints every 2nd)."""
        self.gradient_checkpointing = bool(enabled)
        self.gradient_checkpointing_stride = max(1, int(stride))

    def pack_moe_experts(
        self,
        *,
        adapter_state: Any | None = None,
        pack_adapters: bool = True,
        base_quant: str | None = None,
        group_size: int = 128,
    ) -> int:
        """Pack frozen MoE bases (BF16/FP8/W4A16) and LoRA/DoRA adapters into 3D CUDA tensors."""
        packed = 0
        for idx, layer in enumerate(self.layers):
            mlp = getattr(layer, "mlp", None)
            if isinstance(mlp, GenericTrainingMoE) and mlp.pack_experts_and_adapters(
                pack_adapters=pack_adapters,
                adapter_state=adapter_state,
                moe_prefix=f"layers.{idx}.mlp",
                base_quant=base_quant,
                group_size=group_size,
            ):
                packed += 1
        return packed

    def tp_plan(self) -> dict[str, Any]:
        """Return a standard Megatron-style tensor-parallel plan for BaseTrainer."""
        plan: dict[str, Any] = {}
        for idx, layer in enumerate(self.layers):
            if getattr(layer, "self_attn", None) is not None and isinstance(
                layer.self_attn, GenericTrainingAttention
            ):
                plan[f"layers.{idx}.self_attn.q_proj"] = "column"
                plan[f"layers.{idx}.self_attn.k_proj"] = "column"
                plan[f"layers.{idx}.self_attn.v_proj"] = "column"
                plan[f"layers.{idx}.self_attn.o_proj"] = "row"
            mlp = getattr(layer, "mlp", None)
            if isinstance(mlp, GenericTrainingMLP):
                plan[f"layers.{idx}.mlp.gate_proj"] = "column"
                plan[f"layers.{idx}.mlp.up_proj"] = "column"
                plan[f"layers.{idx}.mlp.down_proj"] = "row"
            elif isinstance(mlp, GenericTrainingPlainMLP):
                plan[f"layers.{idx}.mlp.fc1"] = "column"
                plan[f"layers.{idx}.mlp.down_proj"] = "row"
        return plan

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        *,
        device: Any = "cuda",
        dtype: Any = tp.bfloat16,
        stage_placement: StagePlacement | None = None,
    ) -> tuple[GenericCausalLMForTraining, dict[str, int]]:
        root = Path(model_path)
        pkg_dir = root if root.is_dir() else root.parent
        config = CausalLMGeometry.from_path(root)
        model = cls(
            config,
            device=device,
            dtype=dtype,
            stage_placement=stage_placement,
        )
        model._source_root = pkg_dir
        manifest_file = pkg_dir / "manifest.json"
        if manifest_file.is_file():
            model._source_manifest_path = manifest_file
        cfg_file = pkg_dir / "config.json"
        if cfg_file.is_file():
            model._source_config_path = cfg_file
        return model, load_generic_weights(model, pkg_dir)

    def _infer_past_len(
        self,
        past_key_values: Sequence[tuple[tp.Tensor, tp.Tensor] | None] | None,
        attention_mask: tp.Tensor | None,
        seq_len: int,
    ) -> int:
        if past_key_values:
            # Read past sequence length from the first full-attention KV cache entry;
            # GDN layers cache fixed-size (conv_state, recurrent_state) rather than KV sequences.
            for idx, item in enumerate(past_key_values):
                if (
                    item is not None
                    and idx < len(self.layers)
                    and not getattr(self.layers[idx], "is_gdn", False)
                ):
                    return int(item[0].shape[2])
            if attention_mask is not None and int(attention_mask.shape[1]) >= seq_len:
                return int(attention_mask.shape[1]) - seq_len
        return 0

    def _prepare_forward_inputs(
        self,
        batch: Any = None,
        attention_mask: tp.Tensor | None = None,
        *,
        inputs_embeds: tp.Tensor | None = None,
        position_ids: tp.Tensor | None = None,
        return_mtp: bool | None = None,
        past_key_values: Sequence[tuple[tp.Tensor, tp.Tensor] | None] | None = None,
        use_cache: bool = False,
    ) -> tuple[
        tp.Tensor,
        tp.Tensor | None,
        bool,
        tp.Tensor | None,
        tp.Tensor | None,
        dict[str, tp.Tensor | None],
        dict[str, tp.Tensor | None],
    ]:
        """Prepare embeddings, causal fast-path flag, and per-stage masks/positions."""
        input_ids: tp.Tensor | None = None
        is_unpadded = False
        placement = self.stage_placement
        in_dev = placement.input_device if placement is not None else self.device

        if inputs_embeds is not None:
            bsz, seq_len = int(inputs_embeds.shape[0]), int(inputs_embeds.shape[1])
            is_unpadded = attention_mask is None
            past_len = self._infer_past_len(past_key_values, attention_mask, seq_len)
            hidden = (
                StagePlacement.transfer(inputs_embeds, in_dev)
                if placement is not None and inputs_embeds.device != in_dev
                else inputs_embeds
            )
            mask = (
                StagePlacement.move(attention_mask, in_dev)
                if (attention_mask is not None and attention_mask.device != in_dev)
                else (
                    attention_mask
                    if attention_mask is not None
                    else tp.ones((bsz, past_len + seq_len), dtype=tp.long, device=in_dev)
                )
            )
            if position_ids is None:
                pos_in = tp.broadcast_to(
                    tp.arange(past_len, past_len + seq_len, dtype=tp.long, device=in_dev).reshape(
                        1, -1
                    ),
                    (bsz, seq_len),
                )
            else:
                pos_in = (
                    StagePlacement.move(position_ids, in_dev)
                    if position_ids.device != in_dev
                    else position_ids
                )
        else:
            if (
                not isinstance(batch, tp.Tensor)
                and type(batch).__name__ != "Proxy"
                and hasattr(batch, "input_ids")
            ):
                input_ids = batch.input_ids
                raw_mask = getattr(batch, "attention_mask", attention_mask)
                is_unpadded = (
                    (raw_mask is None)
                    or bool(getattr(batch, "all_attended", False))
                    or (
                        not use_cache
                        and past_key_values is None
                        and bool(getattr(batch, "right_padded_only", False))
                    )
                )
            else:
                input_ids = batch
                raw_mask = attention_mask
                is_unpadded = raw_mask is None
            assert input_ids is not None
            seq_len = int(input_ids.shape[1])
            past_len = self._infer_past_len(past_key_values, raw_mask, seq_len)
            ids_in = (
                StagePlacement.move(input_ids, in_dev)
                if (placement is not None and input_ids.device != in_dev)
                else input_ids
            )
            use_mtp = self.return_mtp if return_mtp is None else bool(return_mtp)
            needs_mask = (
                (raw_mask is not None and not is_unpadded)
                or use_mtp
                or any(
                    layer.self_attn is not None
                    and (
                        getattr(layer.self_attn, "sinks", None) is not None
                        or getattr(layer.self_attn, "sliding_window", 0) > 0
                    )
                    for layer in self.layers
                )
            )
            if not needs_mask:
                mask = None
            elif raw_mask is None:
                mask = tp.ones(
                    (int(ids_in.shape[0]), past_len + seq_len),
                    dtype=tp.long,
                    device=ids_in.device,
                )
            else:
                mask = (
                    StagePlacement.move(raw_mask, ids_in.device)
                    if raw_mask.device != ids_in.device
                    else raw_mask
                )
            can_slice_rope = (
                position_ids is None
                and not self.config.attn_temperature_tuning
                and all(
                    layer.self_attn is None or isinstance(layer.self_attn, GenericTrainingAttention)
                    for layer in self.layers
                )
            )
            if can_slice_rope:
                pos_in = None
            elif position_ids is None:
                pos_in = tp.broadcast_to(
                    tp.arange(
                        past_len, past_len + seq_len, dtype=tp.long, device=ids_in.device
                    ).reshape(1, -1),
                    ids_in.shape,
                )
            else:
                pos_in = (
                    StagePlacement.move(position_ids, ids_in.device)
                    if position_ids.device != ids_in.device
                    else position_ids
                )
            if placement is not None:
                with StagePlacement.device_context(in_dev):
                    hidden = self.embed_tokens(ids_in) * self.config.embedding_multiplier
            else:
                hidden = self.embed_tokens(ids_in) * self.config.embedding_multiplier

        if placement is not None:
            unique_devs = dict.fromkeys(placement.devices)
            mask_by_dev = (
                {
                    str(d): (mask if mask.device == d else StagePlacement.move(mask, d))
                    for d in unique_devs
                }
                if mask is not None
                else {str(d): None for d in unique_devs}
            )
            pos_by_dev = (
                {
                    str(d): (pos_in if pos_in.device == d else StagePlacement.move(pos_in, d))
                    for d in unique_devs
                }
                if pos_in is not None
                else {str(d): None for d in unique_devs}
            )
        else:
            mask_by_dev = {}
            pos_by_dev = {}
        return hidden, input_ids, is_unpadded, mask, pos_in, mask_by_dev, pos_by_dev

    def _run_layer_range(
        self,
        hidden: tp.Tensor,
        start_layer: int,
        end_layer: int,
        *,
        is_unpadded: bool,
        mask: tp.Tensor | None,
        pos_in: tp.Tensor | None,
        mask_by_dev: dict[str, tp.Tensor | None],
        pos_by_dev: dict[str, tp.Tensor | None],
        use_ckpt: bool,
        ckpt_fn: Any,
        ckpt_reentrant: bool,
        ckpt_stride: int,
    ) -> tp.Tensor:
        placement = self.stage_placement
        for layer_idx in range(start_layer, end_layer):
            layer = self.layers[layer_idx]
            if placement is not None:
                layer_dev = placement.device_for_layer(layer_idx)
                if hidden.device != layer_dev:
                    hidden = StagePlacement.transfer(hidden, layer_dev)
                dev_key = str(layer_dev)
                cur_rot = self._rotary_by_device[dev_key]
                cur_pos = pos_by_dev[dev_key]
                cur_mask = mask_by_dev[dev_key]
            else:
                cur_rot = self.rotary
                cur_pos = pos_in
                cur_mask = mask
            if getattr(layer, "self_attn", None) is not None:
                layer.self_attn.cp_group = self.cp_group
                layer.self_attn._unpadded_fast_path = is_unpadded
            if getattr(layer, "linear_attn", None) is not None:
                layer.linear_attn._unpadded_fast_path = is_unpadded
            if placement is not None:
                with StagePlacement.device_context(layer_dev):
                    if use_ckpt and ckpt_fn is not None and (layer_idx % ckpt_stride == 0):
                        hidden = ckpt_fn(
                            layer,
                            hidden,
                            cur_rot,
                            cur_pos,
                            cur_mask,
                            use_reentrant=ckpt_reentrant,
                        )
                    else:
                        hidden = layer(hidden, cur_rot, cur_pos, cur_mask)
            elif use_ckpt and ckpt_fn is not None and (layer_idx % ckpt_stride == 0):
                hidden = ckpt_fn(
                    layer,
                    hidden,
                    cur_rot,
                    cur_pos,
                    cur_mask,
                    use_reentrant=ckpt_reentrant,
                )
            else:
                hidden = layer(hidden, cur_rot, cur_pos, cur_mask)
        return hidden

    def forward_stage0(
        self,
        batch: Any = None,
        attention_mask: tp.Tensor | None = None,
        *,
        inputs_embeds: tp.Tensor | None = None,
        position_ids: tp.Tensor | None = None,
    ) -> tuple[tp.Tensor, dict[str, Any]]:
        """Run Stage 0 (``embed_tokens`` + ``layers[0..split-1]``) for 2-Stage 1F1B."""
        placement = self.stage_placement
        if placement is None or placement.num_stages != 2:
            raise GenericTrainingModelError("forward_stage0 requires a 2-stage StagePlacement")
        if int(self.config.num_loops) != 1:
            raise GenericTrainingModelError("forward_stage0 requires num_loops == 1")
        split = int(placement.boundaries[0])
        hidden, input_ids, is_unpadded, mask, pos_in, mask_by_dev, pos_by_dev = (
            self._prepare_forward_inputs(
                batch=batch,
                attention_mask=attention_mask,
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                return_mtp=False,
                past_key_values=None,
                use_cache=False,
            )
        )
        use_ckpt = self.gradient_checkpointing and self.training
        ckpt_fn = None
        ckpt_reentrant = False
        ckpt_stride = max(1, int(getattr(self, "gradient_checkpointing_stride", 1)))
        if use_ckpt:
            from tensorplay.utils.checkpoint import checkpoint as ckpt_fn

            try:
                ckpt_reentrant = not tp.is_autocast_enabled("cuda")
            except Exception:
                ckpt_reentrant = False
            if ckpt_reentrant and not hidden.requires_grad:
                hidden = hidden.detach().requires_grad_(True)
        hidden = self._run_layer_range(
            hidden,
            0,
            split,
            is_unpadded=is_unpadded,
            mask=mask,
            pos_in=pos_in,
            mask_by_dev=mask_by_dev,
            pos_by_dev=pos_by_dev,
            use_ckpt=use_ckpt,
            ckpt_fn=ckpt_fn,
            ckpt_reentrant=ckpt_reentrant,
            ckpt_stride=ckpt_stride,
        )
        stage_ctx = {
            "split": split,
            "input_ids": input_ids,
            "is_unpadded": is_unpadded,
            "mask": mask,
            "pos_in": pos_in,
            "mask_by_dev": mask_by_dev,
            "pos_by_dev": pos_by_dev,
            "use_ckpt": use_ckpt,
            "ckpt_fn": ckpt_fn,
            "ckpt_reentrant": ckpt_reentrant,
            "ckpt_stride": ckpt_stride,
        }
        return hidden, stage_ctx

    def forward_stage1(
        self,
        hidden: tp.Tensor,
        stage_ctx: dict[str, Any],
        *,
        return_hidden: bool = True,
        return_mtp: bool = False,
    ) -> Any:
        """Run Stage 1 (``layers[split..N-1]`` + ``norm`` + optional readout) for 2-Stage 1F1B."""
        if return_mtp:
            raise GenericTrainingModelError("forward_stage1 does not support return_mtp=True")
        placement = self.stage_placement
        if placement is None or placement.num_stages != 2:
            raise GenericTrainingModelError("forward_stage1 requires a 2-stage StagePlacement")
        out_dev = placement.output_device
        split = int(stage_ctx["split"])
        hidden = self._run_layer_range(
            hidden,
            split,
            len(self.layers),
            is_unpadded=bool(stage_ctx["is_unpadded"]),
            mask=stage_ctx["mask"],
            pos_in=stage_ctx["pos_in"],
            mask_by_dev=stage_ctx["mask_by_dev"],
            pos_by_dev=stage_ctx["pos_by_dev"],
            use_ckpt=bool(stage_ctx["use_ckpt"]),
            ckpt_fn=stage_ctx["ckpt_fn"],
            ckpt_reentrant=bool(stage_ctx["ckpt_reentrant"]),
            ckpt_stride=int(stage_ctx["ckpt_stride"]),
        )
        with StagePlacement.device_context(out_dev):
            hidden = self.norm(hidden)
            return hidden if return_hidden else self._project_logits(hidden)

    def get_recorded_routed_experts(self) -> list[tp.Tensor]:
        """Return per-MoE-layer recorded ``[B, T, top_k]`` routing indices."""
        recorded: list[tp.Tensor] = []
        for layer in self.layers:
            if (
                isinstance(layer.mlp, GenericTrainingMoE)
                and layer.mlp.last_routed_experts is not None
            ):
                recorded.append(layer.mlp.last_routed_experts)
        return recorded

    def clear_recorded_routed_experts(self) -> None:
        """Clear cached per-layer R3 routing traces."""
        for layer in self.layers:
            if isinstance(layer.mlp, GenericTrainingMoE):
                layer.mlp.last_routed_experts = None

    def _resolve_layer_routed_experts(
        self,
        routed_experts: Any,
        moe_layer_idx: int,
        num_moe_layers: int,
        top_k: int,
    ) -> tp.Tensor | None:
        if routed_experts is None:
            return None
        if isinstance(routed_experts, (list, tuple)):
            if not routed_experts:
                return None
            if isinstance(routed_experts[0], tp.Tensor):
                return (
                    routed_experts[moe_layer_idx]
                    if moe_layer_idx < len(routed_experts)
                    else routed_experts[-1]
                )
            routed_experts = tp.tensor(routed_experts, dtype=tp.int64)
        if not isinstance(routed_experts, tp.Tensor):
            return None
        if routed_experts.dim() == 4:
            # [B, T, num_moe_layers, top_k]
            idx = min(moe_layer_idx, int(routed_experts.shape[2]) - 1)
            return routed_experts[:, :, idx, :]
        if routed_experts.dim() == 3:
            last_dim = int(routed_experts.shape[-1])
            if last_dim == top_k:
                return routed_experts
            if num_moe_layers > 0 and last_dim == num_moe_layers * top_k:
                start = moe_layer_idx * top_k
                return routed_experts[:, :, start : start + top_k]
        return routed_experts

    def forward(
        self,
        batch: Any = None,
        attention_mask: tp.Tensor | None = None,
        *,
        inputs_embeds: tp.Tensor | None = None,
        position_ids: tp.Tensor | None = None,
        return_mtp: bool | None = None,
        return_hidden: bool | None = None,
        past_key_values: Sequence[tuple[tp.Tensor, tp.Tensor] | None] | None = None,
        use_cache: bool = False,
        routed_experts: Any = None,
        record_routing: bool = False,
    ) -> Any:
        placement = self.stage_placement
        out_dev = placement.output_device if placement is not None else self.device
        hidden, input_ids, is_unpadded, mask, pos_in, mask_by_dev, pos_by_dev = (
            self._prepare_forward_inputs(
                batch=batch,
                attention_mask=attention_mask,
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                return_mtp=return_mtp,
                past_key_values=past_key_values,
                use_cache=use_cache,
            )
        )
        num_moe_layers = sum(
            1 for layer in self.layers if isinstance(layer.mlp, GenericTrainingMoE)
        )

        num_loops = max(1, self.config.num_loops)
        use_ckpt = self.gradient_checkpointing and self.training and not use_cache
        ckpt_fn = None
        ckpt_reentrant = False
        ckpt_stride = max(1, int(getattr(self, "gradient_checkpointing_stride", 1)))
        if use_ckpt:
            from tensorplay.utils.checkpoint import checkpoint as ckpt_fn

            # Native BF16 (no active autocast) can use reentrant checkpointing, which immediately
            # frees per-layer recomputed custom-autograd (_GroupedMM) activations during backward
            # instead of retaining all layers until backward returns (saves ~14-28 GB on 15B MoE).
            try:
                ckpt_reentrant = not tp.is_autocast_enabled("cuda")
            except Exception:
                ckpt_reentrant = False
            if ckpt_reentrant and not hidden.requires_grad:
                hidden = hidden.detach().requires_grad_(True)
        next_cache: list[tuple[tp.Tensor, tp.Tensor] | None] = []
        for loop_idx in range(num_loops):
            moe_seen = 0
            for layer_idx, layer in enumerate(self.layers):
                layer_routed: tp.Tensor | None = None
                if isinstance(layer.mlp, GenericTrainingMoE):
                    if routed_experts is not None:
                        layer_routed = self._resolve_layer_routed_experts(
                            routed_experts,
                            moe_seen,
                            num_moe_layers,
                            layer.mlp.top_k,
                        )
                    moe_seen += 1
                if placement is not None:
                    layer_dev = placement.device_for_layer(layer_idx)
                    if hidden.device != layer_dev:
                        hidden = StagePlacement.transfer(hidden, layer_dev)
                    dev_key = str(layer_dev)
                    cur_rot = self._rotary_by_device[dev_key]
                    cur_pos = pos_by_dev[dev_key]
                    cur_mask = mask_by_dev[dev_key]
                else:
                    cur_rot = self.rotary
                    cur_pos = pos_in
                    cur_mask = mask
                if getattr(layer, "self_attn", None) is not None:
                    layer.self_attn.cp_group = self.cp_group
                    layer.self_attn._unpadded_fast_path = is_unpadded
                if getattr(layer, "linear_attn", None) is not None:
                    layer.linear_attn._unpadded_fast_path = is_unpadded
                if placement is not None:
                    with StagePlacement.device_context(layer_dev):
                        if use_cache:
                            pkv = past_key_values[layer_idx] if past_key_values else None
                            hidden, present = layer(
                                hidden,
                                cur_rot,
                                cur_pos,
                                cur_mask,
                                past_key_value=pkv,
                                use_cache=True,
                                routed_experts=layer_routed,
                                record_routing=record_routing,
                            )
                            if loop_idx == num_loops - 1:
                                next_cache.append(present)
                        elif use_ckpt and ckpt_fn is not None and (layer_idx % ckpt_stride == 0):
                            hidden = ckpt_fn(
                                layer,
                                hidden,
                                cur_rot,
                                cur_pos,
                                cur_mask,
                                use_reentrant=ckpt_reentrant,
                            )
                        else:
                            hidden = layer(
                                hidden,
                                cur_rot,
                                cur_pos,
                                cur_mask,
                                routed_experts=layer_routed,
                                record_routing=record_routing,
                            )
                elif use_cache:
                    pkv = past_key_values[layer_idx] if past_key_values else None
                    hidden, present = layer(
                        hidden,
                        cur_rot,
                        cur_pos,
                        cur_mask,
                        past_key_value=pkv,
                        use_cache=True,
                        routed_experts=layer_routed,
                        record_routing=record_routing,
                    )
                    if loop_idx == num_loops - 1:
                        next_cache.append(present)
                elif use_ckpt and ckpt_fn is not None and (layer_idx % ckpt_stride == 0):
                    hidden = ckpt_fn(
                        layer,
                        hidden,
                        cur_rot,
                        cur_pos,
                        cur_mask,
                        use_reentrant=ckpt_reentrant,
                    )
                else:
                    hidden = layer(
                        hidden,
                        cur_rot,
                        cur_pos,
                        cur_mask,
                        routed_experts=layer_routed,
                        record_routing=record_routing,
                    )
            if loop_idx + 1 < num_loops and not self.config.skip_loop_final_norm:
                if placement is not None and hidden.device != out_dev:
                    hidden = StagePlacement.transfer(hidden, out_dev)
                with StagePlacement.device_context(out_dev):
                    hidden = self.norm(hidden)
        if placement is not None and hidden.device != out_dev:
            hidden = StagePlacement.transfer(hidden, out_dev)
        with StagePlacement.device_context(out_dev):
            hidden = self.norm(hidden)

            use_mtp = self.return_mtp if return_mtp is None else bool(return_mtp)
            use_hidden = self.return_hidden if return_hidden is None else bool(return_hidden)
            if not use_mtp:
                out = hidden if use_hidden else self._project_logits(hidden)
                if use_cache:
                    return out, next_cache
                return out
        if self.mtp is None:
            raise GenericTrainingModelError(
                "return_mtp=True requires GenericCausalLMForTraining with an attached MTP head"
            )
        if input_ids is None:
            raise GenericTrainingModelError(
                "return_mtp=True requires input_ids (not inputs_embeds)"
            )
        mtp_ids = (
            StagePlacement.move(input_ids, out_dev)
            if (placement is not None and input_ids.device != out_dev)
            else input_ids
        )
        mtp_mask = mask_by_dev[str(out_dev)] if placement is not None else mask
        mtp_rot = self._rotary_by_device[str(out_dev)] if placement is not None else self.rotary
        mtp_hidden = self.mtp(
            mtp_ids,
            hidden,
            embed_tokens=self.embed_tokens,
            attention_mask=mtp_mask,
            rotary=mtp_rot,
        )
        if use_hidden and self.mtp.draft_lm_head is None:
            return MTPOutput(
                main=hidden,
                mtp_hidden=mtp_hidden,
                mtp_logits=None,
                is_hidden=True,
            )
        head_w = self.output_head_weight
        mtp_logits = tuple(self.mtp.compute_logits(h_k, head_weight=head_w) for h_k in mtp_hidden)
        main_out = hidden if use_hidden else self._project_logits(hidden)
        return MTPOutput(
            main=main_out,
            mtp_hidden=mtp_hidden,
            mtp_logits=mtp_logits,
            is_hidden=use_hidden,
        )

    def _project_logits(self, hidden: tp.Tensor) -> tp.Tensor:
        if self.lm_head is not None:
            logits = self.lm_head(hidden)
        else:
            logits = F.linear(hidden, self.embed_tokens.weight)
        if self.config.logit_scale != 1.0:
            logits = logits * self.config.logit_scale
        if self.config.final_logit_softcapping > 0.0:
            cap = self.config.final_logit_softcapping
            logits = tp.tanh(logits / cap) * cap
        return logits

    def _param_to_hf_name(self, name: str) -> str:
        prefix = self.config.weight_prefix or "model."
        if name.startswith("lm_head."):
            if prefix.startswith("language_model."):
                return f"language_model.{name}"
            if prefix.startswith("thinker."):
                return f"thinker.{name}"
            return name
        if self.config.expert_naming == "block_sparse_moe":
            parts = name.split(".")
            if len(parts) >= 4 and parts[0] == "layers" and parts[2] == "mlp":
                rest = parts[3:]
                if rest[0] == "gate":
                    return f"{prefix}layers.{parts[1]}.block_sparse_moe." + ".".join(rest)
                if rest[0] == "experts" and len(rest) >= 4:
                    proj_map = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}
                    mapped = proj_map.get(rest[2], rest[2])
                    return (
                        f"{prefix}layers.{parts[1]}.block_sparse_moe.experts."
                        f"{rest[1]}.{mapped}." + ".".join(rest[3:])
                    )
        return f"{prefix}{name}"

    def hf_named_tensors(self) -> dict[str, tp.Tensor]:
        """Return detached live tensors keyed by canonical HF source names."""

        return {
            self._param_to_hf_name(name): param.detach() for name, param in self.named_parameters()
        }

    def hf_state_dict(self) -> dict[str, tp.Tensor]:
        """Export CPU tensors under standard HuggingFace ``model.*`` / ``lm_head.*`` keys."""

        return {hf_name: tensor.to("cpu") for hf_name, tensor in self.hf_named_tensors().items()}

    def save_pretrained(
        self,
        output_dir: str | Path,
        *,
        copy_tokenizer_from: str | Path | None = None,
    ) -> Path:
        """Write a HuggingFace / manifest package checkpoint readable by megaInfer."""

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        if self._source_manifest_path is not None and self._source_manifest_path.is_file():
            shutil.copy2(self._source_manifest_path, out / "manifest.json")
            src_kernels = self._source_manifest_path.parent / "kernels"
            if src_kernels.is_dir():
                dst_kernels = out / "kernels"
                if dst_kernels.exists():
                    shutil.rmtree(dst_kernels)
                shutil.copytree(src_kernels, dst_kernels)
        if self._source_config_path is not None and self._source_config_path.is_file():
            shutil.copy2(self._source_config_path, out / "config.json")
        else:
            (out / "config.json").write_text(
                json.dumps(self.config.to_hf_config_dict(), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        tp.save(self.hf_state_dict(), out / "model.safetensors")
        src_tok = (
            Path(copy_tokenizer_from) if copy_tokenizer_from is not None else self._source_root
        )
        if src_tok is not None and src_tok.is_dir():
            for filename in (
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "chat_template.jinja",
                "generation_config.json",
            ):
                src = src_tok / filename
                if src.is_file():
                    shutil.copy2(src, out / filename)
        return out


ManifestCausalLMForTraining = GenericCausalLMForTraining


def _strip_weight_prefix(name: str) -> str:
    if name in {"language_model.lm_head.weight", "output.weight", "embed_out.weight"}:
        return "lm_head.weight"
    for prefix in _STRIP_PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def _hf_name_to_param(name: str, *, mlp_gated: bool) -> str:
    target = _strip_weight_prefix(name)
    if target in {
        "tok_embeddings.weight",
        "wte.weight",
        "word_embeddings.weight",
        "embed_in.weight",
    }:
        return "embed_tokens.weight"
    for fn_base in ("final_layernorm.", "final_layer_norm.", "final_norm.", "ln_f."):
        if target.startswith(fn_base):
            return "norm." + target[len(fn_base) :]
    target = target.replace(".mlp.shared_experts.", ".mlp.shared_expert.")
    target = target.replace(".mlp.router.", ".mlp.gate.")
    parts = target.split(".")
    if len(parts) >= 3 and parts[0] in {"layers", "h", "blocks"}:
        idx = parts[1]
        sub = parts[2]
        rest = parts[3:]
        if sub in {"attention_norm", "ln_1", "self_attn_layer_norm", "norm_1"}:
            return f"layers.{idx}.input_layernorm." + ".".join(rest)
        if sub in {"ffn_norm", "ln_2", "final_layer_norm", "norm_2"}:
            return f"layers.{idx}.post_attention_layernorm." + ".".join(rest)
        if sub == "pre_mlp_layernorm":
            return f"layers.{idx}.pre_feedforward_layernorm." + ".".join(rest)
        if sub == "post_mlp_layernorm":
            return f"layers.{idx}.post_feedforward_layernorm." + ".".join(rest)
        if sub in {"self_attn", "attn", "attention"} and rest:
            proj = rest[0]
            tail = ".".join(rest[1:])
            if proj in {"wo", "dense", "out_proj", "c_proj"}:
                return f"layers.{idx}.self_attn.o_proj.{tail}"
            if proj in {"c_attn", "query_key_value"}:
                return f"layers.{idx}.self_attn.qkv_proj.{tail}"
            if proj == "wqkv":
                return f"layers.{idx}.attention.wqkv.{tail}"
            return f"layers.{idx}.self_attn." + ".".join(rest)
        if sub == "feed_forward" and rest:
            proj_map = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}
            mapped = proj_map.get(rest[0], rest[0])
            return f"layers.{idx}.mlp.{mapped}." + ".".join(rest[1:])
        if sub == "block_sparse_moe" and rest:
            if rest[0] == "gate":
                return f"layers.{idx}.mlp." + ".".join(rest)
            if rest[0] == "experts" and len(rest) >= 4:
                proj_map = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}
                mapped = proj_map.get(rest[2], rest[2])
                return f"layers.{idx}.mlp.experts.{rest[1]}.{mapped}." + ".".join(rest[3:])
        if sub in {"fc1", "fc2"} and not mlp_gated:
            mapped = "fc1" if sub == "fc1" else "down_proj"
            return f"layers.{idx}.mlp.{mapped}." + ".".join(rest)
        if sub == "mlp" and rest and not mlp_gated:
            proj_map = {
                "c_fc": "fc1",
                "fc1": "fc1",
                "dense_h_to_4h": "fc1",
                "up_proj": "fc1",
                "c_proj": "down_proj",
                "fc2": "down_proj",
                "dense_4h_to_h": "down_proj",
                "down_proj": "down_proj",
            }
            mapped = proj_map.get(rest[0], rest[0])
            return f"layers.{idx}.mlp.{mapped}." + ".".join(rest[1:])
        return f"layers.{idx}." + ".".join(parts[2:])
    return target


def load_generic_weights(
    model: GenericCausalLMForTraining,
    model_path: str | Path,
) -> dict[str, int]:
    """Load HF safetensors shards (split, packed, 3D experts, or FP8) into training model."""

    root = Path(model_path)
    shards = sorted(
        p
        for p in root.glob("*.safetensors")
        if p.name != "mtp.safetensors" and not p.name.startswith("adapter_")
    )
    if not shards:
        raise GenericTrainingModelError(f"no safetensors shards in {root}")
    params = dict(model.named_parameters())
    cfg = model.config
    q_width = cfg.num_attention_heads * cfg.head_dim
    kv_width = cfg.num_key_value_heads * cfg.head_dim
    loaded = 0
    seen: set[str] = set()
    unexpected: list[str] = []

    def _assign(target: str, tensor: tp.Tensor, source_name: str) -> None:
        nonlocal loaded
        parameter = params.get(target)
        if parameter is None:
            unexpected.append(source_name)
            return
        if tuple(parameter.shape) != tuple(tensor.shape):
            raise GenericTrainingModelError(
                f"shape mismatch for {source_name} -> {target}: "
                f"{tuple(parameter.shape)} vs {tuple(tensor.shape)}"
            )
        # Preserve each parameter's assigned device (supports 2-GPU layer-split)
        # AND native dtype (keeps GDN A_log/dt_bias/norm.weight in FP32).
        parameter.data = tensor.to(device=parameter.device, dtype=parameter.dtype)
        if target not in seen:
            seen.add(target)
            loaded += 1

    def _dispatch_tensor(name: str, value: tp.Tensor) -> None:
        target = _hf_name_to_param(name, mlp_gated=cfg.mlp_gated)

        if target.endswith(".self_attn.qkv_proj.weight") or target.endswith(
            ".self_attn.qkv_proj.bias"
        ):
            field = "weight" if target.endswith(".weight") else "bias"
            layer_prefix = target.rsplit(".self_attn.", 1)[0]
            q_t, k_t, v_t = value.split((q_width, kv_width, kv_width), dim=0)
            _assign(f"{layer_prefix}.self_attn.q_proj.{field}", q_t, name)
            _assign(f"{layer_prefix}.self_attn.k_proj.{field}", k_t, name)
            _assign(f"{layer_prefix}.self_attn.v_proj.{field}", v_t, name)
            return

        if target.endswith(".attention.wqkv.weight"):
            layer_prefix = target.rsplit(".attention.", 1)[0]
            groups = cfg.num_attention_heads // cfg.num_key_value_heads
            packed = value.view(cfg.num_key_value_heads, groups + 2, cfg.head_dim, cfg.hidden_size)
            q_t = packed[:, :groups].reshape(q_width, cfg.hidden_size)
            k_t = packed[:, groups].reshape(kv_width, cfg.hidden_size)
            v_t = packed[:, groups + 1].reshape(kv_width, cfg.hidden_size)
            _assign(f"{layer_prefix}.self_attn.q_proj.weight", q_t, name)
            _assign(f"{layer_prefix}.self_attn.k_proj.weight", k_t, name)
            _assign(f"{layer_prefix}.self_attn.v_proj.weight", v_t, name)
            return

        if target.endswith(".gate_up_proj.weight") or target.endswith(".gate_up_proj.bias"):
            field = "weight" if target.endswith(".weight") else "bias"
            mlp_prefix = target[: -len(f".gate_up_proj.{field}")]
            half = int(value.shape[0]) // 2
            g_t, u_t = value.split((half, half), dim=0)
            _assign(f"{mlp_prefix}.gate_proj.{field}", g_t, name)
            _assign(f"{mlp_prefix}.up_proj.{field}", u_t, name)
            return

        if target.endswith(".mlp.experts.gate_up_proj"):
            layer_prefix = target[: -len(".mlp.experts.gate_up_proj")]
            t3d = value
            if tuple(t3d.shape) == (
                cfg.num_experts,
                cfg.hidden_size,
                2 * cfg.moe_intermediate_size,
            ):
                t3d = t3d.transpose(-2, -1).contiguous()
            for e_idx in range(cfg.num_experts):
                g_t, u_t = t3d[e_idx].split(
                    (cfg.moe_intermediate_size, cfg.moe_intermediate_size), dim=0
                )
                _assign(
                    f"{layer_prefix}.mlp.experts.{e_idx}.gate_proj.weight",
                    g_t,
                    name,
                )
                _assign(
                    f"{layer_prefix}.mlp.experts.{e_idx}.up_proj.weight",
                    u_t,
                    name,
                )
            return

        if target.endswith(".mlp.experts.down_proj"):
            layer_prefix = target[: -len(".mlp.experts.down_proj")]
            t3d = value
            if tuple(t3d.shape) == (
                cfg.num_experts,
                cfg.moe_intermediate_size,
                cfg.hidden_size,
            ):
                t3d = t3d.transpose(-2, -1).contiguous()
            for e_idx in range(cfg.num_experts):
                _assign(
                    f"{layer_prefix}.mlp.experts.{e_idx}.down_proj.weight",
                    t3d[e_idx],
                    name,
                )
            return

        if target.endswith(".mlp.experts.gate_up_proj_bias"):
            layer_prefix = target[: -len(".mlp.experts.gate_up_proj_bias")]
            for e_idx in range(cfg.num_experts):
                gb, ub = value[e_idx].split(
                    (cfg.moe_intermediate_size, cfg.moe_intermediate_size), dim=0
                )
                _assign(f"{layer_prefix}.mlp.experts.{e_idx}.gate_proj.bias", gb, name)
                _assign(f"{layer_prefix}.mlp.experts.{e_idx}.up_proj.bias", ub, name)
            return

        if target.endswith(".mlp.experts.down_proj_bias"):
            layer_prefix = target[: -len(".mlp.experts.down_proj_bias")]
            for e_idx in range(cfg.num_experts):
                _assign(
                    f"{layer_prefix}.mlp.experts.{e_idx}.down_proj.bias",
                    value[e_idx],
                    name,
                )
            return

        if target == "lm_head.weight" and model.config.tie_word_embeddings:
            return
        _assign(target, value, name)

    # Stream one shard at a time (keeps peak host RAM < 5 GB even on 55–65 GB 27B/32B models)
    # while pairing any FP8 weights with their *_scale_inv tensors (even across shards).
    deferred_fp8: dict[str, tp.Tensor] = {}
    deferred_scales: dict[str, tp.Tensor] = {}
    for shard in shards:
        shard_data = tp.load(str(shard), map_location="cpu", mmap=True)
        shard_raw: dict[str, tp.Tensor] = {}
        shard_scales: dict[str, tp.Tensor] = {}
        for name, value in shard_data.items():
            if name.endswith((".k_scale", ".v_scale", ".q_scale")):
                continue
            if name.endswith("_scale_inv"):
                base_k = name[: -len("_scale_inv")]
                shard_scales[base_k] = value
                if base_k in deferred_fp8:
                    _dispatch_tensor(base_k, _dequantize_fp8(deferred_fp8.pop(base_k), value))
                else:
                    deferred_scales[base_k] = value
            else:
                shard_raw[name] = value

        for name, value in shard_raw.items():
            if "float8" in str(value.dtype).lower():
                scale = shard_scales.get(name)
                if scale is None:
                    scale = deferred_scales.pop(name, None)
                if scale is None:
                    deferred_fp8[name] = value.clone()
                    continue
                value = _dequantize_fp8(value, scale)
            _dispatch_tensor(name, value)
        del shard_data, shard_raw, shard_scales
        gc.collect()

    for name, value in deferred_fp8.items():
        scale = deferred_scales.get(name)
        val = _dequantize_fp8(value, scale) if scale is not None else value.float()
        _dispatch_tensor(name, val)

    if (
        getattr(model, "_tied_lm_head_mirror", False)
        and model.lm_head is not None
        and "lm_head.weight" not in seen
    ):
        with tp.no_grad():
            model.lm_head.weight.data = (
                model.embed_tokens.weight.detach()
                .to(device=model.lm_head.weight.device, dtype=model.lm_head.weight.dtype)
                .clone()
            )
        seen.add("lm_head.weight")
        loaded += 1

    if loaded != len(params):
        missing = sorted(set(params) - seen)
        raise GenericTrainingModelError(
            f"loaded {loaded}/{len(params)} parameters; missing={missing[:5]}"
        )
    return {"loaded": loaded, "shards": len(shards), "unexpected": len(unexpected)}


def load_generic_weights_streaming_quantized(
    model: GenericCausalLMForTraining,
    model_path: str | Path,
    *,
    base_quant: str = "w4a16",
    group_size: int = 128,
) -> dict[str, int]:
    """Low-RAM streaming shard loader: assigns dense weights directly to ``model.device``
    and quantizes each MoE layer's routed experts to 3D W4A16/FP8 on GPU on arrival.

    Requires ``GenericCausalLMForTraining(..., device="cuda", empty_experts=True)``. Peak host RAM
    stays under ~3–4 GB even for 15B–35B MoE models on 24 GB consumer GPUs (e.g. RTX 3090).
    """
    import gc
    import re

    from megatrain.moe import quantize_3d_fp8, quantize_3d_w4a16

    qmode = base_quant.lower().strip()
    if qmode not in ("w4a16", "fp8"):
        raise ValueError(f"Unsupported streaming base_quant={base_quant!r}")

    root = Path(model_path)
    shards = sorted(
        p
        for p in root.glob("*.safetensors")
        if p.name != "mtp.safetensors" and not p.name.startswith("adapter_")
    )
    if not shards:
        raise GenericTrainingModelError(f"no safetensors shards in {root}")

    params = dict(model.named_parameters())
    cfg = model.config
    q_width = cfg.num_attention_heads * cfg.head_dim
    kv_width = cfg.num_key_value_heads * cfg.head_dim
    dev = model.device
    dt = model.dtype
    loaded = 0
    seen: set[str] = set()
    unexpected: list[str] = []
    packed_layers = 0

    exp_re = re.compile(
        r"^layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$"
    )
    # Per-layer staging dict: layer_idx -> {proj: {e_idx: cpu_tensor}}
    pending_experts: dict[int, dict[str, dict[int, tp.Tensor]]] = {}

    def _assign(target: str, tensor: tp.Tensor, source_name: str) -> None:
        nonlocal loaded
        parameter = params.get(target)
        if parameter is None:
            unexpected.append(source_name)
            return
        if tuple(parameter.shape) != tuple(tensor.shape):
            raise GenericTrainingModelError(
                f"shape mismatch for {source_name} -> {target}: "
                f"{tuple(parameter.shape)} vs {tuple(tensor.shape)}"
            )
        parameter.data = tensor.to(device=dev, dtype=dt)
        if target not in seen:
            seen.add(target)
            loaded += 1

    def _flush_layer_if_ready(layer_idx: int) -> None:
        nonlocal packed_layers
        bucket = pending_experts.get(layer_idx)
        if bucket is None:
            return
        n_exp = int(cfg.num_experts)
        if (
            len(bucket.get("gate_proj", ())) < n_exp
            or len(bucket.get("up_proj", ())) < n_exp
            or len(bucket.get("down_proj", ())) < n_exp
        ):
            return
        moe = model.layers[layer_idx].mlp
        assert isinstance(moe, GenericTrainingMoE)
        with tp.no_grad():
            g_map = bucket["gate_proj"]
            u_map = bucket["up_proj"]
            d_map = bucket["down_proj"]
            w_gu = (
                tp.stack([tp.cat((g_map[i], u_map[i]), dim=0) for i in range(n_exp)])
                .transpose(1, 2)
                .to(device=dev, dtype=dt)
                .contiguous()
            )
            w_dn = (
                tp.stack([d_map[i] for i in range(n_exp)])
                .transpose(1, 2)
                .to(device=dev, dtype=dt)
                .contiguous()
            )
            if qmode == "w4a16":
                q_gu, s_gu = quantize_3d_w4a16(w_gu, group_size=group_size)
                q_dn, s_dn = quantize_3d_w4a16(w_dn, group_size=group_size)
                moe.register_buffer("_packed_w4_gu", q_gu)
                moe.register_buffer("_packed_w4_s_gu", s_gu)
                moe.register_buffer("_packed_w4_dn", q_dn)
                moe.register_buffer("_packed_w4_s_dn", s_dn)
                moe._packed_w4_group_size = int(group_size)
            else:
                fp8_gu, s_gu = quantize_3d_fp8(w_gu)
                fp8_dn, s_dn = quantize_3d_fp8(w_dn)
                moe.register_buffer("_packed_fp8_gu", fp8_gu)
                moe.register_buffer("_packed_fp8_s_gu", s_gu)
                moe.register_buffer("_packed_fp8_dn", fp8_dn)
                moe.register_buffer("_packed_fp8_s_dn", s_dn)
            moe._packed_w_gate_up = None
            moe._packed_w_down = None
            moe._packed_base_quant = qmode
            del w_gu, w_dn
        del pending_experts[layer_idx]
        packed_layers += 1
        if dev.type == "cuda":
            tp.cuda.empty_cache()

    for shard in shards:
        shard_data = tp.load(str(shard), map_location="cpu", mmap=True)
        for name, value in shard_data.items():
            if name.endswith((".k_scale", ".v_scale", ".q_scale", "_scale_inv")):
                continue
            target = _hf_name_to_param(name, mlp_gated=cfg.mlp_gated)
            m = exp_re.match(target)
            if m:
                l_idx = int(m.group(1))
                e_idx = int(m.group(2))
                proj = m.group(3)
                b = pending_experts.setdefault(
                    l_idx, {"gate_proj": {}, "up_proj": {}, "down_proj": {}}
                )
                b[proj][e_idx] = value.to(dtype=dt).clone()
                _flush_layer_if_ready(l_idx)
                continue

            if target.endswith(".self_attn.qkv_proj.weight") or target.endswith(
                ".self_attn.qkv_proj.bias"
            ):
                field = "weight" if target.endswith(".weight") else "bias"
                layer_prefix = target.rsplit(".self_attn.", 1)[0]
                q_t, k_t, v_t = value.split((q_width, kv_width, kv_width), dim=0)
                _assign(f"{layer_prefix}.self_attn.q_proj.{field}", q_t, name)
                _assign(f"{layer_prefix}.self_attn.k_proj.{field}", k_t, name)
                _assign(f"{layer_prefix}.self_attn.v_proj.{field}", v_t, name)
                continue

            if target.endswith(".gate_up_proj.weight") or target.endswith(".gate_up_proj.bias"):
                field = "weight" if target.endswith(".weight") else "bias"
                mlp_prefix = target[: -len(f".gate_up_proj.{field}")]
                half = int(value.shape[0]) // 2
                g_t, u_t = value.split((half, half), dim=0)
                _assign(f"{mlp_prefix}.gate_proj.{field}", g_t, name)
                _assign(f"{mlp_prefix}.up_proj.{field}", u_t, name)
                continue

            if target == "lm_head.weight" and model.config.tie_word_embeddings:
                continue
            _assign(target, value, name)
        del shard_data
        gc.collect()

    if pending_experts:
        raise GenericTrainingModelError(
            f"Incomplete MoE experts left unpacked in layers: {sorted(pending_experts.keys())}"
        )
    if loaded != len(params):
        missing = sorted(set(params) - seen)
        raise GenericTrainingModelError(
            f"loaded {loaded}/{len(params)} dense parameters; missing={missing[:5]}"
        )
    return {
        "loaded_dense": loaded,
        "packed_moe_layers": packed_layers,
        "shards": len(shards),
        "unexpected": len(unexpected),
    }


__all__ = [
    "CausalLMGeometry",
    "GenericCausalLMConfig",
    "GenericCausalLMForTraining",
    "GenericTrainingGatedDeltaNet",
    "GenericTrainingMLA",
    "GenericTrainingModelError",
    "GenericTrainingPlainMLP",
    "GenericTrainingRotary",
    "MTPOutput",
    "ManifestCausalLMForTraining",
    "MultiTokenPredictionHead",
    "OffsetRMSNorm",
    "PortableRotaryCache",
    "RotaryCache",
    "load_generic_weights",
    "load_generic_weights_streaming_quantized",
    "load_mtp_weights",
]
