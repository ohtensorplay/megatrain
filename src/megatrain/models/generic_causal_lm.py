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

import json
import shutil
from pathlib import Path
from typing import Any

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from megainfer.contracts.geometry import CausalLMGeometry
from megainfer.contracts.quant import dequantize_fp8_blockwise as _dequantize_fp8
from megainfer.contracts.rotary import RotaryCache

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


def _causal_mask(length: int, dtype: Any, device: Any) -> Any:
    key = (length, str(dtype), str(device))
    mask = _CAUSAL_MASKS.get(key)
    if mask is None:
        rows = [[0.0 if j <= i else -1e4 for j in range(length)] for i in range(length)]
        mask = tp.tensor(rows, dtype=dtype).to(device)
        _CAUSAL_MASKS[key] = mask
    return mask


class GenericTrainingAttention(nn.Module):
    def __init__(
        self,
        config: CausalLMGeometry,
        layer_index: int,
        *,
        device: Any,
        dtype: Any,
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
        position_ids: tp.Tensor,
        attention_mask: tp.Tensor,
    ) -> tp.Tensor:
        batch, length, _ = hidden.shape
        q_raw = self.q_proj(hidden)
        attn_gate = None
        if self.attn_output_gate:
            q_pair = q_raw.reshape(batch, length, self.num_heads, 2, self.head_dim)
            q = q_pair[:, :, :, 0, :]
            attn_gate = q_pair[:, :, :, 1, :].reshape(batch, length, self.num_heads * self.head_dim)
        else:
            q = q_raw.reshape(batch, length, self.num_heads, self.head_dim)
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
        if self.use_rope:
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

        scale = self.attention_multiplier or (self.head_dim**-0.5)
        if self.sinks is not None or self.sliding_window > 0:
            repeats = self.num_heads // self.num_kv_heads
            k_full = k.repeat_interleave(repeats, dim=1) if repeats > 1 else k
            v_full = v.repeat_interleave(repeats, dim=1) if repeats > 1 else v
            q_pos = tp.arange(length, device=hidden.device).unsqueeze(1)
            kv_pos = tp.arange(length, device=hidden.device).unsqueeze(0)
            allowed = kv_pos <= q_pos
            if self.sliding_window > 0:
                allowed = allowed & (kv_pos > (q_pos - self.sliding_window))
            pad_ok = attention_mask.to(tp.bool).reshape(batch, 1, 1, length)
            allowed = allowed.reshape(1, 1, length, length) & pad_ok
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
            else:
                causal = _causal_mask(length, hidden.dtype, hidden.device)
                padding = (1.0 - attention_mask.to(hidden.dtype)) * -1e4
                mask = causal.reshape(1, 1, length, length) + padding.reshape(batch, 1, 1, length)
                sdpa_kwargs: dict[str, Any] = {"attn_mask": mask, "enable_gqa": True}
                if self.attention_multiplier:
                    sdpa_kwargs["scale"] = self.attention_multiplier
                attended = F.scaled_dot_product_attention(q, k, v, **sdpa_kwargs)
        flat = attended.transpose(1, 2).reshape(batch, length, -1)
        if attn_gate is not None:
            flat = flat * tp.sigmoid(attn_gate)
        return self.o_proj(flat)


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

        causal = _causal_mask(length, hidden.dtype, hidden.device)
        padding = (1.0 - attention_mask.to(hidden.dtype)) * -1e4
        mask = causal.reshape(1, 1, length, length) + padding.reshape(batch, 1, 1, length)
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

    def __init__(self, config: CausalLMGeometry, *, device: Any, dtype: Any) -> None:
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.experts_per_token
        self.norm_topk_prob = config.norm_topk_prob
        self.scoring_func = config.moe_scoring_func
        self.routed_scaling_factor = config.routed_scaling_factor
        self.group = None
        self.world = 1
        self.rank = 0
        self.local_experts = config.num_experts
        self.expert_start = 0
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
            [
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

    def forward(self, hidden: tp.Tensor) -> tp.Tensor:
        batch, seq_len, width = hidden.shape
        flat = hidden.reshape(-1, width)
        if self.group is not None and self.world > 1:
            from megatrain.moe import _AllReduceSum, _ExpertGateLinear, _SumGradAcrossGroup

            routed_input = _SumGradAcrossGroup.apply(flat, self.group)
            router_logits = _ExpertGateLinear.apply(routed_input, self.gate.weight, self.group)
            if self.gate.bias is not None:
                router_logits = router_logits + self.gate.bias
        else:
            router_logits = self.gate(flat)
        score_bias = getattr(self.gate, "e_score_correction_bias", None)
        if self.scoring_func == "sigmoid":
            scores = tp.sigmoid(router_logits.float())
            choice = scores + score_bias.float() if score_bias is not None else scores
            _, topk_ids = tp.topk(choice, self.top_k, dim=-1)
            topk_weights = scores.gather(-1, topk_ids)
        else:
            probs = tp.softmax(router_logits.float(), dim=-1)
            topk_weights, topk_ids = tp.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weights = topk_weights.to(hidden.dtype)

        out = tp.zeros_like(flat)
        for local_idx in range(self.local_experts):
            global_expert = self.expert_start + local_idx
            matched = topk_ids == global_expert
            token_index = matched.any(dim=-1).nonzero().reshape(-1)
            if token_index.numel() == 0:
                continue
            gate_weight = (topk_weights * matched.to(topk_weights.dtype)).sum(dim=-1, keepdim=True)[
                token_index
            ]
            expert_out = self.experts[local_idx](flat[token_index]) * gate_weight
            out = out.index_add(0, token_index, expert_out)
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
    """Differentiable Qwen3.5 / Qwen3-Next GatedDeltaNet linear-attention layer."""

    def __init__(
        self,
        config: CausalLMGeometry,
        *,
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

    def forward(
        self,
        hidden: tp.Tensor,
        rotary: RotaryCache,
        position_ids: tp.Tensor,
        attention_mask: tp.Tensor,
    ) -> tp.Tensor:
        del rotary, position_ids, attention_mask
        batch, seq_len, _ = hidden.shape
        mixed_qkv = self.in_proj_qkv(hidden)
        z = self.in_proj_z(hidden)
        b = self.in_proj_b(hidden)
        a = self.in_proj_a(hidden)

        # Causal depthwise Conv1d with left zero-padding (kernel_size - 1) + SiLU.
        inp = mixed_qkv.transpose(1, 2)
        if self.conv_kernel_dim > 1:
            pad = tp.zeros(
                (batch, self.conv_width, self.conv_kernel_dim - 1),
                dtype=inp.dtype,
                device=inp.device,
            )
            inp = tp.cat((pad, inp), dim=-1)
        conv_out = F.silu(self.conv1d(inp).transpose(1, 2))

        q, k, v = conv_out.split((self.key_width, self.key_width, self.value_width), dim=-1)
        q = q.reshape(batch, seq_len, self.num_key_heads, self.key_head_dim)
        k = k.reshape(batch, seq_len, self.num_key_heads, self.key_head_dim)
        v = v.reshape(batch, seq_len, self.num_value_heads, self.value_head_dim)
        if self.key_repeat > 1:
            q = q.repeat_interleave(self.key_repeat, dim=2)
            k = k.repeat_interleave(self.key_repeat, dim=2)

        state = tp.zeros(
            (batch, self.num_value_heads, self.key_head_dim, self.value_head_dim),
            dtype=tp.float32,
            device=hidden.device,
        )
        outputs: list[tp.Tensor] = []
        for t in range(seq_len):
            qt = q[:, t].float()
            qt = qt * tp.rsqrt(qt.square().sum(dim=-1, keepdim=True) + 1e-6)
            kt = k[:, t].float()
            kt = kt * tp.rsqrt(kt.square().sum(dim=-1, keepdim=True) + 1e-6)
            vt = v[:, t].float()
            decay = tp.exp(-tp.exp(self.A_log) * F.softplus(a[:, t].float() + self.dt_bias))
            beta = tp.sigmoid(b[:, t].float())
            state = state * decay[:, :, None, None]
            mem = tp.einsum("bhkv,bhk->bhv", state, kt)
            delta = (vt - mem) * beta[:, :, None]
            state = state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
            out_t = tp.einsum("bhkv,bhk->bhv", state, qt * self.scale)
            outputs.append(out_t.to(hidden.dtype))
        core = tp.stack(outputs, dim=1)
        nf = core.reshape(-1, self.value_head_dim).float()
        nf = nf * tp.rsqrt(nf.square().mean(dim=-1, keepdim=True) + self.eps)
        nf = nf * self.norm.weight.float()
        gated = (nf * F.silu(z.reshape(-1, self.value_head_dim).float())).to(hidden.dtype)
        return self.out_proj(gated.reshape(batch, seq_len, self.value_width))


class GenericTrainingDecoderLayer(nn.Module):
    def __init__(
        self,
        config: CausalLMGeometry,
        layer_index: int,
        *,
        device: Any,
        dtype: Any,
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
            self.mlp: nn.Module = GenericTrainingMoE(config, device=device, dtype=dtype)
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
    ) -> tp.Tensor:
        residual = hidden
        normed = self.input_layernorm(hidden)
        if self.is_gdn:
            assert self.linear_attn is not None
            attn_out = self.linear_attn(normed, rotary, position_ids, attention_mask)
        else:
            assert self.self_attn is not None
            attn_out = self.self_attn(normed, rotary, position_ids, attention_mask)
        if self.parallel_attn_mlp:
            mlp_out = self.mlp(normed)
            return residual + (attn_out + mlp_out) * self.residual_multiplier
        assert self.post_attention_layernorm is not None
        if self.post_norm_sandwich:
            attn_out = self.post_attention_layernorm(attn_out)
            hidden = residual + attn_out * self.residual_multiplier
            residual = hidden
            assert self.pre_feedforward_layernorm is not None
            assert self.post_feedforward_layernorm is not None
            hidden = self.pre_feedforward_layernorm(hidden)
            hidden = self.mlp(hidden)
            hidden = self.post_feedforward_layernorm(hidden)
            return residual + hidden * self.residual_multiplier
        hidden = residual + attn_out * self.residual_multiplier
        residual = hidden
        hidden = self.post_attention_layernorm(hidden)
        hidden = self.mlp(hidden)
        return residual + hidden * self.residual_multiplier


class GenericCausalLMForTraining(nn.Module):
    """Standalone autograd-ready trainer model for any manifest or HF Day-0 LM."""

    def __init__(
        self,
        config: CausalLMGeometry,
        *,
        device: Any = "cuda",
        dtype: Any = tp.bfloat16,
    ) -> None:
        super().__init__()
        self.config = config
        self.device = tp.device(device)
        self.dtype = dtype
        self.cp_group: Any = None
        self.gradient_checkpointing: bool = False
        self._source_root: Path | None = None
        self._source_config_path: Path | None = None
        self._source_manifest_path: Path | None = None
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, device=device, dtype=dtype
        )
        self.rotary = RotaryCache(config, device=device)
        self.layers = nn.ModuleList(
            [
                GenericTrainingDecoderLayer(config, idx, device=device, dtype=dtype)
                for idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = _make_norm(
            config.hidden_size,
            config.rms_norm_eps,
            norm_type=config.norm_type,
            norm_bias=config.norm_bias,
            offset=config.offset_rms_norm,
            device=device,
            dtype=dtype,
        )
        if config.tie_word_embeddings:
            self.lm_head: nn.Linear | None = None
        else:
            self.lm_head = nn.Linear(
                config.hidden_size,
                config.vocab_size,
                bias=False,
                device=device,
                dtype=dtype,
            )

    def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
        """Toggle activation recomputation per decoder layer during training."""
        self.gradient_checkpointing = bool(enabled)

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
    ) -> tuple[GenericCausalLMForTraining, dict[str, int]]:
        root = Path(model_path)
        pkg_dir = root if root.is_dir() else root.parent
        config = CausalLMGeometry.from_path(root)
        model = cls(config, device=device, dtype=dtype)
        model._source_root = pkg_dir
        manifest_file = pkg_dir / "manifest.json"
        if manifest_file.is_file():
            model._source_manifest_path = manifest_file
        cfg_file = pkg_dir / "config.json"
        if cfg_file.is_file():
            model._source_config_path = cfg_file
        return model, load_generic_weights(model, pkg_dir)

    def forward(
        self,
        batch: Any = None,
        attention_mask: tp.Tensor | None = None,
        *,
        inputs_embeds: tp.Tensor | None = None,
    ) -> tp.Tensor:
        if inputs_embeds is not None:
            hidden = inputs_embeds
            bsz, seq_len = int(hidden.shape[0]), int(hidden.shape[1])
            mask = (
                attention_mask
                if attention_mask is not None
                else tp.ones((bsz, seq_len), dtype=tp.long, device=hidden.device)
            )
            position_ids = tp.broadcast_to(
                tp.arange(0, seq_len, dtype=tp.long).to(hidden.device).reshape(1, -1),
                (bsz, seq_len),
            )
        else:
            if hasattr(batch, "input_ids"):
                input_ids = batch.input_ids
                mask = getattr(batch, "attention_mask", attention_mask)
            else:
                input_ids = batch
                mask = attention_mask
            if mask is None:
                mask = tp.ones(input_ids.shape, dtype=tp.long, device=input_ids.device)
            position_ids = tp.broadcast_to(
                tp.arange(0, input_ids.shape[1], dtype=tp.long).to(input_ids.device).reshape(1, -1),
                input_ids.shape,
            )
            hidden = self.embed_tokens(input_ids) * self.config.embedding_multiplier
        num_loops = max(1, self.config.num_loops)
        use_ckpt = self.gradient_checkpointing and self.training
        ckpt_fn = None
        if use_ckpt:
            from tensorplay.utils.checkpoint import checkpoint as ckpt_fn
        for loop_idx in range(num_loops):
            for layer in self.layers:
                if getattr(layer, "self_attn", None) is not None:
                    layer.self_attn.cp_group = self.cp_group
                if use_ckpt and ckpt_fn is not None:
                    hidden = ckpt_fn(
                        layer, hidden, self.rotary, position_ids, mask, use_reentrant=False
                    )
                else:
                    hidden = layer(hidden, self.rotary, position_ids, mask)
            if loop_idx + 1 < num_loops and not self.config.skip_loop_final_norm:
                hidden = self.norm(hidden)
        hidden = self.norm(hidden)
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
        parameter.data = tensor.to(device=model.device, dtype=model.dtype)
        if target not in seen:
            seen.add(target)
            loaded += 1

    # Load all shards (pairing any FP8 weights with their *_scale_inv tensors).
    raw_weights: dict[str, tp.Tensor] = {}
    scale_invs: dict[str, tp.Tensor] = {}
    for shard in shards:
        shard_data = tp.load(str(shard), map_location="cpu", mmap=True)
        for name, value in shard_data.items():
            if name.endswith((".k_scale", ".v_scale", ".q_scale")):
                continue
            if name.endswith("_scale_inv"):
                scale_invs[name[: -len("_scale_inv")]] = value
            else:
                raw_weights[name] = value

    for name, value in raw_weights.items():
        if "float8" in str(value.dtype).lower():
            scale = scale_invs.get(name)
            value = _dequantize_fp8(value, scale) if scale is not None else value.float()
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
            continue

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
            continue

        if target.endswith(".gate_up_proj.weight") or target.endswith(".gate_up_proj.bias"):
            field = "weight" if target.endswith(".weight") else "bias"
            mlp_prefix = target[: -len(f".gate_up_proj.{field}")]
            half = int(value.shape[0]) // 2
            g_t, u_t = value.split((half, half), dim=0)
            _assign(f"{mlp_prefix}.gate_proj.{field}", g_t, name)
            _assign(f"{mlp_prefix}.up_proj.{field}", u_t, name)
            continue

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
            continue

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
            continue

        if target.endswith(".mlp.experts.gate_up_proj_bias"):
            layer_prefix = target[: -len(".mlp.experts.gate_up_proj_bias")]
            for e_idx in range(cfg.num_experts):
                gb, ub = value[e_idx].split(
                    (cfg.moe_intermediate_size, cfg.moe_intermediate_size), dim=0
                )
                _assign(f"{layer_prefix}.mlp.experts.{e_idx}.gate_proj.bias", gb, name)
                _assign(f"{layer_prefix}.mlp.experts.{e_idx}.up_proj.bias", ub, name)
            continue

        if target.endswith(".mlp.experts.down_proj_bias"):
            layer_prefix = target[: -len(".mlp.experts.down_proj_bias")]
            for e_idx in range(cfg.num_experts):
                _assign(
                    f"{layer_prefix}.mlp.experts.{e_idx}.down_proj.bias",
                    value[e_idx],
                    name,
                )
            continue

        if target == "lm_head.weight" and model.config.tie_word_embeddings:
            continue
        _assign(target, value, name)

    if loaded != len(params):
        missing = sorted(set(params) - seen)
        raise GenericTrainingModelError(
            f"loaded {loaded}/{len(params)} parameters; missing={missing[:5]}"
        )
    return {"loaded": loaded, "shards": len(shards), "unexpected": len(unexpected)}


__all__ = [
    "CausalLMGeometry",
    "GenericCausalLMConfig",
    "GenericCausalLMForTraining",
    "GenericTrainingMLA",
    "GenericTrainingModelError",
    "GenericTrainingPlainMLP",
    "GenericTrainingRotary",
    "ManifestCausalLMForTraining",
    "OffsetRMSNorm",
    "PortableRotaryCache",
    "RotaryCache",
    "load_generic_weights",
]
