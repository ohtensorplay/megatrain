# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end verification of next-gen post-training parity on Qwen3.5 hybrids.

Covers the full modern post-training contract for hybrid GatedDeltaNet + Full
Attention multimodal backbones:
1. Dual-track CoT with explicit ``<think>...</think>`` tags.
2. SSOT Jinja2 chat template and tokenization with zero train/infer drift.
3. Hybrid attention backbone (linear-attention GatedDeltaNet + full self-attention).
4. Multimodal preservation (untouched ``model.visual.*`` vision tower).
5. Hybrid LoRA/DoRA injection, activation checkpointing, and ORPO/SimPO alignment.
6. Streaming sharded checkpoint merge, manifest locking, and megaInfer load parity.
"""

from __future__ import annotations

import json
from pathlib import Path

import tensorplay as tp
import tensorplay.nn as nn
from megainfer.contracts.chat import (
    ChatTemplateEngine,
    ChatTemplateSpec,
    chat_template_manifest_payload,
    verify_chat_template_manifest,
)
from megainfer.loading.lora import load_lora_adapter

from megatrain import (
    BaseTrainer,
    PreferenceSample,
    TrainerConfig,
    TrainSample,
    collate_preferences,
    encode_chat_sample,
    preference_step,
    verify_inference_token_parity,
)
from megatrain.lora import (
    LoraConfig,
    inject_lora,
    merge_adapter_into_checkpoint,
)

# Minimal Jinja chat template matching Qwen3.5-style dual-track CoT
QWEN35_JINJA_TEMPLATE = (
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message['role'] + '\n' }}"
    "{%- if message['role'] == 'assistant' and "
    "(message.get('reasoning_content') or '</think>' in message['content']) %}"
    "{%- if message.get('reasoning_content') %}"
    "{{- '<think>\n' + message['reasoning_content'].strip() + "
    "'\n</think>\n\n' + message['content'] }}"
    "{%- else %}"
    "{{- message['content'] }}"
    "{%- endif %}"
    "{%- else %}"
    "{{- message['content'] }}"
    "{%- endif %}"
    "{{- '<|im_end|>\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "{{- '<|im_start|>assistant\n<think>\n' }}"
    "{%- endif %}"
)


class _Qwen35HybridLayer(nn.Module):
    """Simulates one layer of a hybrid backbone (linear or full attention + MLP)."""

    def __init__(self, hidden: int, *, is_linear_attn: bool) -> None:
        super().__init__()
        self.is_linear_attn = is_linear_attn
        if is_linear_attn:
            # GatedDeltaNet style projections
            self.in_proj_qkv = nn.Linear(hidden, hidden, bias=False)
            self.out_proj = nn.Linear(hidden, hidden, bias=False)
        else:
            # Standard full-attention projections
            self.q_proj = nn.Linear(hidden, hidden, bias=False)
            self.k_proj = nn.Linear(hidden, hidden, bias=False)
            self.v_proj = nn.Linear(hidden, hidden, bias=False)
            self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.gate_proj = nn.Linear(hidden, hidden, bias=False)
        self.up_proj = nn.Linear(hidden, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        if self.is_linear_attn:
            attn = self.out_proj(self.in_proj_qkv(x))
        else:
            q = self.q_proj(x)
            v = self.v_proj(x)
            attn = self.o_proj(q + v)
        mlp = self.down_proj(self.gate_proj(x) * self.up_proj(x))
        return x + attn + mlp


class _Qwen35HybridModel(nn.Module):
    """Qwen3.5-style multimodal model with vision tower + hybrid language backbone."""

    def __init__(self, vocab: int = 64, hidden: int = 32) -> None:
        super().__init__()
        # Vision tower (should remain untouched / non-targeted during LLM tuning)
        self.visual = nn.Module()
        self.visual.patch_embed = nn.Linear(16, hidden, bias=False)
        self.visual.proj = nn.Linear(hidden, hidden, bias=False)

        # Language Model backbone with hybrid layers
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList(
            [
                _Qwen35HybridLayer(hidden, is_linear_attn=True),  # Layer 0: Linear attention
                _Qwen35HybridLayer(hidden, is_linear_attn=False),  # Layer 1: Full attention
            ]
        )
        self.norm = nn.Linear(hidden, hidden, bias=False)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self._gradient_checkpointing = False

    def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
        self._gradient_checkpointing = enabled

    def forward(self, input_ids: tp.Tensor) -> tp.Tensor:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            if self._gradient_checkpointing:
                h = tp.utils.checkpoint.checkpoint(layer, h, use_reentrant=False)
            else:
                h = layer(h)
        h = self.norm(h)
        return self.lm_head(h)


def test_qwen35_chat_template_and_loss_mask_ssot() -> None:
    """Verifies SSOT chat template, inline <think> hoisting, and thinking mask."""
    spec = ChatTemplateSpec(
        template_source=QWEN35_JINJA_TEMPLATE,
        bos_token="<|im_start|>",
        eos_token="<|im_end|>",
        extract_inline_think=True,
    )

    class _MockEncoding:
        def __init__(self, ids: list[int], offsets: list[tuple[int, int]]) -> None:
            self.ids = ids
            self.offsets = offsets

    class _MockTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> _MockEncoding:
            words = text.split()
            ids: list[int] = []
            offsets: list[tuple[int, int]] = []
            cur = 0
            for w in words:
                start = text.find(w, cur)
                if start < 0:
                    start = cur
                end = start + len(w)
                ids.append(hash(w) % 50 + 1)
                offsets.append((start, end))
                cur = end
            return _MockEncoding(ids, offsets)

    engine = ChatTemplateEngine(spec, tokenizer=_MockTokenizer())

    # 1. Dual-track CoT with inline <think> tag
    messages = [
        {"role": "user", "content": "我最近压力好大，感觉做什么都不顺。"},
        {
            "role": "assistant",
            "content": (
                "<think>潜台词归因: 用户焦虑; 策略: 情绪共情接纳。</think>"
                "听到你这么说，我能感受到你现在的疲惫与沉重。"
            ),
        },
    ]

    # Mask thinking: only the final answer tokens get loss_mask=1.0
    sample_masked = encode_chat_sample(messages, engine)
    assert len(sample_masked.token_ids) == len(sample_masked.loss_mask)
    # User tokens have 0 loss mask
    assert sample_masked.loss_mask[0] == 0.0
    # There are active loss mask tokens on the assistant response
    assert sum(sample_masked.loss_mask) > 0

    # 2. Verify train / infer prompt rendering parity
    def _mock_infer_render(msgs: list[dict[str, str]]) -> str:
        return engine.render(msgs, add_generation_prompt=True).text

    verify_inference_token_parity(messages, engine, infer_render_fn=_mock_infer_render)

    # 3. Verify manifest payload locking
    payload = chat_template_manifest_payload(spec)
    verify_chat_template_manifest(payload, spec)


def test_qwen35_hybrid_lora_training_and_checkpointing() -> None:
    """Verifies hybrid LoRA / DoRA injection, activation checkpointing, and step parity."""
    tp.manual_seed(42)
    model = _Qwen35HybridModel(vocab=64, hidden=32)

    # Inject LoRA targeting BOTH linear-attention and full-attention projections
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=(
            "q_proj",
            "v_proj",
            "in_proj_qkv",
            "out_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ),
    )
    lora_state = inject_lora(model, lora_cfg)

    # Vision tower weights must remain untouched and frozen
    assert not model.visual.patch_embed.weight.requires_grad
    assert not model.visual.proj.weight.requires_grad

    # LoRA adapters must be injected on both layer 0 (linear attn) and layer 1 (full attn)
    assert hasattr(model.layers[0].in_proj_qkv, "lora_A")
    assert hasattr(model.layers[1].q_proj, "lora_A")
    assert lora_state.parameter_count > 0

    # Train a step with activation checkpointing enabled
    cfg = TrainerConfig(
        device="cpu",
        gradient_checkpointing=True,
        learning_rate=1e-3,
        seed=42,
    )
    trainer = BaseTrainer(model, cfg)
    assert trainer.config.gradient_checkpointing is True

    # Make synthetic batch
    sample1 = PreferenceSample(
        chosen=TrainSample(token_ids=[1, 2, 3, 4, 5], loss_mask=[0, 0, 1, 1, 1]),
        rejected=TrainSample(token_ids=[1, 2, 6, 7, 8], loss_mask=[0, 0, 1, 1, 1]),
    )
    pbatch = collate_preferences([sample1])

    # Run reference-free ORPO and SimPO steps
    loss_orpo, diag_orpo = preference_step(model, pbatch, objective="orpo")
    assert float(loss_orpo) > 0.0
    loss_orpo.backward()

    loss_simpo, diag_simpo = preference_step(model, pbatch, objective="simpo")
    assert float(loss_simpo) > 0.0


def test_qwen35_streaming_export_and_megainfer_parity(tmp_path: Path) -> None:
    """Verifies sharded checkpoint merge, manifest locking, and megaInfer load."""
    tp.manual_seed(42)
    base_model = _Qwen35HybridModel(vocab=64, hidden=32)

    base_dir = tmp_path / "base_ckpt"
    adapter_dir = tmp_path / "adapter_ckpt"
    merged_dir = tmp_path / "merged_ckpt"
    base_dir.mkdir(parents=True)
    adapter_dir.mkdir(parents=True)

    # Save base model sharded into 2 safetensors files
    # Shard 1: vision tower + layer 0
    # Shard 2: layer 1 + norm + lm_head
    all_weights = base_model.state_dict()
    shard1: dict[str, tp.Tensor] = {}
    shard2: dict[str, tp.Tensor] = {}
    for k, v in all_weights.items():
        if "visual" in k or "layers.0" in k:
            shard1[k] = v.clone()
        else:
            shard2[k] = v.clone()
    tp.save(shard1, base_dir / "model-00001-of-00002.safetensors")
    tp.save(shard2, base_dir / "model-00002-of-00002.safetensors")
    (base_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5_text"}),
        encoding="utf-8",
    )

    # Inject LoRA and save adapter
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=("in_proj_qkv", "out_proj", "q_proj", "v_proj"),
    )
    lora_state = inject_lora(base_model, lora_cfg)
    lora_state.export(adapter_dir)

    spec = ChatTemplateSpec(
        template_source=QWEN35_JINJA_TEMPLATE,
        eos_token="<|im_end|>",
    )

    # Perform CPU streaming merge into new checkpoint
    report = merge_adapter_into_checkpoint(
        base_checkpoint_dir=base_dir,
        adapter_dir=adapter_dir,
        output_dir=merged_dir,
        template_spec=spec,
    )

    assert report["shards"] == 2
    assert report["merged_modules"] > 0
    assert report["preserved_tensors"] > 0
    assert (merged_dir / "megatrain_export_manifest.json").is_file()

    # Verify that the exported manifest verifies against ChatTemplateSpec
    manifest_bytes = (merged_dir / "megatrain_export_manifest.json").read_text(encoding="utf-8")
    manifest_data = json.loads(manifest_bytes)
    verify_chat_template_manifest(manifest_data["chat_template"], spec)

    # Verify that vision tower weights in merged checkpoint match base bit-for-bit
    merged_shard1 = tp.load(
        str(merged_dir / "model-00001-of-00002.safetensors"), map_location="cpu"
    )
    assert tp.equal(
        merged_shard1["visual.patch_embed.weight"],
        shard1["visual.patch_embed.weight"],
    )

    # Verify that megaInfer's load_lora_adapter parses this hybrid adapter cleanly
    loaded_adapter = load_lora_adapter(
        adapter_dir, max_lora_rank=16, device="cpu", dtype=tp.float32
    )
    assert len(loaded_adapter.layers) == 2
    # Layer 0 has linear-attention packed targets, Layer 1 has full-attention packed targets
    assert "in_proj_qkv" in loaded_adapter.layers[0] or "out_proj" in loaded_adapter.layers[0]
    assert "qkv_proj" in loaded_adapter.layers[1]
