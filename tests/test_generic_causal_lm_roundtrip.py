# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Cross-repo round-trip tests between megaTrain and megaInfer.

Verifies the full closed loop without PyTorch or transformers:
1. Forward logits parity between megaTrain's GenericCausalLMForTraining and
   megaInfer's GenericCausalLM across multiple families (Llama, OLMo-2 QK-norm,
   Qwen2 QKV-bias).
2. Real BaseTrainer SFT step -> save_pretrained -> megaInfer inspector & CPU Engine.
3. Real LoRA SFT step -> PEFT export -> megaInfer load_lora_adapter.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import tensorplay as tp
from megainfer.adapters.inspector import inspect_checkpoint
from megainfer.contracts.request import SamplingParams
from megainfer.kernels.bindings import bind_kernel_plan
from megainfer.kernels.ops import KernelPolicy
from megainfer.loading.lora import load_lora_adapter
from megainfer.models import load_native_model
from megainfer.runtime.batch import BatchPhase, ExecutionBatch
from megainfer.runtime.cache import PagedKVCache
from megainfer.runtime.engine import Engine, EngineConfig

from megatrain import BaseTrainer, TrainerConfig, TrainSample, collate
from megatrain.lora import LoraConfig, inject_lora
from megatrain.models import GenericCausalLMForTraining
from megatrain.trainer import TensorBatch


def _write_hf_checkpoint(
    root: Path,
    *,
    model_type: str,
    qkv_bias: bool = False,
    qk_norm: bool = False,
    tied: bool = False,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    vocab, hidden, inter = 64, 32, 64
    heads, kv_heads = 2, 2
    head_dim = hidden // heads
    num_layers = 2
    config = {
        "model_type": model_type,
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": num_layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10_000.0,
        "tie_word_embeddings": tied,
        "qk_norm": qk_norm,
    }
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")

    tp.manual_seed(42)
    scale = 0.08
    weights: dict[str, tp.Tensor] = {
        "model.embed_tokens.weight": tp.randn((vocab, hidden), dtype=tp.float32) * scale,
        "model.norm.weight": tp.ones((hidden,), dtype=tp.float32),
    }
    if not tied:
        weights["lm_head.weight"] = tp.randn((vocab, hidden), dtype=tp.float32) * scale
    for i in range(num_layers):
        p = f"model.layers.{i}"
        weights[f"{p}.input_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        weights[f"{p}.post_attention_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            weights[f"{p}.self_attn.{proj}.weight"] = (
                tp.randn((hidden, hidden), dtype=tp.float32) * scale
            )
        if qkv_bias:
            for proj in ("q_proj", "k_proj", "v_proj"):
                weights[f"{p}.self_attn.{proj}.bias"] = (
                    tp.randn((hidden,), dtype=tp.float32) * scale
                )
        if qk_norm:
            weights[f"{p}.self_attn.q_norm.weight"] = tp.ones((head_dim,), dtype=tp.float32)
            weights[f"{p}.self_attn.k_norm.weight"] = tp.ones((head_dim,), dtype=tp.float32)
        weights[f"{p}.mlp.gate_proj.weight"] = tp.randn((inter, hidden), dtype=tp.float32) * scale
        weights[f"{p}.mlp.up_proj.weight"] = tp.randn((inter, hidden), dtype=tp.float32) * scale
        weights[f"{p}.mlp.down_proj.weight"] = tp.randn((hidden, inter), dtype=tp.float32) * scale
    tp.save(weights, root / "model.safetensors")
    return root


@pytest.mark.parametrize(
    ("model_type", "qkv_bias", "qk_norm", "tied"),
    [
        ("llama", False, False, False),
        ("olmo2", False, True, False),
        ("qwen2", True, False, True),
    ],
)
def test_forward_logits_match_megainfer_serving_model(
    tmp_path: Path,
    model_type: str,
    qkv_bias: bool,
    qk_norm: bool,
    tied: bool,
) -> None:
    ckpt = _write_hf_checkpoint(
        tmp_path / model_type,
        model_type=model_type,
        qkv_bias=qkv_bias,
        qk_norm=qk_norm,
        tied=tied,
    )
    train_model, report = GenericCausalLMForTraining.from_pretrained(
        ckpt, device="cpu", dtype=tp.float32
    )
    assert report["unexpected"] == 0

    policy = KernelPolicy(use_triton=False)
    bindings = bind_kernel_plan(policy, device="cpu", dtype=tp.float32)
    serving_model, _ = load_native_model(
        ckpt,
        device="cpu",
        dtype=tp.float32,
        kernel_policy=policy,
        kernel_bindings=bindings,
    )

    tokens = [3, 11, 27, 5, 19]
    train_batch = TensorBatch(
        collate([TrainSample(tokens, [1] * len(tokens))]),
        device="cpu",
    )
    train_logits = train_model(train_batch)[0]

    cache = PagedKVCache(
        num_layers=2,
        num_pages=4,
        page_size=4,
        num_kv_heads=2,
        head_dim=16,
        dtype=tp.float32,
        device="cpu",
    )
    positions = tp.arange(len(tokens), dtype=tp.int64)
    serving_batch = ExecutionBatch(
        input_ids=tp.tensor(tokens, dtype=tp.int64),
        positions=positions,
        slot_mapping=positions,
        block_tables=tp.tensor([[0, 1]], dtype=tp.int32),
        sequence_lengths=tp.tensor([len(tokens)], dtype=tp.int32),
        token_active=tp.ones(len(tokens), dtype=tp.bool),
        query_start_loc=(0, len(tokens)),
        query_lengths=(len(tokens),),
        context_lengths=(0,),
        phases=(BatchPhase.PREFILL,),
        page_size=4,
        sample_indices=tp.tensor([len(tokens) - 1], dtype=tp.int64),
    )
    serving_last_logits = serving_model(serving_batch, cache)[-1]

    max_diff = float((train_logits[-1] - serving_last_logits).abs().max().item())
    assert max_diff < 1e-4, f"{model_type} max_diff={max_diff}"


def test_sft_lora_export_and_full_checkpoint_roundtrip_to_megainfer(tmp_path: Path) -> None:
    ckpt = _write_hf_checkpoint(tmp_path / "base", model_type="llama")
    # Write a minimal tokenizer so megaInfer Engine can serve the saved checkpoint.
    from tokenizers import Tokenizer, models

    vocab = {f"tok{i}": i for i in range(64)}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="tok0"))
    tok.save(str(ckpt / "tokenizer.json"))
    (ckpt / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "eos_token": "tok63",
                "pad_token": None,
                "chat_template": "{% for m in messages %}{{ m['content'] }}{% endfor %}",
            }
        ),
        encoding="utf-8",
    )

    # 1. Full SFT step -> save_pretrained -> megaInfer inspect + CPU Engine serving.
    model, _ = GenericCausalLMForTraining.from_pretrained(ckpt, device="cpu", dtype=tp.float32)
    trainer = BaseTrainer(model, TrainerConfig(device="cpu", learning_rate=1e-2))
    batch = collate(
        [
            TrainSample([1, 2, 3, 4, 5], [0, 0, 1, 1, 1]),
            TrainSample([6, 7, 8, 9], [0, 1, 1, 1]),
        ]
    )
    metrics = trainer.train_step(batch)
    assert metrics["train/loss"] > 0.0

    saved_dir = model.save_pretrained(tmp_path / "trained_hf", copy_tokenizer_from=ckpt)
    inspection = inspect_checkpoint(saved_dir)
    assert inspection.status == "supported"
    assert inspection.weight_audit is not None
    assert inspection.weight_audit.complete is True

    engine = Engine(
        EngineConfig(
            model_path=str(saved_dir),
            device="cpu",
            dtype="bfloat16",
            use_triton=False,
            enable_cuda_graph=False,
            max_model_len=32,
            max_cache_tokens=32,
            max_num_sequences=2,
            max_num_batched_tokens=16,
            prefill_chunk_size=8,
            mixed_prefill_chunk_size=8,
            page_size=4,
            min_runtime_memory_bytes=1024,
        )
    )
    try:
        req = engine.add_request(
            [1, 2, 3, 4, 5],
            max_new_tokens=3,
            sampling=SamplingParams(temperature=0.0),
        )
        (res,) = engine.run_until_complete((req,))
        assert len(res.token_ids) == 3
    finally:
        engine.close()

    # 2. LoRA SFT step -> PEFT export -> megaInfer load_lora_adapter.
    lora_model, _ = GenericCausalLMForTraining.from_pretrained(ckpt, device="cpu", dtype=tp.float32)
    lora_state = inject_lora(
        lora_model,
        LoraConfig(r=4, lora_alpha=8, target_modules=("q_proj", "v_proj", "gate_proj")),
    )
    lora_trainer = BaseTrainer(lora_model, TrainerConfig(device="cpu", learning_rate=1e-2))
    lora_trainer.train_step(batch)

    adapter_dir = tmp_path / "peft_lora"
    lora_state.export(adapter_dir)
    loaded = load_lora_adapter(
        adapter_dir,
        max_lora_rank=16,
        dtype=tp.float32,
        device="cpu",
    )
    assert loaded.spec.r == 4
    assert loaded.spec.lora_alpha == 8
    assert len(loaded.layers) == 2
    assert set(loaded.layers[0].keys()) == {"qkv_proj", "gate_up_proj"}
    assert loaded.layers[0]["qkv_proj"].rank == 12  # 3 slices * r=4 (k_proj zero-padded)
    assert loaded.layers[0]["gate_up_proj"].rank == 8  # 2 slices * r=4 (up_proj zero-padded)


def test_generic_causal_lm_parallel_hooks_and_checkpointing(tmp_path: Path) -> None:
    """Verify GenericCausalLMForTraining exposes tp_plan, sparse MoE EP hook, and grad ckpt."""
    from megainfer.contracts import CausalLMGeometry

    from megatrain.moe import prepare_expert_parallel

    ckpt = _write_hf_checkpoint(tmp_path / "dense_hooks", model_type="llama")
    model, _ = GenericCausalLMForTraining.from_pretrained(ckpt, device="cpu", dtype=tp.float32)

    plan = model.tp_plan()
    assert plan["layers.0.self_attn.q_proj"] == "column"
    assert plan["layers.0.self_attn.o_proj"] == "row"
    assert plan["layers.1.mlp.gate_proj"] == "column"
    assert plan["layers.1.mlp.down_proj"] == "row"

    # Activation checkpointing forward/backward matches standard autograd closely.
    ids = tp.tensor([[1, 2, 3, 4, 5]], dtype=tp.long)
    model.train()
    logits_plain = model(ids)
    logits_plain.sum().backward()
    grad_plain = model.embed_tokens.weight.grad.clone()

    model.zero_grad()
    model.enable_gradient_checkpointing(True)
    logits_ckpt = model(ids)
    logits_ckpt.sum().backward()
    grad_ckpt = model.embed_tokens.weight.grad.clone()
    assert float((logits_plain - logits_ckpt).abs().max().item()) < 1e-5
    assert float((grad_plain - grad_ckpt).abs().max().item()) < 1e-5

    # Sparse GenericTrainingMoE satisfies prepare_expert_parallel protocol (group=None -> world=1).
    moe_cfg = CausalLMGeometry(
        model_type="mixtral",
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        num_experts=4,
        experts_per_token=2,
        moe_intermediate_size=16,
    )
    moe_model = GenericCausalLMForTraining(moe_cfg, device="cpu", dtype=tp.float32)
    sharded = prepare_expert_parallel(moe_model, None)
    assert any("experts.0." in name for name in sharded)
    out = moe_model(tp.tensor([[1, 2, 3, 4]], dtype=tp.long))
    out.sum().backward()
    assert moe_model.layers[0].mlp.gate.weight.grad is not None
