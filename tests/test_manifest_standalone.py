# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""SSOT & runtime-isolation tests for megaTrain on ``megainfer.contracts``.

Verifies:
1. ``ManifestCausalLMForTraining`` loads and trains directly from a schema-v1
   ``manifest.json`` (including unregistered custom ``model_type``), Sparse MoE,
   and Looped decoders using the shared ``megainfer.contracts`` SSOT with zero
   duplicated config/RoPE code.
2. ``MiniCPM4ForCausalLM`` and ``QLoRALinear`` run cleanly on CPU.
3. Subprocess isolation confirms importing & running ``megatrain.models.*``
   loads ONLY pure ``megainfer.contracts.*`` — never ``megainfer.runtime``,
   ``megainfer.kernels``, ``megainfer.gateway``, ``megainfer.models``, ``triton``, or
   ``fastapi`` — and verifies exact object identity with ``megainfer.contracts``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import tensorplay as tp
import tensorplay.nn as nn

from megatrain import BaseTrainer, TrainerConfig, TrainSample, collate
from megatrain.lora.qlora import QLoRAConfig, inject_qlora
from megatrain.models import (
    CausalLMGeometry,
    ManifestCausalLMForTraining,
    MiniCPM4ForCausalLM,
)


def _write_minimal_manifest_package(
    root: Path,
    *,
    model_type: str = "acme_standalone_v1",
    num_experts: int = 0,
    num_loops: int = 1,
    expert_naming: str = "mlp",
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    vocab, hidden, inter = 48, 16, 32
    heads, kv_heads, head_dim = 2, 2, 8
    num_layers = 2

    tp.manual_seed(7)
    scale = 0.08
    weights: dict[str, tp.Tensor] = {
        "model.embed_tokens.weight": tp.randn((vocab, hidden), dtype=tp.float32) * scale,
        "model.norm.weight": tp.ones((hidden,), dtype=tp.float32),
        "lm_head.weight": tp.randn((vocab, hidden), dtype=tp.float32) * scale,
    }
    manifest_weights: list[dict[str, object]] = [
        {
            "name": "embed_tokens.weight",
            "shape": [vocab, hidden],
            "dtype": "float32",
            "sources": ["model.embed_tokens.weight"],
            "transform": "identity",
            "alias_of": "",
        },
        {
            "name": "norm.weight",
            "shape": [hidden],
            "dtype": "float32",
            "sources": ["model.norm.weight"],
            "transform": "identity",
            "alias_of": "",
        },
        {
            "name": "lm_head.weight",
            "shape": [vocab, hidden],
            "dtype": "float32",
            "sources": ["lm_head.weight"],
            "transform": "identity",
            "alias_of": "",
        },
    ]

    for i in range(num_layers):
        p = f"model.layers.{i}"
        weights[f"{p}.input_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        weights[f"{p}.post_attention_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            weights[f"{p}.self_attn.{proj}.weight"] = (
                tp.randn((hidden, hidden), dtype=tp.float32) * scale
            )
        if num_experts > 0:
            if expert_naming == "block_sparse_moe":
                gate_src = f"{p}.block_sparse_moe.gate.weight"
                weights[gate_src] = tp.randn((num_experts, hidden), dtype=tp.float32) * scale
                down_srcs = []
                for e in range(num_experts):
                    weights[f"{p}.block_sparse_moe.experts.{e}.w1.weight"] = (
                        tp.randn((inter, hidden), dtype=tp.float32) * scale
                    )
                    weights[f"{p}.block_sparse_moe.experts.{e}.w3.weight"] = (
                        tp.randn((inter, hidden), dtype=tp.float32) * scale
                    )
                    w2_key = f"{p}.block_sparse_moe.experts.{e}.w2.weight"
                    weights[w2_key] = tp.randn((hidden, inter), dtype=tp.float32) * scale
                    down_srcs.append(w2_key)
                manifest_weights.append(
                    {
                        "name": f"layers.{i}.mlp.experts_down.weight",
                        "shape": [num_experts, hidden, inter],
                        "dtype": "float32",
                        "sources": down_srcs,
                        "transform": "stack_experts",
                        "alias_of": "",
                    }
                )
            else:
                weights[f"{p}.mlp.gate.weight"] = (
                    tp.randn((num_experts, hidden), dtype=tp.float32) * scale
                )
                down_srcs = []
                for e in range(num_experts):
                    weights[f"{p}.mlp.experts.{e}.gate_proj.weight"] = (
                        tp.randn((inter, hidden), dtype=tp.float32) * scale
                    )
                    weights[f"{p}.mlp.experts.{e}.up_proj.weight"] = (
                        tp.randn((inter, hidden), dtype=tp.float32) * scale
                    )
                    dkey = f"{p}.mlp.experts.{e}.down_proj.weight"
                    weights[dkey] = tp.randn((hidden, inter), dtype=tp.float32) * scale
                    down_srcs.append(dkey)
                manifest_weights.append(
                    {
                        "name": f"layers.{i}.mlp.experts_down.weight",
                        "shape": [num_experts, hidden, inter],
                        "dtype": "float32",
                        "sources": down_srcs,
                        "transform": "stack_experts",
                        "alias_of": "",
                    }
                )
        else:
            weights[f"{p}.mlp.gate_proj.weight"] = (
                tp.randn((inter, hidden), dtype=tp.float32) * scale
            )
            weights[f"{p}.mlp.up_proj.weight"] = tp.randn((inter, hidden), dtype=tp.float32) * scale
            weights[f"{p}.mlp.down_proj.weight"] = (
                tp.randn((hidden, inter), dtype=tp.float32) * scale
            )
            manifest_weights.append(
                {
                    "name": f"layers.{i}.mlp.down_proj.weight",
                    "shape": [hidden, inter],
                    "dtype": "float32",
                    "sources": [f"{p}.mlp.down_proj.weight"],
                    "transform": "identity",
                    "alias_of": "",
                }
            )

    tp.save(weights, root / "model.safetensors")
    manifest = {
        "schema_version": 1,
        "metadata": {
            "model_type": model_type,
            "architecture": "CustomManifestForCausalLM",
            "vocab_size": vocab,
            "hidden_size": hidden,
            "num_layers": num_layers,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10_000.0,
            "tie_word_embeddings": False,
            "qk_norm": False,
            "qkv_bias": False,
            "num_experts": num_experts,
            "experts_per_token": 2 if num_experts > 0 else 0,
            "moe_intermediate_size": inter if num_experts > 0 else 0,
            "norm_topk_prob": num_experts > 0,
            "decoder_sparse_step": 1,
            "mlp_only_layers": [],
            "num_loops": num_loops,
            "skip_loop_final_norm": False,
        },
        "weights": manifest_weights,
        "states": [],
        "buffers": [],
        "kernels": [],
        "programs": [],
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return root


def test_manifest_dense_moe_and_looped_training_standalone(tmp_path: Path) -> None:
    batch = collate(
        [
            TrainSample([1, 2, 3, 4, 5], [0, 0, 1, 1, 1]),
            TrainSample([6, 7, 8, 9], [0, 1, 1, 1]),
        ]
    )

    # 1. Dense custom unregistered model_type loaded purely from manifest.json (no config.json!)
    dense_pkg = _write_minimal_manifest_package(tmp_path / "dense_manifest")
    model, report = ManifestCausalLMForTraining.from_pretrained(
        dense_pkg, device="cpu", dtype=tp.float32
    )
    assert report["unexpected"] == 0
    assert model.config.model_type == "acme_standalone_v1"
    trainer = BaseTrainer(model, TrainerConfig(device="cpu", learning_rate=1e-2))
    metrics = trainer.train_step(batch)
    assert metrics["train/loss"] > 0.0

    # save_pretrained preserves manifest.json alongside updated safetensors.
    out_dir = model.save_pretrained(tmp_path / "dense_saved")
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "model.safetensors").is_file()
    assert "model.embed_tokens.weight" in model.hf_named_tensors()

    # 2. Sparse MoE (both Qwen/standard mlp naming and Mixtral block_sparse_moe naming).
    for naming in ("mlp", "block_sparse_moe"):
        moe_pkg = _write_minimal_manifest_package(
            tmp_path / f"moe_{naming}",
            model_type="mixtral" if naming == "block_sparse_moe" else "acme_moe",
            num_experts=4,
            expert_naming=naming,
        )
        moe_model, moe_report = ManifestCausalLMForTraining.from_pretrained(
            moe_pkg, device="cpu", dtype=tp.float32
        )
        assert moe_report["unexpected"] == 0
        assert moe_model.config.expert_naming == naming
        moe_trainer = BaseTrainer(moe_model, TrainerConfig(device="cpu", learning_rate=1e-2))
        moe_metrics = moe_trainer.train_step(batch)
        assert moe_metrics["train/loss"] > 0.0
        hf_keys = set(moe_model.hf_named_tensors().keys())
        if naming == "block_sparse_moe":
            assert "model.layers.0.block_sparse_moe.experts.0.w1.weight" in hf_keys
        else:
            assert "model.layers.0.mlp.experts.0.gate_proj.weight" in hf_keys

    # 3. Looped decoder (num_loops=2).
    loop_pkg = _write_minimal_manifest_package(
        tmp_path / "looped_manifest",
        model_type="acme_looped",
        num_loops=2,
    )
    loop_model, loop_report = ManifestCausalLMForTraining.from_pretrained(
        loop_pkg, device="cpu", dtype=tp.float32
    )
    assert loop_report["unexpected"] == 0
    assert loop_model.config.num_loops == 2
    loop_trainer = BaseTrainer(loop_model, TrainerConfig(device="cpu", learning_rate=1e-2))
    loop_metrics = loop_trainer.train_step(batch)
    assert loop_metrics["train/loss"] > 0.0


def test_minicpm4_and_qlora_cpu_work_without_megainfer(tmp_path: Path) -> None:
    cfg = CausalLMGeometry(
        model_type="minicpm",
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    mini = MiniCPM4ForCausalLM(cfg, device="cpu", dtype=tp.float32)
    assert "model.embed_tokens.weight" in mini.hf_named_tensors()

    class TinyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(64, 64, bias=False)

        def forward(self, x: tp.Tensor) -> tp.Tensor:
            return self.q_proj(x)

    block = TinyBlock()
    inject_qlora(block, QLoRAConfig(r=4, target_modules=("q_proj",), block_size=32))
    x = tp.randn((2, 64), dtype=tp.float32)
    y = block(x)
    y.sum().backward()
    assert tuple(y.shape) == (2, 64)


def test_subprocess_confirms_ssot_and_zero_serving_runtime_import(tmp_path: Path) -> None:
    pkg = _write_minimal_manifest_package(tmp_path / "isolated_pkg")
    megatrain_src = Path(__file__).resolve().parents[1] / "src"
    sibling_root = Path(__file__).resolve().parents[2]
    megainfer_candidates = (
        sibling_root / "megaInfer" / "src",
        sibling_root / "megainfer" / "src",
    )
    megainfer_src = next(
        (path for path in megainfer_candidates if path.is_dir()), megainfer_candidates[0]
    )
    tensorplay_root = sibling_root / "tensorplay-main"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        (str(tensorplay_root), str(megainfer_src), str(megatrain_src))
    )
    code = (
        "import sys, tensorplay as tp\n"
        "from megainfer.contracts import CausalLMGeometry as CGeom\n"
        "from megainfer.contracts.rotary import RotaryCache as CRotary\n"
        "from megatrain.models import (\n"
        "    CausalLMGeometry, ManifestCausalLMForTraining,\n"
        "    MiniCPM4ForCausalLM, RotaryCache,\n"
        ")\n"
        "assert CausalLMGeometry is CGeom\n"
        "assert RotaryCache is CRotary\n"
        f"m, r = ManifestCausalLMForTraining.from_pretrained({str(pkg)!r}, device='cpu', "
        "dtype=tp.float32)\n"
        "assert r['unexpected'] == 0\n"
        "forbidden = (\n"
        "    'megainfer.runtime', 'megainfer.kernels', 'megainfer.gateway',\n"
        "    'megainfer.models', 'triton', 'fastapi',\n"
        ")\n"
        "loaded_bad = [\n"
        "    k for k in sys.modules\n"
        "    if any(k == p or k.startswith(p + '.') for p in forbidden)\n"
        "]\n"
        "assert not loaded_bad, f'unexpected serving imports: {loaded_bad}'\n"
        "print('SSOT_ZERO_RUNTIME_OK')\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "SSOT_ZERO_RUNTIME_OK" in res.stdout
