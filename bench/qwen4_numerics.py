# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Two-rank expert-parallel agreement check for the Qwen4 decoder.

Every rank builds the same dense model and the same sharded model, copies the
dense weights into both, then keeps only this rank's experts in the sharded
copy. Logits, loss and every gradient must match the dense reference without a
further reduction, because the mixture block already sums the partial expert
outputs and the routed gradients across the group.

    python -m tensorplay.distributed.run --nproc-per-node 2 bench/qwen4_numerics.py
"""

from __future__ import annotations

import os

import tensorplay as tp
import tensorplay.distributed as dist

from megatrain.models.qwen4 import Qwen4ForCausalLM, Qwen4TextConfig
from megatrain.moe import prepare_expert_parallel


def build_config() -> Qwen4TextConfig:
    return Qwen4TextConfig(
        model_type="qwen4_moe_text",
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=2,
        layer_types=("linear_attention", "full_attention"),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention_bias=False,
        tie_word_embeddings=False,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        router_aux_loss_coef=0.001,
        output_gate_type="sigmoid",
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        mamba_ssm_dtype="float32",
        full_attention_interval=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=64,
        indexer_compress_ratio=4,
        rope_theta=10000.0,
        partial_rotary_factor=0.25,
        hc_count=2,
        hc_lowrank=16,
        ple_layer_ids=(),
        ple_embed_dim=0,
        ple_conv_kernel_size=0,
        ngram_size=0,
        ngram_vocab_size_base=0,
        bos_token_id=0,
        eos_token_id=0,
    )


def main() -> None:
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    dist.init_process_group(backend="nccl")
    tp.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}"
    tp.manual_seed(9)

    config = build_config()
    tokens = tp.randint(0, config.vocab_size, (2, 16)).to(device)

    dense = Qwen4ForCausalLM(config, device=device)
    sharded = Qwen4ForCausalLM(config, device=device)
    sharded.load_state_dict(dense.state_dict())
    prepare_expert_parallel(sharded, dist.group.WORLD)

    local_experts = sharded.layers[0].moe.local_experts
    assert local_experts * world == config.num_experts

    def step(model):
        model.zero_grad(set_to_none=True)
        logits = model(tokens)
        loss = logits.square().mean()
        loss.backward()
        return logits.detach(), float(loss.detach())

    dense_logits, dense_loss = step(dense)
    sharded_logits, sharded_loss = step(sharded)

    diff = float((sharded_logits - dense_logits).abs().max())
    assert diff < 2e-4, f"rank {rank}: logits mismatch {diff}"
    assert abs(sharded_loss - dense_loss) < 2e-4, (
        f"rank {rank}: loss {sharded_loss} vs {dense_loss}"
    )

    dense_parameters = dict(dense.named_parameters())
    checked = 0
    for name, parameter in sharded.named_parameters():
        if parameter.grad is None:
            continue
        if ".experts." in name:
            prefix, rest = name.split(".experts.", 1)
            local_index, tail = rest.split(".", 1)
            reference = f"{prefix}.experts.{rank * local_experts + int(local_index)}.{tail}"
        else:
            reference = name
        expected = dense_parameters[reference].grad
        actual = parameter.grad
        assert actual.shape == expected.shape, (
            f"rank {rank}: {name} shape {actual.shape} != {expected.shape}"
        )
        diff = float((actual - expected).abs().max())
        assert diff < 3e-4, f"rank {rank}: {name} grad mismatch {diff}"
        checked += 1

    # The sharded model must actually hold fewer parameters than the dense one.
    sharded_count = sum(p.numel() for p in sharded.parameters())
    dense_count = sum(p.numel() for p in dense.parameters())
    assert sharded_count < dense_count, (sharded_count, dense_count)

    if rank == 0:
        print(
            f"QWEN4_NUMERICS_OK grads={checked} params_per_rank={sharded_count} dense={dense_count}"
        )
    dist.barrier()


if __name__ == "__main__":
    main()
