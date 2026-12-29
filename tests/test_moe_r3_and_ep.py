# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for R3 MoE Router Replay and real All-to-All MoE EP dispatch."""

from __future__ import annotations

import gc
import multiprocessing as mp
import socket

import pytest
import tensorplay as tp
from mega_spec.geometry import CausalLMGeometry

from megatrain import (
    AllToAllEPDispatcher,
    DeepEPDispatcher,
    MoE,
)
from megatrain.models import (
    GenericCausalLMForTraining,
    Qwen4ForTraining,
    Qwen4TextConfig,
)


def _devices() -> list[str]:
    return ["cpu", "cuda"] if tp.cuda.is_available() else ["cpu"]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.mark.parametrize("device", _devices())
def test_moe_r3_record_and_replay_exact(device: str) -> None:
    tp.manual_seed(7)
    moe = MoE(
        hidden=16,
        num_experts=4,
        top_k=2,
        ffn_hidden=32,
        activation="silu",
        gated=True,
        bias=False,
        device=device,
        dtype=tp.float32,
    )
    x = tp.randn((2, 4, 16), device=device, dtype=tp.float32, requires_grad=True)

    # 1. Record natural routing.
    y_nat = moe(x, record_routing=True)
    recorded = moe.last_routed_experts
    assert recorded is not None
    assert tuple(recorded.shape) == (2, 4, 2)

    # 2. Replay exact same routing -> identical output.
    y_same = moe(x, routed_experts=recorded, record_routing=True)
    assert float((y_nat - y_same).abs().max().item()) < 1e-5

    # 3. Perturb gate weights so natural routing changes, then force R3 replay.
    with tp.no_grad():
        moe.gate.weight.mul_(-1.0)
    forced = tp.tensor(
        [
            [[0, 1], [1, 2], [2, 3], [3, 0]],
            [[-1, -1], [0, 3], [2, 1], [1, 0]],
        ],
        device=device,
        dtype=tp.int64,
    )
    moe.zero_grad()
    y_replay = moe(x, routed_experts=forced, record_routing=True)
    replayed = moe.last_routed_experts
    assert replayed is not None
    # All non-sentinel positions must match forced indices exactly.
    valid_mask = forced >= 0
    assert bool((replayed[valid_mask] == forced[valid_mask]).all().item())

    # 4. Gradients must flow cleanly to gate.weight, experts, and input x.
    y_replay.pow(2).mean().backward()
    assert moe.gate.weight.grad is not None
    assert float(moe.gate.weight.grad.abs().sum().item()) > 0.0
    assert x.grad is not None and float(x.grad.abs().sum().item()) > 0.0
    if device == "cuda":
        del moe, x, y_nat, y_same, y_replay
        gc.collect()
        tp.cuda.empty_cache()


@pytest.mark.parametrize("device", _devices())
def test_generic_causal_lm_and_qwen4_r3_router_replay(device: str) -> None:
    tp.manual_seed(11)
    cfg = CausalLMGeometry(
        model_type="qwen3_moe",
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        num_experts=4,
        experts_per_token=2,
        moe_intermediate_size=32,
        max_position_embeddings=32,
    )
    model = GenericCausalLMForTraining(cfg, device=device, dtype=tp.float32)
    ids = tp.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], device=device, dtype=tp.int64)

    logits_nat = model(ids, record_routing=True)
    traces = model.get_recorded_routed_experts()
    assert len(traces) == 2
    assert all(tuple(t.shape) == (2, 5, 2) for t in traces)

    # Pack [B, T, num_moe_layers * top_k] format (same flattened format as RLBatch).
    packed_trace = tp.cat(traces, dim=-1)
    logits_rep = model(ids, routed_experts=packed_trace, record_routing=True)
    assert float((logits_nat - logits_rep).abs().max().item()) < 1e-4

    # Force distinct per-layer experts with sentinel prompt padding (-1) on pos 0..1.
    forced = tp.full((2, 5, 2, 2), -1, device=device, dtype=tp.int64)
    forced[:, 2:, 0, 0] = 0
    forced[:, 2:, 0, 1] = 2
    forced[:, 2:, 1, 0] = 1
    forced[:, 2:, 1, 1] = 3
    model.zero_grad()
    out_forced = model(ids, routed_experts=forced, record_routing=True)
    rec_forced = model.get_recorded_routed_experts()
    assert bool((rec_forced[0][:, 2:, :] == forced[:, 2:, 0, :]).all().item())
    assert bool((rec_forced[1][:, 2:, :] == forced[:, 2:, 1, :]).all().item())
    out_forced.pow(2).mean().backward()
    assert model.layers[0].mlp.gate.weight.grad is not None
    assert float(model.layers[0].mlp.gate.weight.grad.abs().sum().item()) > 0.0

    # Qwen4ForTraining R3 router replay verification.
    qcfg = Qwen4TextConfig.from_dict(
        {
            "model_type": "qwen4_moe_text",
            "vocab_size": 64,
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "max_position_embeddings": 32,
            "rms_norm_eps": 1e-6,
            "hidden_act": "silu",
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 8,
            "indexer_budget": 16,
            "indexer_compress_ratio": 1,
            "rope_theta": 10000.0,
            "hc_count": 2,
            "hc_lowrank": 8,
        }
    )
    qmodel = Qwen4ForTraining(qcfg, device=device, dtype=tp.float32)
    q_logits = qmodel(ids, record_routing=True)
    q_traces = qmodel.get_recorded_routed_experts()
    assert len(q_traces) == 2
    q_forced = tp.zeros((2, 5, 2, 2), device=device, dtype=tp.int64)
    q_forced[:, :, 0, 0] = 3
    q_forced[:, :, 0, 1] = 1
    q_forced[:, :, 1, 0] = 2
    q_forced[:, :, 1, 1] = 0
    qmodel.zero_grad()
    q_out = qmodel(ids, routed_experts=q_forced, record_routing=True)
    q_rec = qmodel.get_recorded_routed_experts()
    assert bool((q_rec[0] == q_forced[:, :, 0, :]).all().item())
    assert bool((q_rec[1] == q_forced[:, :, 1, :]).all().item())
    q_out.pow(2).mean().backward()
    assert qmodel.layers[0].moe.gate.weight.grad is not None
    assert float(qmodel.layers[0].moe.gate.weight.grad.abs().sum().item()) > 0.0
    assert q_logits.shape == (2, 5, 64)

    if device == "cuda":
        del model, qmodel, logits_nat, logits_rep, out_forced, q_logits, q_out
        gc.collect()
        tp.cuda.empty_cache()


def test_single_rank_all_to_all_and_deepep_match_dense() -> None:
    tp.manual_seed(19)
    dense = MoE(
        hidden=16,
        num_experts=4,
        top_k=2,
        ffn_hidden=32,
        activation="silu",
        gated=True,
        shared_experts=1,
        bias=False,
        ep_dispatch="replicated",
    )
    a2a = MoE(
        hidden=16,
        num_experts=4,
        top_k=2,
        ffn_hidden=32,
        activation="silu",
        gated=True,
        shared_experts=1,
        bias=False,
        ep_dispatch="all_to_all",
    )
    deepep = MoE(
        hidden=16,
        num_experts=4,
        top_k=2,
        ffn_hidden=32,
        activation="silu",
        gated=True,
        shared_experts=1,
        bias=False,
        ep_dispatch="deepep",
    )
    assert isinstance(a2a.ep_dispatcher, AllToAllEPDispatcher)
    assert isinstance(deepep.ep_dispatcher, DeepEPDispatcher)
    a2a.load_state_dict(dense.state_dict())
    deepep.load_state_dict(dense.state_dict())

    x_ref = tp.randn((2, 4, 16), requires_grad=True)
    x_a2a = x_ref.detach().clone().requires_grad_(True)
    x_dep = x_ref.detach().clone().requires_grad_(True)

    y_ref = dense(x_ref)
    y_a2a = a2a(x_a2a)
    y_dep = deepep(x_dep)
    assert float((y_ref - y_a2a).abs().max().item()) < 1e-5
    assert float((y_ref - y_dep).abs().max().item()) < 1e-5

    y_ref.pow(2).mean().backward()
    y_a2a.pow(2).mean().backward()
    y_dep.pow(2).mean().backward()
    assert float((x_ref.grad - x_a2a.grad).abs().max().item()) < 1e-5
    assert float((dense.gate.weight.grad - a2a.gate.weight.grad).abs().max().item()) < 1e-5
    assert float((dense.gate.weight.grad - deepep.gate.weight.grad).abs().max().item()) < 1e-5


def _ep_worker(rank: int, world: int, port: int, result_queue: mp.Queue) -> None:
    import tensorplay.distributed as dist

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
    )
    try:
        tp.manual_seed(42)
        dense = MoE(
            hidden=16,
            num_experts=4,
            top_k=2,
            ffn_hidden=32,
            activation="silu",
            gated=True,
            shared_experts=1,
            bias=False,
            ep_dispatch="replicated",
        )
        full_x = tp.randn((4, 3, 16))
        # Build token-sharded All-to-All EP model from identical initial weights.
        ep_moe = MoE(
            hidden=16,
            num_experts=4,
            top_k=2,
            ffn_hidden=32,
            activation="silu",
            gated=True,
            shared_experts=1,
            bias=False,
            ep_dispatch="all_to_all",
        )
        ep_moe.load_state_dict(dense.state_dict())
        ep_moe.shard_for_ep(dist.group.WORLD, dispatch="all_to_all")

        # Dense reference on all 4 sequences.
        x_ref = full_x.clone().requires_grad_(True)
        y_ref = dense(x_ref)
        loss_ref = y_ref.pow(2).sum()
        loss_ref.backward()

        # EP rank r processes only its half of the batch [2*r : 2*r+2].
        x_local = full_x[rank * 2 : (rank + 1) * 2].clone().requires_grad_(True)
        y_local = ep_moe(x_local)
        loss_local = y_local.pow(2).sum()
        loss_local.backward()

        # Sum gate.weight.grad across ranks to match full-batch dense gate gradient.
        gate_grad = ep_moe.gate.weight.grad.clone()
        dist.all_reduce(gate_grad, op=dist.ReduceOp.SUM)

        fwd_err = float((y_local - y_ref[rank * 2 : (rank + 1) * 2]).abs().max().item())
        x_grad_err = float(
            (x_local.grad - x_ref.grad[rank * 2 : (rank + 1) * 2]).abs().max().item()
        )
        gate_grad_err = float((gate_grad - dense.gate.weight.grad).abs().max().item())

        # Local expert gradients must already match dense expert gradients directly (no reduce!).
        exp_errs = []
        for local_i in range(ep_moe.local_experts):
            global_i = ep_moe.expert_start + local_i
            g_ep = ep_moe.experts[local_i].fc2.weight.grad
            g_ref = dense.experts[global_i].fc2.weight.grad
            if g_ep is not None and g_ref is not None:
                exp_errs.append(float((g_ep - g_ref).abs().max().item()))

        result_queue.put((rank, fwd_err, x_grad_err, gate_grad_err, max(exp_errs, default=0.0)))
    finally:
        dist.destroy_process_group()


def test_two_rank_gloo_all_to_all_ep_exact() -> None:
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=_ep_worker, args=(r, 2, port, q)) for r in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0, f"EP worker exited with {p.exitcode}"

    results = [q.get(timeout=5) for _ in range(2)]
    assert len(results) == 2
    for rank, fwd_err, x_grad_err, gate_grad_err, exp_err in results:
        assert fwd_err < 1e-5, f"rank {rank} fwd_err={fwd_err}"
        assert x_grad_err < 1e-5, f"rank {rank} x_grad_err={x_grad_err}"
        assert gate_grad_err < 1e-4, f"rank {rank} gate_grad_err={gate_grad_err}"
        assert exp_err < 1e-4, f"rank {rank} exp_err={exp_err}"
