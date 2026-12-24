# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Qwen4-shaped mixture-of-experts training step.

The model follows the published Qwen4 block layout: three gated delta net layers
per sparse-attention layer, 256 experts with eight routed experts and one shared
expert per token, gated residual streams, partial rotary embeddings and an
indexer that selects key blocks. Geometry is scaled down to a single node while
keeping the ratios (expert width is a quarter of the hidden size, attention
queries are twice the hidden width).

``--parallel ep`` shards the experts over the rank group and every rank sees the
same tokens, which is the pure expert-parallel layout. ``--parallel none`` runs
the same model on one device for the baseline.

    python -m tensorplay.distributed.run --nproc-per-node 2 bench/qwen4_train.py \
        --parallel ep --ep-size 2 --corpus corpus.txt --steps 40 --warmup 10

The printed line is ``QWEN4_RESULT {json}``.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
import tensorplay as tp
import tensorplay.distributed as dist

from megatrain.models.qwen4 import Qwen4ForCausalLM, Qwen4TextConfig
from megatrain.trainer import BaseTrainer, TrainerConfig


def build_config(args) -> Qwen4TextConfig:
    if args.layers % 4:
        raise SystemExit("--layers must be a multiple of the Qwen4 3:1 layer group")
    return Qwen4TextConfig(
        model_type="qwen4_moe_text",
        vocab_size=args.vocab,
        hidden_size=args.hidden,
        num_hidden_layers=args.layers,
        layer_types=tuple((["linear_attention"] * 3 + ["full_attention"]) * (args.layers // 4)),
        num_attention_heads=args.heads,
        num_key_value_heads=args.kv_heads,
        head_dim=args.head_dim,
        max_position_embeddings=args.seq,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention_bias=False,
        tie_word_embeddings=False,
        num_experts=args.experts,
        num_experts_per_tok=args.top_k,
        moe_intermediate_size=args.moe_width,
        shared_expert_intermediate_size=args.moe_width,
        router_aux_loss_coef=0.001,
        output_gate_type="sigmoid",
        linear_num_key_heads=args.heads,
        linear_num_value_heads=2 * args.heads,
        linear_key_head_dim=args.linear_head_dim or args.head_dim,
        linear_value_head_dim=args.linear_head_dim or args.head_dim,
        linear_conv_kernel_dim=4,
        mamba_ssm_dtype="float32",
        full_attention_interval=4,
        indexer_n_heads=max(1, args.heads // 2),
        indexer_kv_heads=1,
        indexer_head_dim=args.head_dim,
        indexer_budget=args.indexer_budget,
        indexer_compress_ratio=4,
        rope_theta=10000.0,
        partial_rotary_factor=0.25,
        hc_count=4,
        hc_lowrank=max(16, args.hidden // 8),
        ple_layer_ids=(),
        ple_embed_dim=0,
        ple_conv_kernel_size=0,
        ngram_size=0,
        ngram_vocab_size_base=0,
        bos_token_id=0,
        eos_token_id=0,
    )


class Batch:
    """The tensor fields the trainer and the loss read."""

    def __init__(self, input_ids):
        self.input_ids = input_ids
        self.loss_mask = tp.ones(input_ids.shape, dtype=tp.float32, device=input_ids.device)
        self.attention_mask = self.loss_mask
        self.cu_seqlens = None
        self.max_len = input_ids.shape[1]


def load_corpus(path: str, device: str):
    raw = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8).astype(np.int64)
    if raw.size < 4 * 1024:
        raise SystemExit("corpus is too small for a training run")
    return tp.tensor(raw, dtype=tp.long, device=device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--parallel", default="none", choices=("none", "ep", "ep-dp", "ddp"))
    parser.add_argument("--ep-size", type=int, default=2)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seq", type=int, default=1024)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--moe-width", type=int, default=128)
    parser.add_argument("--indexer-budget", type=int, default=2048)
    parser.add_argument("--vocab", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--dtype", default="float32", choices=("float32", "bfloat16"))
    parser.add_argument("--packed-moe", action="store_true")
    parser.add_argument("--linear-head-dim", type=int, default=0)
    args = parser.parse_args()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    if world > 1:
        dist.init_process_group(backend="nccl")
        tp.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}" if tp.cuda.is_available() else "cpu"
    dtype = tp.bfloat16 if args.dtype == "bfloat16" else tp.float32

    config = build_config(args)
    model = Qwen4ForCausalLM(config, packed_moe=args.packed_moe, device=device, dtype=dtype)
    trainer = BaseTrainer(
        model,
        TrainerConfig(
            device=device,
            parallel=args.parallel,
            parallel_ep_size=args.ep_size,
            learning_rate=args.lr,
            max_grad_norm=1.0,
            ddp_bucket_mb=25.0,
        ),
    )

    tokens = load_corpus(args.corpus, device)
    window = args.batch * args.seq
    if tokens.shape[0] <= window + 1:
        raise SystemExit("corpus is shorter than one batch")
    # Pure expert parallelism sees the same tokens on every rank; a data axis
    # offsets the window.
    rank_offset = 0 if args.parallel in ("ep", "none") else rank * window

    def batch_at(step: int):
        stride = 0 if args.parallel == "ep" else world
        start = (step * window * max(1, stride) + rank_offset) % (tokens.shape[0] - window - 1)
        return Batch(tokens[start : start + window].reshape(args.batch, args.seq))

    losses = []
    for step in range(args.warmup):
        report = trainer.train_step(batch_at(step))
        losses.append(float(report["train/loss"]))

    if tp.cuda.is_available():
        tp.cuda.synchronize()
        tp.cuda.reset_peak_memory_stats()
    step_times = []
    losses = []
    for step in range(args.steps):
        batch = batch_at(args.warmup + step)
        if tp.cuda.is_available():
            tp.cuda.synchronize()
        started = time.perf_counter()
        report = trainer.train_step(batch)
        if tp.cuda.is_available():
            tp.cuda.synchronize()
        step_times.append((time.perf_counter() - started) * 1000.0)
        losses.append(float(report["train/loss"]))

    step_ms = statistics.median(step_times)
    tokens_per_second = args.batch * args.seq / (step_ms / 1000.0)
    peak_mib = tp.cuda.max_memory_allocated() / (1024 * 1024) if tp.cuda.is_available() else 0.0
    parameters = sum(p.numel() for p in trainer.policy.parameters())
    if rank == 0:
        print(
            "QWEN4_RESULT "
            + json.dumps(
                {
                    "parallel": args.parallel,
                    "world": world,
                    "ep_size": trainer.config.parallel_ep_size,
                    "layers": args.layers,
                    "hidden": args.hidden,
                    "experts": args.experts,
                    "top_k": args.top_k,
                    "seq": args.seq,
                    "batch": args.batch,
                    "step_ms": step_ms,
                    "tokens_per_second": tokens_per_second,
                    "peak_mib": peak_mib,
                    "parameters": parameters,
                    "loss_first": losses[0],
                    "loss_last": losses[-1],
                    "loss_median": statistics.median(losses),
                }
            )
        )
    if world > 1:
        dist.barrier()


if __name__ == "__main__":
    main()
