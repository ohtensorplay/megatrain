# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Data-parallel scaling benchmark for the megaTrain step loop.

Runs one model geometry at a fixed *per-GPU* token budget under N processes and
reports global throughput, so multi-GPU scaling is

    speedup = tokens_per_second(world_size=N) / tokens_per_second(world_size=1)
    efficiency = speedup / N

Parallel modes:

``none``
    single process, no process group (the 1-GPU baseline).
``independent``
    ``world_size`` processes, no gradient communication.  Isolates the cost of
    packing more ranks onto one host (SM / memory-bandwidth contention) from the
    cost of collectives.
``ddp``
    ``DistributedDataParallel`` over the whole policy.
``fsdp``
    ``fully_shard`` over the whole policy, i.e. exactly what
    :class:`megatrain.BaseTrainer` does with ``fsdp=True``.
``fsdp-blocks``
    ``fully_shard`` per transformer block plus the root, the layout that lets
    all-gather / reduce-scatter overlap with compute.
``vocab`` / ``vocab-dense``
    data parallelism with the output projection's vocabulary split across
    ranks. ``vocab`` also reduces large embedding gradients row-wise.
``cp`` / ``cp-dp``
    context parallelism: the sequence is split into one contiguous block per
    rank, attention gathers the group's key/value blocks, and the token block
    (``cp-dp``: the example) is reduced across ranks. The per-GPU token budget
    is unchanged, so the reported global tokens/step still covers the whole
    batch.

Launch with the TensorPlay launcher::

    tprun --nproc-per-node 2 bench/scale.py --parallel ddp --steps 12 \
        --seq 1024 --batch 4

``--phases`` replaces the trainer call with an explicit zero/forward/loss/
backward/step loop and reports the per-phase mean, which is what tells compute
time apart from collective time.  The printed line is prefixed with
``SCALE_RESULT `` and contains JSON (rank 0 only) with global token rates.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import tensorplay as tp
import tensorplay.distributed as dist

from megatrain import BaseTrainer, TrainerConfig, TrainSample, collate
from megatrain.losses import (
    TensorBatch,
    sft_loss,
    sft_loss_vocab_parallel,
    sft_loss_with_head,
)


class Block(tp.nn.Module):
    def __init__(self, hidden: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.ln1 = tp.nn.LayerNorm(hidden)
        self.qkv = tp.nn.Linear(hidden, 3 * hidden)
        self.proj = tp.nn.Linear(hidden, hidden)
        self.ln2 = tp.nn.LayerNorm(hidden)
        self.fc1 = tp.nn.Linear(hidden, 4 * hidden)
        self.fc2 = tp.nn.Linear(4 * hidden, hidden)

    def forward(self, x):
        qkv = self.qkv(self.ln1(x))
        q, k, v = qkv.chunk(3, dim=-1)
        # Under tensor parallelism the projection holds a whole-head slice, so
        # the head count comes from the local width instead of the global one.
        # With sequence parallelism the projection has also gathered the full
        # sequence, which may be longer than the incoming residual shard.
        batch, seq = q.shape[0], q.shape[1]
        local_heads = q.shape[-1] // self.head_dim
        q = q.reshape(batch, seq, local_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(batch, seq, local_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(batch, seq, local_heads, self.head_dim).transpose(1, 2)
        cp_group = getattr(self, "cp_group", None)
        if cp_group is None:
            out = tp.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            out = tp.nn.parallel.context_parallel_attention(q, k, v, cp_group, is_causal=True)
        out = out.transpose(1, 2).reshape(batch, seq, local_heads * self.head_dim)
        x = x + self.proj(out)
        return x + self.fc2(tp.nn.functional.gelu(self.fc1(self.ln2(x))))


class GPT(tp.nn.Module):
    """Decoder-only trunk; returns logits, or trunk states for a fused/sharded head."""

    def __init__(
        self,
        vocab: int,
        seq: int,
        hidden: int,
        layers: int,
        heads: int,
        vocab_parallel: bool = False,
        group=None,
    ) -> None:
        super().__init__()
        self.tok = tp.nn.Embedding(vocab, hidden)
        self.pos = tp.nn.Embedding(seq, hidden)
        self.blocks = tp.nn.ModuleList([Block(hidden, heads) for _ in range(layers)])
        self.ln_f = tp.nn.LayerNorm(hidden)
        if vocab_parallel:
            self.head = tp.nn.parallel.VocabParallelHead(hidden, vocab, group=group)
            self.return_hidden = True
        else:
            self.head = tp.nn.Linear(hidden, vocab, bias=False)
            self.return_hidden = False
        self.cp_group = None
        self.position_offset = 0
        self.tp_plan = {
            "tok": "vocab",
            "blocks.*.qkv": ("qkv", heads),
            "blocks.*.proj": "row",
            "blocks.*.fc1": "column",
            "blocks.*.fc2": "row",
        }

    def forward(self, input_ids):
        position_ids = self.position_offset + tp.arange(input_ids.shape[1], device=input_ids.device)
        position_ids = position_ids.unsqueeze(0).expand(input_ids.shape[0], -1)
        x = self.tok(input_ids) + self.pos(position_ids)
        for block in self.blocks:
            block.cp_group = self.cp_group
            x = block(x)
        x = self.ln_f(x)
        if getattr(self, "sequence_parallel", False):
            # The output head and loss expect every position. The consumer is
            # replicated, so the backward keeps this rank's sequence slice.
            x = tp.nn.parallel.gather_sequence(x, self.head.group, reduce_grad=False)
        return x if self.return_hidden else self.head(x)


def build_batch(
    vocab: int,
    seq: int,
    batch: int,
    device: str,
    seed: int,
    *,
    seq_start: int = 0,
    local_seq: int | None = None,
) -> TensorBatch:
    tp.manual_seed(seed)
    samples = []
    shortest = seq if local_seq is None else local_seq
    for _ in range(batch):
        ids = [int(v) for v in tp.randint(0, vocab, (seq,)).tolist()]
        ids = ids[seq_start : seq_start + shortest]
        samples.append(TrainSample(token_ids=ids, loss_mask=[1] * shortest))
    return TensorBatch(collate(samples), device=device)


def mean(values):
    return round(sum(values) / len(values), 4) if values else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--seq", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=4, help="rows per GPU")
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--vocab", type=int, default=65536)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--parallel",
        choices=[
            "none",
            "independent",
            "ddp",
            "fsdp",
            "fsdp-blocks",
            "hsdp",
            "vocab",
            "vocab-dense",
            "tp",
            "tp-dp",
            "cp",
            "cp-dp",
        ],
        default="ddp",
    )
    parser.add_argument("--tp-size", type=int, default=0, help="TP axis size for tp/tp-dp")
    parser.add_argument(
        "--cp-size", type=int, default=0, help="context-parallel axis size for cp/cp-dp"
    )
    parser.add_argument(
        "--tp-sequence",
        action="store_true",
        help="sequence-shard the TP residual stream (tensor + sequence parallel)",
    )
    parser.add_argument(
        "--zero",
        action="store_true",
        help="shard optimizer state across the data-parallel group (ZeRO-1)",
    )
    parser.add_argument("--accum", type=int, default=1)
    parser.add_argument("--bucket-mb", type=float, default=25.0)
    parser.add_argument("--gradient-as-bucket-view", action="store_true")
    parser.add_argument(
        "--sparse-embeddings",
        action="store_true",
        help="row-wise reduce large embedding gradients under DDP",
    )
    parser.add_argument(
        "--replicate-size", type=int, default=1, help="replicate axis size for --parallel hsdp"
    )
    parser.add_argument("--no-broadcast-buffers", action="store_true")
    parser.add_argument("--fused-adam", action="store_true")
    parser.add_argument(
        "--fused-head", action="store_true", help="fused head+CE; single process / DDP only"
    )
    parser.add_argument(
        "--amp", action="store_true", help="fp32 weights + bf16 autocast instead of bf16 weights"
    )
    parser.add_argument("--phases", action="store_true", help="explicit loop with per-phase timing")
    parser.add_argument("--tag", default="", help="free-form label echoed back")
    parser.add_argument(
        "--out-json", default=None, help="write the rank-0 result to this path as well"
    )
    args = parser.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_dist = world > 1 and args.parallel != "none"
    use_tp = args.parallel in ("tp", "tp-dp")
    use_cp = args.parallel in ("cp", "cp-dp")
    use_vocab = args.parallel in ("vocab", "vocab-dense") or use_tp
    if use_dist:
        dist.init_process_group(backend="nccl")
        tp.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}" if tp.cuda.is_available() else "cpu"

    tp_size = args.tp_size or (world if use_tp else 1)
    if args.parallel == "tp":
        tp_size = world
    tp_group = None
    if use_tp:
        if world % tp_size:
            raise SystemExit(f"--tp-size {tp_size} must divide the world size {world}")
        groups = [
            dist.new_group(list(range(i * tp_size, (i + 1) * tp_size)))
            for i in range(world // tp_size)
        ]
        tp_group = groups[rank // tp_size]

    cp_size = args.cp_size or (world if use_cp else 1)
    cp_group = None
    cp_rank = 0
    if use_cp and use_dist:
        if world % cp_size:
            raise SystemExit(f"--cp-size {cp_size} must divide the world size {world}")
        cp_groups = [
            dist.new_group(list(range(i * cp_size, (i + 1) * cp_size)))
            for i in range(world // cp_size)
        ]
        cp_group = cp_groups[rank // cp_size]
        cp_rank = rank % cp_size

    if args.fused_head and (args.parallel.startswith("fsdp") or use_vocab):
        raise SystemExit("--fused-head needs the head weight unsharded; use none/ddp")
    if args.phases and args.accum > 1:
        raise SystemExit("--phases measures one microbatch per step; keep --accum 1")

    tp.manual_seed(args.seed)
    model = GPT(
        args.vocab,
        args.seq,
        args.hidden,
        args.layers,
        args.heads,
        vocab_parallel=use_vocab,
        group=tp_group,
    )
    model = model.to(device)
    if not args.amp:
        model = model.to(tp.bfloat16)
    model.return_hidden = bool(args.fused_head or use_vocab)
    model.sequence_parallel = bool(use_tp and args.tp_sequence)
    model.cp_group = cp_group
    model.position_offset = cp_rank * (args.seq // cp_size) if use_cp else 0

    config = TrainerConfig(
        device=device,
        learning_rate=args.lr,
        gradient_accumulation_steps=args.accum,
        amp=args.amp,
        amp_dtype="bfloat16",
        fused_optimizer=args.fused_adam,
        max_grad_norm=None,
        # A vocabulary-sharded head is a data-parallel layout: the trunk still
        # replicates and reduces, the head does not.
        parallel=(("ddp" if use_vocab and not use_tp else args.parallel) if use_dist else "none"),
        parallel_tp_size=tp_size if use_tp else 1,
        parallel_tp_plan=(
            {**model.tp_plan, **({"pos": "sequence"} if args.tp_sequence else {})}
            if use_tp
            else None
        ),
        parallel_tp_sequence=bool(use_tp and args.tp_sequence),
        parallel_cp_size=cp_size if use_cp else 1,
        zero_optimizer=args.zero,
        ddp_bucket_mb=args.bucket_mb,
        ddp_gradient_as_bucket_view=args.gradient_as_bucket_view,
        ddp_broadcast_buffers=not args.no_broadcast_buffers,
        sparse_grad_embeddings=args.sparse_embeddings or args.parallel == "vocab",
        parallel_replicate_size=args.replicate_size,
    )
    trainer = BaseTrainer(model, config)
    if use_cp:
        # Each context-parallel group splits one sequence; the data-parallel
        # axis (if any) gets a different example batch. The last token of a
        # block is not a next-token target inside that block, so the local loss
        # is a mean over ``local_seq - 1`` predictions.
        local_seq = args.seq // cp_size
        dp_index = rank // cp_size
        batch = build_batch(
            args.vocab,
            args.seq,
            args.batch,
            device,
            args.seed + 1000 * dp_index,
            seq_start=cp_rank * local_seq,
            local_seq=local_seq,
        )
    else:
        batch = build_batch(args.vocab, args.seq, args.batch, device, args.seed + 1000 * rank)

    if use_vocab:
        loss_fn = sft_loss_vocab_parallel
        loss_kwargs = {"head": model.head}
    elif args.fused_head:
        loss_fn = sft_loss_with_head
        loss_kwargs = {"head_weight": model.head.weight}
    else:
        loss_fn = sft_loss
        loss_kwargs = {}

    def trainer_step() -> None:
        trainer.train_step(batch, loss_fn=loss_fn, loss_kwargs=loss_kwargs)

    def phase_step() -> dict:
        events = {}

        def mark(name):
            ev = tp.cuda.Event(enable_timing=True)
            ev.record()
            events[name] = ev

        mark("start")
        trainer.optimizer.zero_grad(set_to_none=True)
        mark("zero")
        with tp.amp.autocast("cuda", dtype=tp.bfloat16, enabled=args.amp):
            logits = model(batch.input_ids)
        mark("forward")
        loss, _diag = loss_fn(logits, batch, **loss_kwargs)
        mark("loss")
        loss.backward()
        mark("backward")
        trainer.optimizer.step()
        mark("optimizer")
        events["optimizer"].synchronize()
        names = ["start", "zero", "forward", "loss", "backward", "optimizer"]
        spans = {}
        for prev, cur in zip(names, names[1:], strict=False):
            spans[cur] = events[prev].elapsed_time(events[cur])
        return spans

    step = phase_step if args.phases else trainer_step

    for _ in range(args.warmup):
        step()
    if tp.cuda.is_available():
        tp.cuda.synchronize()
        tp.cuda.reset_peak_memory_stats()
    if use_dist:
        dist.barrier()

    started = time.perf_counter()
    per_step = []
    phase_totals: dict[str, list[float]] = {}
    for _ in range(args.steps):
        t0 = time.perf_counter()
        spans = step()
        per_step.append(time.perf_counter() - t0)
        if args.phases:
            for name, value in spans.items():
                phase_totals.setdefault(name, []).append(value)

    if tp.cuda.is_available():
        tp.cuda.synchronize()
    if use_dist:
        dist.barrier()
    elapsed = time.perf_counter() - started

    if rank == 0:
        tokens = args.steps * args.batch * args.seq * world
        result = {
            "tag": args.tag,
            "parallel": args.parallel,
            "world_size": world,
            "steps": args.steps,
            "accum": args.accum,
            "seq": args.seq,
            "batch_per_gpu": args.batch,
            "tokens_per_step": args.batch * args.seq * world,
            "hidden": args.hidden,
            "layers": args.layers,
            "heads": args.heads,
            "vocab": args.vocab,
            "weights": "fp32+amp" if args.amp else "bf16",
            "fused_head": args.fused_head,
            "vocab_parallel": use_vocab,
            "sparse_embeddings": args.sparse_embeddings or args.parallel == "vocab",
            "fused_adam": args.fused_adam,
            "bucket_mb": args.bucket_mb if (args.parallel == "ddp" or use_vocab) else None,
            "gradient_as_bucket_view": (
                args.gradient_as_bucket_view if (args.parallel == "ddp" or use_vocab) else None
            ),
            "seconds": round(elapsed, 4),
            "step_ms_mean": round(1000.0 * elapsed / args.steps, 3),
            "step_ms_median": round(1000.0 * statistics.median(per_step), 3),
            "step_ms_min": round(1000.0 * min(per_step), 3),
            "tokens_per_second": round(tokens / elapsed, 1),
            "tokens_per_second_per_gpu": round(tokens / elapsed / world, 1),
        }
        if args.phases:
            result["phase_ms_mean"] = {name: mean(values) for name, values in phase_totals.items()}
        if tp.cuda.is_available():
            result["peak_memory_mib"] = round(
                int(tp.cuda.max_memory_allocated()) / (1024 * 1024), 1
            )
        print("SCALE_RESULT " + json.dumps(result), flush=True)
        if args.out_json:
            with open(args.out_json, "w", encoding="utf-8") as handle:
                json.dump(result, handle, indent=2)

    if use_dist:
        # The runtime's NCCL teardown races with interpreter exit
        # (nondeterministic SIGSEGV around communicator destruction).  The
        # benchmark process is single-shot, so drain, flush and leave without
        # running the communicator teardown or the remaining finalizers.
        dist.barrier()
        if tp.cuda.is_available():
            tp.cuda.synchronize()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
