# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Two-rank tensor-parallel numerical agreement check.

Run under the TensorPlay launcher::

    python -m tensorplay.distributed.run --nproc-per-node 2 bench/tp_numerics.py

Each rank builds the same reference model (identical seed) and a copy whose
attention/MLP projections, token table and output head are split across the two
ranks. The reference runs the ordinary dense computation; the tensor-parallel
copy runs the sharded layers. Both take the same gradient step, then the rank
compares:

* the full logits after the network (must match),
* the loss (must match),
* its local weight shard with the corresponding slice of the dense weight
  gradient (must match).

This is the property that lets the TP shards be excluded from a data-parallel
reduction: a shard's gradient must equal that slice of the global gradient.
"""

from __future__ import annotations

import copy
import os

import tensorplay as tp
import tensorplay.distributed as dist
from tensorplay.nn.parallel import apply_tensor_parallel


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
        batch, seq, _ = x.shape
        qkv = self.qkv(self.ln1(x))
        q, k, v = qkv.chunk(3, dim=-1)
        local_heads = q.shape[-1] // self.head_dim
        q = q.reshape(batch, seq, local_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(batch, seq, local_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(batch, seq, local_heads, self.head_dim).transpose(1, 2)
        out = tp.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).reshape(batch, seq, local_heads * self.head_dim)
        x = x + self.proj(out)
        return x + self.fc2(tp.nn.functional.gelu(self.fc1(self.ln2(x))))


class Net(tp.nn.Module):
    def __init__(self, hidden: int = 32, heads: int = 4, vocab: int = 64) -> None:
        super().__init__()
        self.heads = heads
        self.tok = tp.nn.Embedding(vocab, hidden)
        self.pos = tp.nn.Embedding(16, hidden)
        self.block = Block(hidden, heads)
        self.norm = tp.nn.LayerNorm(hidden)
        self.head = tp.nn.Linear(hidden, vocab, bias=False)

    def forward(self, ids):
        position = tp.arange(ids.shape[1], device=ids.device)
        position = position.unsqueeze(0).expand(ids.shape[0], -1)
        x = self.tok(ids) + self.pos(position)
        return self.head(self.norm(self.block(x)))


PLAN = {
    "tok": "vocab",
    "block.qkv": ("qkv", 4),
    "block.proj": "row",
    "block.fc1": "column",
    "block.fc2": "row",
    "head": "column-gather",
}


def expected_slice(name: str, reference, rank: int, world: int, full_grad):
    """Slice of the dense gradient that a shard must reproduce."""
    if name == "tok.weight":
        width = full_grad.shape[0] // world
        return full_grad[rank * width : (rank + 1) * width]
    if name == "block.qkv.weight":
        hidden = reference.block.qkv.weight.shape[0] // 3
        width = hidden // world
        lo = rank * width
        parts = []
        for start in (0, hidden, 2 * hidden):
            block = full_grad[start : start + hidden]
            parts.append(block[lo : lo + width])
        return tp.cat(parts, dim=0)
    if name == "block.qkv.bias":
        return expected_slice(
            "block.qkv.weight", reference, rank, world, full_grad.reshape(-1, 1)
        ).reshape(-1)
    if name == "head.weight":
        width = full_grad.shape[0] // world
        return full_grad[rank * width : (rank + 1) * width]
    if name in ("block.proj.weight", "block.fc2.weight"):
        width = full_grad.shape[1] // world
        return full_grad[:, rank * width : (rank + 1) * width]
    if name == "block.fc1.weight":
        width = full_grad.shape[0] // world
        return full_grad[rank * width : (rank + 1) * width]
    if name == "block.fc1.bias":
        width = full_grad.shape[0] // world
        return full_grad[rank * width : (rank + 1) * width]
    raise KeyError(name)


def main() -> None:
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    dist.init_process_group(backend="nccl")
    tp.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}"
    tp.manual_seed(7)

    reference = Net().to(device)
    sharded = copy.deepcopy(reference)
    apply_tensor_parallel(sharded, group=dist.group.WORLD, plan=PLAN)

    ids = tp.randint(0, 64, (2, 8)).to(device)

    def step(model):
        model.zero_grad(set_to_none=True)
        out = model(ids)
        loss = out.square().mean()
        loss.backward()
        return out.detach(), loss.detach()

    ref_out, ref_loss = step(reference)
    tp_out, tp_loss = step(sharded)

    assert tp.allclose(tp_out, ref_out, atol=2e-4), (
        f"rank {rank}: logits mismatch {(tp_out - ref_out).abs().max()}"
    )
    assert abs(float(tp_loss) - float(ref_loss)) < 2e-4, (
        f"rank {rank}: loss {float(tp_loss)} vs {float(ref_loss)}"
    )

    for name, shard in sharded.named_parameters():
        if not name.endswith((".weight", ".bias")):
            continue
        full = dict(reference.named_parameters())[name]
        if shard.grad is None or full.grad is None:
            continue
        if shard.shape == full.grad.shape:
            expected = full.grad
        else:
            expected = expected_slice(name, reference, rank, world, full.grad)
        assert shard.shape == expected.shape, (
            f"rank {rank}: {name} shape {shard.shape} != {expected.shape}"
        )
        diff = (shard.grad - expected).abs().max()
        assert float(diff) < 2e-4, f"rank {rank}: {name} grad mismatch {float(diff)}"

    if rank == 0:
        print("TP_NUMERICS_OK")
    dist.barrier()


if __name__ == "__main__":
    main()
