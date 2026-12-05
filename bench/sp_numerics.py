# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Two-rank tensor + sequence parallel agreement check.

Run under the TensorPlay launcher::

    python -m tensorplay.distributed.run --nproc-per-node 2 bench/sp_numerics.py

The residual stream is sharded along the sequence dimension. Column-parallel
projections all-gather the sequence before computing, row-parallel projections
sum and reduce-scatter their partial outputs, and the token/position
embeddings scatter only this rank's positions. Layer norms and residual adds
therefore run on a smaller activation, and a final gather restores the full
sequence for the output head.

Each rank builds the same dense reference (identical seed) and compares the
full logits, the loss, the TP weight shards and the cross-rank sum of the
replicated parameters against the dense gradients.
"""

from __future__ import annotations

import copy
import os

import tensorplay as tp
import tensorplay.distributed as dist
from tensorplay.nn.parallel import apply_tensor_parallel, gather_sequence


class Block(tp.nn.Module):
    def __init__(self, hidden: int, heads: int) -> None:
        super().__init__()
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
        # The projection gathered the sequence back to its full length, which
        # may be longer than the sharded residual stream that entered it.
        batch, seq = q.shape[0], q.shape[1]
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
        self.tok = tp.nn.Embedding(vocab, hidden)
        self.pos = tp.nn.Embedding(16, hidden)
        self.block = Block(hidden, heads)
        self.norm = tp.nn.LayerNorm(hidden)
        self.head = tp.nn.Linear(hidden, vocab, bias=False)
        self.sequence_parallel = False
        self.group = None

    def forward(self, ids):
        position = tp.arange(ids.shape[1], device=ids.device)
        position = position.unsqueeze(0).expand(ids.shape[0], -1)
        x = self.tok(ids) + self.pos(position)
        x = self.block(x)
        x = self.norm(x)
        if self.sequence_parallel:
            x = gather_sequence(x, self.group, reduce_grad=False)
        return self.head(x)


PLAN = {
    "tok": "vocab",
    "pos": "sequence",
    "block.qkv": ("qkv", 4),
    "block.proj": "row",
    "block.fc1": "column",
    "block.fc2": "row",
    "head": "column-gather",
}

SHARDED_DIM0 = {
    "block.qkv.weight",
    "block.qkv.bias",
    "block.fc1.weight",
    "block.fc1.bias",
    "head.weight",
    "tok.weight",
}
SHARDED_DIM1 = {"block.proj.weight", "block.fc2.weight"}


def expected_slice(name: str, reference, rank: int, world: int, full_grad):
    if name == "tok.weight":
        width = full_grad.shape[0] // world
        return full_grad[rank * width : (rank + 1) * width]
    if name == "block.qkv.weight":
        hidden = reference.block.qkv.weight.shape[0] // 3
        width = hidden // world
        lo = rank * width
        return tp.cat(
            [
                full_grad[start : start + hidden][lo : lo + width]
                for start in (0, hidden, 2 * hidden)
            ],
            dim=0,
        )
    if name == "block.qkv.bias":
        return expected_slice(
            "block.qkv.weight", reference, rank, world, full_grad.reshape(-1, 1)
        ).reshape(-1)
    if name in SHARDED_DIM0:
        width = full_grad.shape[0] // world
        return full_grad[rank * width : (rank + 1) * width]
    if name in SHARDED_DIM1:
        width = full_grad.shape[1] // world
        return full_grad[:, rank * width : (rank + 1) * width]
    raise KeyError(name)


def main() -> None:
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    dist.init_process_group(backend="nccl")
    tp.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}"
    tp.manual_seed(11)

    reference = Net().to(device)
    sharded = copy.deepcopy(reference)
    sharded.sequence_parallel = True
    sharded.group = dist.group.WORLD
    apply_tensor_parallel(
        sharded,
        group=dist.group.WORLD,
        plan=PLAN,
        sequence_parallel=True,
    )

    ids = tp.randint(0, 64, (2, 8)).to(device)

    def step(model):
        model.zero_grad(set_to_none=True)
        out = model(ids)
        loss = out.square().mean()
        loss.backward()
        return out.detach(), loss.detach()

    ref_out, ref_loss = step(reference)
    sp_out, sp_loss = step(sharded)

    assert tp.allclose(sp_out, ref_out, atol=2e-4), (
        f"rank {rank}: logits mismatch {(sp_out - ref_out).abs().max()}"
    )
    assert abs(float(sp_loss) - float(ref_loss)) < 2e-4, (
        f"rank {rank}: loss {float(sp_loss)} vs {float(ref_loss)}"
    )

    full_params = dict(reference.named_parameters())
    for name, parameter in sharded.named_parameters():
        # A wrapped module parks its parameters one level down; the dense
        # reference has the unwrapped name.
        reference_name = name.replace(".module.", ".")
        full = full_params[reference_name]
        if parameter.grad is None or full.grad is None:
            continue
        if name in SHARDED_DIM0 or name in SHARDED_DIM1:
            expected = expected_slice(name, reference, rank, world, full.grad)
            actual = parameter.grad
        elif name.startswith("pos.module."):
            # The scatter wrapper all-gathers the output gradient, so the
            # replicated table still sees every position and needs no sum.
            expected = full.grad
            actual = parameter.grad
        else:
            # Replicated norm over the sequence shard: each rank saw only its
            # own positions, so the dense value is the sum over the group.
            expected = full.grad
            actual = parameter.grad.clone()
            dist.all_reduce(actual, op=dist.ReduceOp.SUM)
        assert actual.shape == expected.shape, (
            f"rank {rank}: {name} shape {actual.shape} != {expected.shape}"
        )
        diff = (actual - expected).abs().max()
        assert float(diff) < 2e-4, f"rank {rank}: {name} grad mismatch {float(diff)}"

    if rank == 0:
        print("SP_NUMERICS_OK")
    dist.barrier()


if __name__ == "__main__":
    main()
