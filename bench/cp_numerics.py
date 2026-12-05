# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Two-rank context-parallel agreement check.

Run under the TensorPlay launcher::

    python -m tensorplay.distributed.run --nproc-per-node 2 bench/cp_numerics.py

Each rank owns one contiguous block of a sequence that all ranks build from the
same seed. The dense reference is built on every rank too, so the comparison is
exact rather than cross-device: the local logits must match the dense logits at
the same global positions, and the data-parallel reduction of the local
gradients (a sum over the context-parallel group) must match the dense
gradients of the full-sequence loss.
"""

from __future__ import annotations

import os

import tensorplay as tp
import tensorplay.distributed as dist
import tensorplay.nn.functional as F
from tensorplay.nn.parallel import context_parallel_attention


class Net(tp.nn.Module):
    def __init__(self, seq: int, hidden: int = 32, heads: int = 4, vocab: int = 64) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.tok = tp.nn.Embedding(vocab, hidden)
        self.pos = tp.nn.Embedding(seq, hidden)
        self.qkv = tp.nn.Linear(hidden, 3 * hidden)
        self.proj = tp.nn.Linear(hidden, hidden)
        self.ln = tp.nn.LayerNorm(hidden)
        self.head = tp.nn.Linear(hidden, vocab, bias=False)
        self.group = None

    def forward(self, ids, positions):
        batch, seq = ids.shape
        x = self.tok(ids) + self.pos(positions)
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.reshape(batch, seq, self.heads, self.head_dim).transpose(1, 2)
        k = k.reshape(batch, seq, self.heads, self.head_dim).transpose(1, 2)
        v = v.reshape(batch, seq, self.heads, self.head_dim).transpose(1, 2)
        if self.group is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            out = context_parallel_attention(q, k, v, self.group, is_causal=True)
        out = out.transpose(1, 2).reshape(batch, seq, self.heads * self.head_dim)
        x = x + self.proj(out)
        return self.head(self.ln(x))


def main() -> None:
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    dist.init_process_group(backend="nccl")
    tp.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}"
    tp.manual_seed(7)

    full_seq = 8
    batch = 2
    local_seq = full_seq // world
    start = rank * local_seq

    ids = tp.randint(0, 64, (batch, full_seq)).to(device)
    positions = tp.arange(full_seq, device=device).unsqueeze(0).expand(batch, -1)
    local_ids = ids[:, start : start + local_seq]
    local_positions = positions[:, start : start + local_seq]

    dense = Net(full_seq).to(device)
    sharded = Net(full_seq).to(device)
    sharded.load_state_dict(dense.state_dict())
    sharded.group = dist.group.WORLD

    def step(model, tokens, pos):
        model.zero_grad(set_to_none=True)
        logits = model(tokens, pos)
        loss = logits.square().mean()
        loss.backward()
        return logits.detach(), loss.detach()

    dense_logits, dense_loss = step(dense, ids, positions)
    local_logits, local_loss = step(sharded, local_ids, local_positions)

    expected = dense_logits[:, start : start + local_seq]
    assert tp.allclose(local_logits, expected, atol=2e-4), (
        f"rank {rank}: logits mismatch {(local_logits - expected).abs().max()}"
    )

    # The local loss is a mean over one block; the dense loss is a mean over all
    # blocks. Summing the local gradients and dividing by the world size is the
    # same data-parallel reduction the trainer performs.
    dense_grads = dict(dense.named_parameters())
    for name, parameter in sharded.named_parameters():
        if parameter.grad is None:
            continue
        expected_grad = dense_grads[name].grad
        actual = parameter.grad.clone()
        dist.all_reduce(actual, op=dist.ReduceOp.SUM)
        actual = actual / world
        assert actual.shape == expected_grad.shape, (
            f"rank {rank}: {name} shape {actual.shape} != {expected_grad.shape}"
        )
        diff = (actual - expected_grad).abs().max()
        assert float(diff) < 2e-4, f"rank {rank}: {name} grad mismatch {float(diff)}"

    loss_sum = local_loss.clone()
    dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
    assert abs(float(loss_sum) - world * float(dense_loss)) < 2e-4, (
        f"rank {rank}: summed local loss {float(loss_sum)} vs {world * float(dense_loss)}"
    )

    if rank == 0:
        print("CP_NUMERICS_OK")
    dist.barrier()


if __name__ == "__main__":
    main()
