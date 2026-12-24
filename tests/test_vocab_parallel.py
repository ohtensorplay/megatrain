# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""The vocabulary-sharded objective must equal the materialized-logits one."""

import pytest
import tensorplay as tp
import tensorplay.nn.functional as F

from megatrain import TrainSample, collate
from megatrain.losses import TensorBatch, sft_loss_vocab_parallel

if not hasattr(tp.nn.parallel, "VocabParallelHead"):
    pytest.skip(
        "tensorplay.nn.parallel.VocabParallelHead not in installed wheel",
        allow_module_level=True,
    )

B, S, VOCAB, HIDDEN = 2, 8, 32, 16


def _batch():
    tp.manual_seed(0)
    rows = tp.randint(0, VOCAB, (B, S)).tolist()
    masks = [[1, 1, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 0]]
    samples = [
        TrainSample(token_ids=[int(v) for v in row], loss_mask=mask)
        for row, mask in zip(rows, masks, strict=True)
    ]
    return TensorBatch(collate(samples), device="cpu")


def _reference(hidden, batch, weight):
    """Same shift, mask and denominator as the loss, via log_softmax + gather."""
    ids = batch.input_ids[:, 1:].reshape(-1)
    mask = batch.loss_mask[:, 1:].reshape(-1)
    rows = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
    safe = ids.masked_fill(mask == 0, 0)
    logp = F.log_softmax(rows @ weight.t(), dim=-1)
    token = -tp.gather(logp, -1, safe.unsqueeze(-1)).squeeze(-1)
    keep = mask.to(token.dtype)
    return (token * keep).sum() / keep.sum().clamp(min=1.0)


def test_sharded_head_matches_logits_loss_and_gradients():
    batch = _batch()
    tp.manual_seed(1)
    hidden = tp.randn(B, S, HIDDEN)
    tp.manual_seed(2)
    weight = tp.randn(VOCAB, HIDDEN) * 0.1

    hidden_logits = hidden.clone().requires_grad_()
    weight_logits = weight.clone().requires_grad_()
    reference = _reference(hidden_logits, batch, weight_logits)

    hidden_shard = hidden.clone().requires_grad_()
    head = tp.nn.parallel.VocabParallelHead(HIDDEN, VOCAB, weight=weight)
    sharded, diag = sft_loss_vocab_parallel(hidden_shard, batch, head)

    reference.backward()
    sharded.backward()

    assert float(diag["tokens"]) == 12
    assert int(diag["local_vocab"]) == VOCAB
    assert float(reference) == pytest.approx(float(sharded), rel=1e-6, abs=1e-6)
    assert float((head.weight.grad - weight_logits.grad).abs().max()) == pytest.approx(
        0.0, abs=1e-5
    )
    assert float((hidden_shard.grad - hidden_logits.grad).abs().max()) == pytest.approx(
        0.0, abs=1e-5
    )
    assert float(head.weight.grad.abs().sum()) > 0.0


def test_distillation_is_rejected_for_a_sharded_head():
    batch = _batch()
    head = tp.nn.parallel.VocabParallelHead(HIDDEN, VOCAB)
    hidden = tp.randn(B, S, HIDDEN)
    with pytest.raises(NotImplementedError):
        sft_loss_vocab_parallel(
            hidden, batch, head, teacher_logprobs=tp.zeros(B, S), distill_coef=1.0
        )
