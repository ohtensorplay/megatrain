# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Generic training objectives on TensorPlay.

``sft_loss`` is the next-token cross-entropy used by pretraining and SFT. It
also accepts optional frozen teacher log-probabilities, in which case an
estimator-based KL term is added (on-policy distillation). No rollout data,
rewards, advantages or importance ratios are involved: those belong to the RL
layer.

Loss functions return ``(loss, diagnostics)``. The trainer computes a masked
mean per microbatch and weights microbatches by their share of target tokens,
so accumulation is exact for any token-budget packing.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import tensorplay as tp
import tensorplay.nn.functional as F

from .batch import TrainBatch
from .kl import approx_kl

LOSS_TYPES = ("sft", "pretrain", "distill")

__all__ = [
    "LOSS_TYPES",
    "TensorBatch",
    "masked_mean",
    "mtp_sft_loss",
    "sft_loss",
    "sft_loss_vocab_parallel",
    "sft_loss_with_head",
    "token_logprobs",
]


class TensorBatch:
    """TensorPlay tensors for one :class:`~megatrain.batch.TrainBatch`."""

    def __init__(self, batch: TrainBatch, device: str = "cpu") -> None:
        self.input_ids = tp.tensor(batch.input_ids, dtype=tp.long, device=device)
        self.attention_mask = tp.tensor(batch.attention_mask, dtype=tp.float32, device=device)
        self.loss_mask = tp.tensor(batch.loss_mask, dtype=tp.float32, device=device)
        self.cu_seqlens = tp.tensor(batch.cu_seqlens, dtype=tp.long, device=device)
        self.max_len = batch.max_len
        # Host-side flags so downstream losses and attention can take fast paths
        # without forcing a device sync.
        self.binary_mask = all(m == 0 or m == 1 for row in batch.loss_mask for m in row)
        self.all_attended = all(m != 0 for row in batch.attention_mask for m in row)
        # Pure right-padding ([1..1, 0..0] per row, with loss_mask == 0 on pad
        # tokens) is mathematically identical to unpadded causal attention and
        # causal GatedDeltaNet on all real tokens and loss-masked gradients.
        # Batches whose loss_mask has a different width (e.g. dLLM canvas masks)
        # fall back cleanly to False.
        right_padded_only = bool(batch.attention_mask) and (
            len(batch.attention_mask) == len(batch.loss_mask)
        )
        if right_padded_only:
            for attn_row, loss_row in zip(batch.attention_mask, batch.loss_mask, strict=True):
                if len(attn_row) != len(loss_row):
                    right_padded_only = False
                    break
                seen_pad = False
                for a, m in zip(attn_row, loss_row, strict=True):
                    if a == 0:
                        seen_pad = True
                        if m != 0:
                            right_padded_only = False
                            break
                    elif seen_pad:
                        right_padded_only = False
                        break
                if not right_padded_only:
                    break
        self.right_padded_only = right_padded_only

        # Precompute flat shifted target indices on host (zero device sync) so
        # fused head losses only project active supervised tokens through lm_head.
        seq_len = len(batch.input_ids[0]) if batch.input_ids else 0
        shift_len = max(0, seq_len - 1)
        self._total_shifted_rows = len(batch.input_ids) * shift_len
        aligned_rows = len(batch.input_ids) == len(batch.loss_mask) and all(
            len(id_row) == seq_len and len(mask_row) == seq_len
            for id_row, mask_row in zip(batch.input_ids, batch.loss_mask, strict=True)
        )
        if self.binary_mask and shift_len > 0 and aligned_rows:
            active_idx: list[int] = []
            active_ids: list[int] = []
            row_counts: list[int] = []
            for row_i, (id_row, mask_row) in enumerate(
                zip(batch.input_ids, batch.loss_mask, strict=True)
            ):
                base = row_i * shift_len
                cnt = 0
                for col_i in range(shift_len):
                    if mask_row[col_i + 1] != 0:
                        active_idx.append(base + col_i)
                        active_ids.append(id_row[col_i + 1])
                        cnt += 1
                row_counts.append(cnt)
            self._active_target_indices_host: tuple[int, ...] | None = tuple(active_idx)
            self._active_target_ids_host: tuple[int, ...] | None = tuple(active_ids)
            self._active_target_row_counts_host: tuple[int, ...] | None = tuple(row_counts)
        else:
            self._active_target_indices_host = None
            self._active_target_ids_host = None
            self._active_target_row_counts_host = None
        self._active_targets_cache: dict[str, tuple[tp.Tensor, tp.Tensor]] = {}

    def active_targets(
        self, device: str | tp.device | None = None
    ) -> tuple[tp.Tensor, tp.Tensor, tuple[int, ...], int] | None:
        """Return ``(active_idx, active_ids, row_counts, total_rows)`` with zero device sync."""
        if (
            self._active_target_indices_host is None
            or self._active_target_ids_host is None
            or self._active_target_row_counts_host is None
        ):
            return None
        target_dev = self.input_ids.device if device is None else tp.device(device)
        key = str(target_dev)
        cached = self._active_targets_cache.get(key)
        if cached is None:
            idx_t = tp.tensor(self._active_target_indices_host, dtype=tp.long, device=target_dev)
            ids_t = tp.tensor(self._active_target_ids_host, dtype=tp.long, device=target_dev)
            cached = (idx_t, ids_t)
            self._active_targets_cache[key] = cached
        return (
            cached[0],
            cached[1],
            self._active_target_row_counts_host,
            self._total_shifted_rows,
        )


def token_logprobs(logits, input_ids):
    """Log-probability of each target token, shape ``[B, L]``.

    Uses ``gather(logits) - logsumexp(logits)`` instead of materializing a full
    ``[B, L, vocab]`` ``log_softmax``. NOTE: on TensorPlay 1.3 / RTX 3090 the
    analogous CE path measured ~17% slower and higher peak memory than the
    native kernel; benchmark this path on your hardware before enabling it as
    a production optimization.
    """
    target = tp.gather(logits, -1, input_ids.unsqueeze(-1)).squeeze(-1)
    return target - tp.logsumexp(logits, dim=-1)


def masked_mean(x, mask, denom=None):
    """Masked mean with an explicit denominator (caller controls normalization)."""
    keep = mask.to(x.dtype)
    denominator = keep.sum().clamp(min=1.0) if denom is None else denom
    return (x * keep).sum() / denominator


def _binary_mask(batch) -> bool:
    """Whether every target mask entry is exactly 0 or 1.

    The fast CE path expresses the mask through ``ignore_index``, which can
    only drop targets; fractional or soft masks must use the weighted path.
    ``TensorBatch`` records the answer on the host when it is built, so this
    normally costs nothing and never forces a device sync.
    """
    flag = getattr(batch, "binary_mask", None)
    if flag is not None:
        return flag
    mask = batch.loss_mask
    if mask.numel() == 0:
        return True
    return bool(mask.eq(0).logical_or(mask.eq(1)).all().item())


def sft_loss(
    logits,
    batch: TensorBatch,
    *,
    teacher_logprobs=None,
    distill_coef: float = 0.0,
    kl_type: str = "k3",
    label_smoothing: float = 0.0,
    ce_chunk_tokens: int | None = None,
    ce_impl: str = "native",
    mtp_hidden=None,
    mtp_logits=None,
    mtp_loss_coef: float = 0.0,
    head_weight=None,
    head_bias=None,
):
    """Next-token CE with optional frozen-teacher KL.

    Shift by one: logits at position ``t`` predict ``input_ids[t+1]``. The
    target mask is therefore ``loss_mask[:, 1:]`` — a 1 marks a target token,
    so prompt positions and padding never contribute.

    ``teacher_logprobs`` must be per-token log-probs of shape ``[B, L]`` from a
    frozen model; ``distill_coef > 0`` adds ``coef * KL(student || teacher)``.

    ``ce_chunk_tokens`` and ``ce_impl="logsumexp"`` are experimental escape
    hatches, NOT production optimizations: on TensorPlay 1.3 / RTX 3090 both
    measured slower (0.83x) with higher peak memory than the native CE. Keep
    the defaults unless your own A/B disagrees. ``logsumexp`` only supports
    ``label_smoothing == 0``.
    """
    if teacher_logprobs is None and distill_coef:
        raise ValueError("distill_coef > 0 requires teacher_logprobs")
    if ce_chunk_tokens is not None and ce_chunk_tokens < 1:
        raise ValueError("ce_chunk_tokens must be >= 1 when set")
    if ce_impl not in ("native", "native_ignore", "logsumexp"):
        raise ValueError("ce_impl must be 'native', 'native_ignore' or 'logsumexp'")
    if ce_impl == "logsumexp" and label_smoothing:
        raise ValueError("ce_impl='logsumexp' requires label_smoothing == 0")

    if hasattr(logits, "main") and hasattr(logits, "mtp_hidden"):
        return mtp_sft_loss(
            logits,
            batch,
            head_weight=head_weight,
            head_bias=head_bias,
            mtp_loss_coef=mtp_loss_coef,
            teacher_logprobs=teacher_logprobs,
            distill_coef=distill_coef,
            kl_type=kl_type,
            label_smoothing=label_smoothing,
        )
    if (mtp_hidden is not None or mtp_logits is not None) and mtp_loss_coef != 0.0:
        return mtp_sft_loss(
            logits,
            batch,
            head_weight=head_weight,
            head_bias=head_bias,
            mtp_hidden=mtp_hidden,
            mtp_logits=mtp_logits,
            mtp_loss_coef=mtp_loss_coef,
            teacher_logprobs=teacher_logprobs,
            distill_coef=distill_coef,
            kl_type=kl_type,
            label_smoothing=label_smoothing,
        )

    vocab = logits.shape[-1]

    # Fast path for the dominant pretraining/SFT case: binary loss mask, no
    # label smoothing, no distillation. The shift-by-one is applied to the
    # small target/mask vectors instead of to the logits, so the
    # ``[tokens, vocab]`` tensor is consumed through its existing contiguous
    # 2-D view (no copy), and ``ignore_index`` folds the mask into the native
    # reduction instead of producing a per-token loss tensor that another
    # kernel multiplies and sums.
    if (
        ce_impl != "logsumexp"
        and ce_chunk_tokens is None
        and teacher_logprobs is None
        and label_smoothing == 0.0
        and _binary_mask(batch)
    ):
        batch_size, seq_len = batch.input_ids.shape
        ignore = tp.full(
            (batch_size, 1),
            -100,
            dtype=batch.input_ids.dtype,
            device=batch.input_ids.device,
        )
        mask_pad = tp.zeros(
            (batch_size, 1),
            dtype=batch.loss_mask.dtype,
            device=batch.loss_mask.device,
        )
        targets = tp.cat([batch.input_ids[:, 1:], ignore], dim=1)
        target_mask = tp.cat([batch.loss_mask[:, 1:], mask_pad], dim=1)
        targets = targets.masked_fill(target_mask == 0, -100)
        tokens = target_mask.ne(0).sum()
        # ``mean`` reduction divides by the kept-token count and is undefined
        # when every token is masked out (0/0 -> NaN). Sum and clamp the
        # denominator explicitly, which keeps the same average for any
        # non-empty mask and makes the empty mask an exact zero.
        ce_sum = F.cross_entropy(
            logits.reshape(batch_size * seq_len, vocab),
            targets.reshape(-1),
            reduction="sum",
            ignore_index=-100,
        )
        ce = ce_sum / tokens.to(ce_sum.dtype).clamp(min=1.0)
        diag = {
            "ce": ce.detach(),
            "tokens": tokens.detach(),
        }
        return ce, diag

    shift_logits = logits[:, :-1, :]
    shift_ids = batch.input_ids[:, 1:]
    shift_mask = batch.loss_mask[:, 1:]
    flat_logits = shift_logits.reshape(-1, vocab)
    flat_ids = shift_ids.reshape(-1)

    def _native(rows, targets, mask_rows):
        return F.cross_entropy(rows, targets, reduction="none", label_smoothing=label_smoothing)

    def _native_ignore(rows, targets, mask_rows):
        # CE with ignore_index zeroes masked targets inside the native kernel,
        # removing one elementwise multiply from the common SFT path.
        safe = targets.masked_fill(mask_rows == 0, -100)
        return F.cross_entropy(
            rows,
            safe,
            reduction="none",
            ignore_index=-100,
            label_smoothing=label_smoothing,
        )

    def _logsumexp(rows, targets, mask_rows):
        log_norm = tp.logsumexp(rows, dim=-1)
        target_logit = tp.gather(rows, -1, targets.unsqueeze(-1)).squeeze(-1)
        return log_norm - target_logit

    compute = {
        "native": _native,
        "native_ignore": _native_ignore,
        "logsumexp": _logsumexp,
    }[ce_impl]
    flat_mask = shift_mask.reshape(-1)
    if ce_chunk_tokens is not None and flat_logits.shape[0] > ce_chunk_tokens:
        pieces = [
            compute(
                flat_logits[start : start + ce_chunk_tokens],
                flat_ids[start : start + ce_chunk_tokens],
                flat_mask[start : start + ce_chunk_tokens],
            )
            for start in range(0, flat_logits.shape[0], ce_chunk_tokens)
        ]
        token_ce = tp.cat(pieces).reshape(shift_mask.shape)
    else:
        token_ce = compute(flat_logits, flat_ids, flat_mask).reshape(shift_mask.shape)
    keep = shift_mask.to(token_ce.dtype)
    denom = keep.sum().clamp(min=1.0)
    numerator = token_ce.sum() if ce_impl == "native_ignore" else (token_ce * keep).sum()
    ce = numerator / denom
    loss = ce
    diag = {"ce": ce.detach(), "tokens": keep.sum().detach()}
    if teacher_logprobs is not None and distill_coef:
        student = token_logprobs(logits, batch.input_ids)[:, :-1]
        teacher = teacher_logprobs[:, :-1]
        kl = masked_mean(approx_kl(student, teacher, kl_type=kl_type), keep, denom=denom)
        loss = loss + distill_coef * kl
        diag["kl"] = kl.detach()
    return loss, diag


class _ChunkedLinearCrossEntropy(tp.autograd.Function):
    """Exact sequence-chunked linear cross-entropy with O(chunk_tokens * vocab) peak HBM.

    Never retains all ``[N, vocab]`` chunk logits simultaneously across forward/backward:
    forward evaluates one ``[chunk, vocab]`` slice at a time under ``no_grad()``, and
    backward recomputes one slice at a time via ``F.linear_cross_entropy`` so large
    vocabularies (e.g. 248,320) stay strictly under ~250-500 MB peak logits HBM even
    at ``pack_tokens=4096`` or multi-pair APO-zero micro-batches with GC disabled.
    """

    @staticmethod
    def forward(
        ctx: Any,
        rows: tp.Tensor,
        head_weight: tp.Tensor,
        targets: tp.Tensor,
        head_bias: tp.Tensor | None,
        ignore_index: int,
        chunk_tokens: int,
    ) -> tp.Tensor:
        if head_bias is not None:
            ctx.save_for_backward(rows, head_weight, targets, head_bias)
            ctx.has_bias = True
            ctx.bias_needs_grad = bool(head_bias.requires_grad)
        else:
            ctx.save_for_backward(rows, head_weight, targets)
            ctx.has_bias = False
            ctx.bias_needs_grad = False
        ctx.ignore_index = int(ignore_index)
        ctx.chunk_tokens = max(1, int(chunk_tokens))
        ctx.weight_needs_grad = bool(head_weight.requires_grad)

        n_rows = int(rows.shape[0])
        dev = rows.device
        dev_cm = tp.cuda.device(dev) if getattr(dev, "type", None) == "cuda" else nullcontext()
        pieces: list[tp.Tensor] = []
        with dev_cm, tp.no_grad():
            for start in range(0, n_rows, ctx.chunk_tokens):
                end = min(start + ctx.chunk_tokens, n_rows)
                pieces.append(
                    F.linear_cross_entropy(
                        rows[start:end],
                        head_weight,
                        targets[start:end],
                        linear_bias=head_bias,
                        ignore_index=ctx.ignore_index,
                        reduction="none",
                    )
                )
        return pieces[0] if len(pieces) == 1 else tp.cat(pieces, dim=0)

    @staticmethod
    def backward(ctx: Any, grad_output: tp.Tensor):
        if ctx.has_bias:
            rows, head_weight, targets, head_bias = ctx.saved_tensors
        else:
            rows, head_weight, targets = ctx.saved_tensors
            head_bias = None
        n_rows = int(rows.shape[0])
        dev = rows.device
        dev_cm = tp.cuda.device(dev) if getattr(dev, "type", None) == "cuda" else nullcontext()
        grad_rows_parts: list[tp.Tensor] = []
        grad_weight: tp.Tensor | None = None
        grad_bias: tp.Tensor | None = None

        with dev_cm, tp.enable_grad():
            for start in range(0, n_rows, ctx.chunk_tokens):
                end = min(start + ctx.chunk_tokens, n_rows)
                r_chunk = rows[start:end].detach().requires_grad_(True)
                w_arg = (
                    head_weight.detach().requires_grad_(True)
                    if ctx.weight_needs_grad
                    else head_weight.detach()
                )
                b_arg = (
                    head_bias.detach().requires_grad_(True)
                    if ctx.bias_needs_grad
                    else (head_bias.detach() if head_bias is not None else None)
                )
                ce_chunk = F.linear_cross_entropy(
                    r_chunk,
                    w_arg,
                    targets[start:end],
                    linear_bias=b_arg,
                    ignore_index=ctx.ignore_index,
                    reduction="none",
                )
                inputs: list[tp.Tensor] = [r_chunk]
                if ctx.weight_needs_grad:
                    inputs.append(w_arg)
                if ctx.bias_needs_grad:
                    assert b_arg is not None
                    inputs.append(b_arg)
                grads = tp.autograd.grad(ce_chunk, inputs, grad_outputs=grad_output[start:end])
                grad_rows_parts.append(grads[0])
                g_idx = 1
                if ctx.weight_needs_grad:
                    gw = grads[g_idx]
                    grad_weight = gw if grad_weight is None else (grad_weight + gw)
                    g_idx += 1
                if ctx.bias_needs_grad:
                    gb = grads[g_idx]
                    grad_bias = gb if grad_bias is None else (grad_bias + gb)
                del ce_chunk, r_chunk, w_arg, b_arg, grads

        grad_rows = (
            grad_rows_parts[0] if len(grad_rows_parts) == 1 else tp.cat(grad_rows_parts, dim=0)
        )
        return grad_rows, grad_weight, None, grad_bias, None, None


def _linear_cross_entropy_on_device(
    rows: tp.Tensor,
    head_weight: tp.Tensor,
    targets: tp.Tensor,
    *,
    head_bias=None,
    ignore_index: int = -100,
    ce_chunk_tokens: int | None = None,
) -> tp.Tensor:
    """Run ``F.linear_cross_entropy(..., reduction='none')`` with 2-GPU guard and O(chunk) HBM."""

    def _run_slice(r_slice: tp.Tensor, t_slice: tp.Tensor) -> tp.Tensor:
        if getattr(r_slice.device, "type", None) == "cuda":
            with tp.cuda.device(r_slice.device):
                out = F.linear_cross_entropy(
                    r_slice,
                    head_weight,
                    t_slice,
                    linear_bias=head_bias,
                    ignore_index=ignore_index,
                    reduction="none",
                )
            if out.requires_grad:
                dev = r_slice.device
                out.register_hook(lambda g, _d=dev: (tp.cuda.set_device(_d), g)[1])
            return out
        return F.linear_cross_entropy(
            r_slice,
            head_weight,
            t_slice,
            linear_bias=head_bias,
            ignore_index=ignore_index,
            reduction="none",
        )

    n_rows = int(rows.shape[0])
    if ce_chunk_tokens is not None and ce_chunk_tokens > 0 and n_rows > ce_chunk_tokens:
        needs_grad = bool(
            rows.requires_grad
            or head_weight.requires_grad
            or (head_bias is not None and head_bias.requires_grad)
        )
        if tp.is_grad_enabled() and needs_grad:
            return _ChunkedLinearCrossEntropy.apply(
                rows,
                head_weight,
                targets,
                head_bias,
                int(ignore_index),
                int(ce_chunk_tokens),
            )
        pieces = [
            _run_slice(
                rows[start : start + ce_chunk_tokens],
                targets[start : start + ce_chunk_tokens],
            )
            for start in range(0, n_rows, ce_chunk_tokens)
        ]
        return tp.cat(pieces, dim=0)
    return _run_slice(rows, targets)


def sft_loss_with_head(
    hidden,
    batch: TensorBatch,
    head_weight,
    *,
    head_bias=None,
    teacher_logprobs=None,
    distill_coef: float = 0.0,
    kl_type: str = "k3",
    label_smoothing: float = 0.0,
    mtp_hidden=None,
    mtp_logits=None,
    mtp_loss_coef: float = 0.0,
    ce_chunk_tokens: int | None = 1024,
):
    """Next-token CE whose projection never materializes its logits.

    Same objective, mask, denominator and diagnostics as :func:`sft_loss`, but
    the vocabulary projection is fused into the loss through
    ``F.linear_cross_entropy``: the ``[tokens, vocab]`` logits are written once
    by the matmul and are then reused by the loss backward as its own gradient
    buffer. Nothing keeps a second full-size tensor, so a bf16 step pays for
    one logits buffer instead of three (plus the fp32 loss workspace).

    For binary masks on :class:`TensorBatch`, only active supervised tokens
    (``loss_mask[:, 1:] == 1``) are projected through ``head_weight``, skipping
    prompt and padding tokens with zero device synchronization and identical
    gradients.

    Args:
        hidden: ``[B, L, hidden]`` states feeding the output projection.
        batch: the batch whose ``input_ids`` / ``loss_mask`` define the targets.
        head_weight: ``[vocab, hidden]`` projection weight.  Passed as a keyword
            from a trainer's ``loss_kwargs`` so the positional contract stays
            ``loss_fn(model_output, batch)``.

    Returns:
        ``(loss, diagnostics)``, exactly like :func:`sft_loss`.

    Note:
        Class weights, label smoothing and the distillation term need the
        logits themselves; those configurations delegate to :func:`sft_loss`
        and therefore keep the ordinary path.
    """
    if hasattr(hidden, "main") and hasattr(hidden, "mtp_hidden"):
        return mtp_sft_loss(
            hidden,
            batch,
            head_weight=head_weight,
            head_bias=head_bias,
            mtp_loss_coef=mtp_loss_coef,
            teacher_logprobs=teacher_logprobs,
            distill_coef=distill_coef,
            kl_type=kl_type,
            label_smoothing=label_smoothing,
        )
    if (mtp_hidden is not None or mtp_logits is not None) and mtp_loss_coef != 0.0:
        main_loss, main_diag = sft_loss_with_head(
            hidden,
            batch,
            head_weight,
            head_bias=head_bias,
            teacher_logprobs=teacher_logprobs,
            distill_coef=distill_coef,
            kl_type=kl_type,
            label_smoothing=label_smoothing,
            ce_chunk_tokens=ce_chunk_tokens,
        )
        return _add_mtp_loss_terms(
            main_loss,
            main_diag,
            batch,
            head_weight=head_weight,
            head_bias=head_bias,
            mtp_hidden=mtp_hidden,
            mtp_logits=mtp_logits,
            mtp_loss_coef=mtp_loss_coef,
            label_smoothing=label_smoothing,
        )

    if teacher_logprobs is not None and distill_coef:
        logits = F.linear(hidden, head_weight, head_bias)
        return sft_loss(
            logits,
            batch,
            teacher_logprobs=teacher_logprobs,
            distill_coef=distill_coef,
            kl_type=kl_type,
            label_smoothing=label_smoothing,
        )
    if label_smoothing:
        logits = F.linear(hidden, head_weight, head_bias)
        return sft_loss(logits, batch, label_smoothing=label_smoothing)

    vocab = head_weight.shape[0]
    active_info = (
        batch.active_targets(device=hidden.device)
        if _binary_mask(batch) and hasattr(batch, "active_targets")
        else None
    )
    if active_info is not None:
        active_idx, active_ids, _, total_rows = active_info
        n_active = int(active_idx.shape[0])
        if n_active == 0:
            zero = hidden.sum() * 0.0
            zero_tok = tp.zeros((), dtype=batch.loss_mask.dtype, device=hidden.device)
            return zero, {"ce": zero.detach(), "tokens": zero_tok, "vocab": vocab}
        dev_ctx = (
            tp.cuda.device(hidden.device)
            if getattr(hidden.device, "type", None) == "cuda"
            else None
        )
        if dev_ctx is not None:
            dev_ctx.__enter__()
        try:
            all_rows = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
            if n_active < total_rows:
                rows = all_rows.index_select(0, active_idx)
                targets = active_ids
            else:
                rows = all_rows
                targets = batch.input_ids[:, 1:].reshape(-1)
                if targets.device != rows.device:
                    targets = targets.to(rows.device)
            token_ce = _linear_cross_entropy_on_device(
                rows,
                head_weight,
                targets,
                head_bias=head_bias,
                ignore_index=-100,
                ce_chunk_tokens=ce_chunk_tokens,
            )
            ce = token_ce.sum() / float(n_active)
            tokens_t = tp.tensor(
                float(n_active), dtype=batch.loss_mask.dtype, device=token_ce.device
            )
            return ce, {"ce": ce.detach(), "tokens": tokens_t, "vocab": vocab}
        finally:
            if dev_ctx is not None:
                dev_ctx.__exit__(None, None, None)

    ids = batch.input_ids[:, 1:].reshape(-1)
    mask = batch.loss_mask[:, 1:].reshape(-1)
    # -100 is outside the vocabulary, so it can only come from this masking.
    targets = ids.masked_fill(mask == 0, -100)
    rows = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
    if targets.device != rows.device:
        targets = targets.to(rows.device)
    token_ce = _linear_cross_entropy_on_device(
        rows,
        head_weight,
        targets,
        head_bias=head_bias,
        ignore_index=-100,
        ce_chunk_tokens=ce_chunk_tokens,
    )
    keep = mask.to(device=token_ce.device, dtype=token_ce.dtype)
    denom = keep.sum().clamp(min=1.0)
    ce = token_ce.sum() / denom
    return ce, {"ce": ce.detach(), "tokens": keep.sum().detach(), "vocab": vocab}


def sft_loss_vocab_parallel(
    hidden,
    batch: TensorBatch,
    head,
    *,
    teacher_logprobs=None,
    distill_coef: float = 0.0,
):
    """Next-token CE for a vocabulary-sharded output projection.

    Same shift, mask and per-rank normalization as :func:`sft_loss`, but the
    projection is owned by ``head`` (a
    :class:`~tensorplay.nn.parallel.VocabParallelHead`) and never produces the
    full ``[tokens, vocab]`` logits on any rank. The shard exchanges the hidden
    states and the per-token normalizers, so its weight gradient is complete
    over the global batch and does not need a gradient all-reduce.

    Args:
        hidden: ``[B, L, hidden]`` trunk states.
        batch: the batch whose ``input_ids`` / ``loss_mask`` define targets.
        head: the sharded head; passed as a keyword from the trainer's
            ``loss_kwargs``.

    Note:
        Distillation needs full logits, so it is rejected here rather than
        silently materializing them.
    """
    if teacher_logprobs is not None and distill_coef:
        raise NotImplementedError("distillation needs full logits; use an unsharded head")
    ids = batch.input_ids[:, 1:].reshape(-1)
    mask = batch.loss_mask[:, 1:].reshape(-1)
    # -100 is outside the vocabulary, so it can only come from this masking.
    targets = ids.masked_fill(mask == 0, -100)
    rows = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
    token_ce = head.loss(rows, targets)
    keep = mask.to(token_ce.dtype)
    denom = keep.sum().clamp(min=1.0)
    ce = token_ce.sum() / denom
    return ce, {
        "ce": ce.detach(),
        "tokens": keep.sum().detach(),
        "local_vocab": head.local_vocab,
    }


def _normalize_mtp_sequence(seq) -> tuple[tp.Tensor, ...]:
    if seq is None:
        return ()
    if isinstance(seq, tp.Tensor):
        return (seq,)
    return tuple(seq)


def _shifted_mtp_target_mask(batch, shift: int) -> tp.Tensor:
    """Target mask for prediction depth ``k`` (``shift = 1 + k``).

    Strictly shifts ``loss_mask`` by ``1 + k`` so prompt tokens (``loss_mask == 0``)
    never supervise an MTP head, and additionally requires every token along the
    causal fusion chain ``[t, t + 1, ..., t + 1 + k]`` to carry a non-zero
    ``attention_mask`` when present (eliminating left/right padding and padded
    boundary leakage).
    """
    seq_len = int(batch.input_ids.shape[1])
    target_mask = batch.loss_mask[:, shift:]
    attn_mask = getattr(batch, "attention_mask", None)
    if attn_mask is None:
        return target_mask
    pred_len = seq_len - shift
    valid = attn_mask[:, :pred_len].ne(0)
    for offset in range(1, shift + 1):
        valid = valid.logical_and(attn_mask[:, offset : offset + pred_len].ne(0))
    return target_mask * valid.to(target_mask.dtype)


def _single_mtp_depth_ce(
    pred: tp.Tensor,
    batch,
    *,
    shift: int,
    is_logits: bool,
    head_weight=None,
    head_bias=None,
    binary_mask: bool = True,
    label_smoothing: float = 0.0,
) -> tuple[tp.Tensor, tp.Tensor]:
    """Cross-entropy for one MTP depth ``k`` (``shift = 1 + k``)."""
    seq_len = int(batch.input_ids.shape[1])
    pred_len = seq_len - shift
    if pred_len <= 0 or int(pred.shape[1]) == 0:
        zero = pred.sum() * 0.0
        zero_tok = tp.zeros((), dtype=batch.loss_mask.dtype, device=pred.device)
        return zero, zero_tok
    if int(pred.shape[1]) < pred_len:
        raise ValueError(
            f"MTP depth shift={shift} expected at least {pred_len} time steps, "
            f"got shape {tuple(pred.shape)}"
        )

    aligned = pred[:, :pred_len, :]
    target_ids = batch.input_ids[:, shift:]
    target_mask = _shifted_mtp_target_mask(batch, shift)
    flat_ids = target_ids.reshape(-1)
    flat_mask = target_mask.reshape(-1)

    if not is_logits:
        if head_weight is None:
            raise ValueError("mtp_sft_loss with MTP hidden states requires head_weight")
        flat_rows = aligned.reshape(-1, int(aligned.shape[-1]))
        if binary_mask and label_smoothing == 0.0:
            masked_targets = flat_ids.masked_fill(flat_mask == 0, -100)
            token_ce = F.linear_cross_entropy(
                flat_rows,
                head_weight,
                masked_targets,
                linear_bias=head_bias,
                ignore_index=-100,
                reduction="none",
            )
            keep = flat_mask.to(token_ce.dtype)
            tokens = keep.sum()
            return token_ce.sum() / tokens.clamp(min=1.0), tokens
        flat_logits = F.linear(flat_rows, head_weight, head_bias)
    else:
        flat_logits = aligned.reshape(-1, int(aligned.shape[-1]))

    if binary_mask and label_smoothing == 0.0:
        masked_targets = flat_ids.masked_fill(flat_mask == 0, -100)
        keep = flat_mask.to(flat_logits.dtype)
        tokens = keep.sum()
        ce_sum = F.cross_entropy(
            flat_logits,
            masked_targets,
            reduction="sum",
            ignore_index=-100,
        )
        return ce_sum / tokens.to(ce_sum.dtype).clamp(min=1.0), tokens

    token_ce = F.cross_entropy(
        flat_logits,
        flat_ids,
        reduction="none",
        label_smoothing=label_smoothing,
    )
    keep = flat_mask.to(token_ce.dtype)
    tokens = keep.sum()
    return (token_ce * keep).sum() / tokens.clamp(min=1.0), tokens


def _add_mtp_loss_terms(
    main_loss: tp.Tensor,
    main_diag: dict[str, tp.Tensor | int | float],
    batch,
    *,
    head_weight=None,
    head_bias=None,
    mtp_hidden=None,
    mtp_logits=None,
    mtp_loss_coef: float = 0.1,
    label_smoothing: float = 0.0,
) -> tuple[tp.Tensor, dict[str, tp.Tensor | int | float]]:
    if mtp_loss_coef < 0.0:
        raise ValueError("mtp_loss_coef must be non-negative")
    logits_seq = _normalize_mtp_sequence(mtp_logits)
    hidden_seq = _normalize_mtp_sequence(mtp_hidden)
    use_logits = len(logits_seq) > 0 and (head_weight is None or len(hidden_seq) == 0)
    preds = logits_seq if use_logits else hidden_seq
    num_heads = len(preds)
    diag = dict(main_diag)
    if num_heads == 0 or mtp_loss_coef == 0.0:
        zero_val = main_loss.detach() * 0.0
        diag["mtp_ce"] = zero_val
        diag["mtp_tokens"] = tp.zeros((), dtype=batch.loss_mask.dtype, device=main_loss.device)
        return main_loss, diag

    binary = _binary_mask(batch)
    depth_losses: list[tp.Tensor] = []
    total_mtp_tokens: tp.Tensor | None = None
    for idx, pred in enumerate(preds):
        shift = 2 + idx  # depth k = idx + 1 predicts t + 1 + k
        ce_k, tok_k = _single_mtp_depth_ce(
            pred,
            batch,
            shift=shift,
            is_logits=use_logits,
            head_weight=head_weight,
            head_bias=head_bias,
            binary_mask=binary,
            label_smoothing=label_smoothing,
        )
        depth_losses.append(ce_k)
        total_mtp_tokens = tok_k if total_mtp_tokens is None else (total_mtp_tokens + tok_k)

    mean_mtp_ce = sum(depth_losses) / float(num_heads)
    assert total_mtp_tokens is not None
    diag["mtp_ce"] = mean_mtp_ce.detach()
    diag["mtp_tokens"] = total_mtp_tokens.detach()
    return main_loss + mtp_loss_coef * mean_mtp_ce, diag


def mtp_sft_loss(
    model_output,
    batch: TensorBatch,
    *,
    head_weight=None,
    head_bias=None,
    mtp_hidden=None,
    mtp_logits=None,
    mtp_loss_coef: float = 0.1,
    teacher_logprobs=None,
    distill_coef: float = 0.0,
    kl_type: str = "k3",
    label_smoothing: float = 0.0,
):
    """Joint main-trunk + Multi-Token Prediction (MTP) SFT / pretraining objective.

    Accepts:
    * An :class:`~megatrain.models.MTPOutput` (either ``is_hidden=True`` for
      memory-efficient fused ``F.linear_cross_entropy`` sharing ``head_weight``,
      or ``is_hidden=False`` with pre-projected logits),
    * A ``(main_tensor, mtp_hidden_or_logits)`` 2-tuple, or
    * A plain ``main_tensor`` accompanied by ``mtp_hidden=...`` or ``mtp_logits=...``.

    For each prediction depth ``k = 1..K``, both ``input_ids`` and ``loss_mask``
    are strictly shifted by ``1 + k`` positions (and gated by ``attention_mask``
    across the full ``[t, ..., t + 1 + k]`` causal window), ensuring prompt
    tokens (``loss_mask == 0``), padding, and boundary positions never leak
    into MTP loss or corrupt gradients.
    """
    is_hidden = False
    if hasattr(model_output, "main") and hasattr(model_output, "mtp_hidden"):
        main_tensor = model_output.main
        is_hidden = bool(getattr(model_output, "is_hidden", False))
        if mtp_hidden is None:
            mtp_hidden = model_output.mtp_hidden
        if mtp_logits is None:
            mtp_logits = getattr(model_output, "mtp_logits", None)
    elif isinstance(model_output, tuple) and len(model_output) == 2:
        main_tensor, second = model_output
        seq = _normalize_mtp_sequence(second)
        if head_weight is not None and seq and seq[0].shape[-1] == head_weight.shape[1]:
            is_hidden = main_tensor.shape[-1] == head_weight.shape[1]
            if mtp_hidden is None:
                mtp_hidden = seq
        else:
            if mtp_logits is None:
                mtp_logits = seq
    else:
        main_tensor = model_output
        if head_weight is not None and int(main_tensor.shape[-1]) == int(head_weight.shape[1]):
            is_hidden = True

    if is_hidden:
        if head_weight is None:
            raise ValueError("mtp_sft_loss with main hidden states requires head_weight")
        main_loss, main_diag = sft_loss_with_head(
            main_tensor,
            batch,
            head_weight,
            head_bias=head_bias,
            teacher_logprobs=teacher_logprobs,
            distill_coef=distill_coef,
            kl_type=kl_type,
            label_smoothing=label_smoothing,
        )
    else:
        main_loss, main_diag = sft_loss(
            main_tensor,
            batch,
            teacher_logprobs=teacher_logprobs,
            distill_coef=distill_coef,
            kl_type=kl_type,
            label_smoothing=label_smoothing,
        )

    return _add_mtp_loss_terms(
        main_loss,
        main_diag,
        batch,
        head_weight=head_weight,
        head_bias=head_bias,
        mtp_hidden=mtp_hidden,
        mtp_logits=mtp_logits,
        mtp_loss_coef=mtp_loss_coef,
        label_smoothing=label_smoothing,
    )
