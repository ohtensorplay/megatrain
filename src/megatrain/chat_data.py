# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""SSOT chat-template & preference/KTO data bridge for megaTrain.

Imports only pure :mod:`megainfer.contracts.chat` (zero serving-runtime or
``transformers`` imports), keeping train/infer tokenization and assistant-only
``loss_mask`` locked by SHA-256 ``template_digest``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from megainfer.contracts.chat import (
    CHAT_TEMPLATE_DIGEST_DOMAIN,
    ChatContractError,
    ChatTemplateEngine,
    ChatTemplateSpec,
    EncodedChat,
    RenderedChat,
    alpaca_to_messages,
    chat_template_manifest_payload,
    iter_chat_jsonl,
    normalize_chat_record,
    sharegpt_to_messages,
    verify_chat_template_manifest,
)

from .batch import TrainBatch, TrainSample, collate


@dataclasses.dataclass(frozen=True, slots=True)
class PreferenceSample:
    """One paired chosen/rejected sample for DPO / ORPO / SimPO."""

    chosen: TrainSample
    rejected: TrainSample


@dataclasses.dataclass(frozen=True, slots=True)
class PreferenceBatch:
    """Paired collated batches for preference alignment."""

    chosen: TrainBatch
    rejected: TrainBatch

    @property
    def size(self) -> int:
        return self.chosen.size


@dataclasses.dataclass(frozen=True, slots=True)
class KTOSample:
    """One unpaired binary-feedback sample for Kahneman-Tversky Optimization."""

    sample: TrainSample
    desirable: bool


def encode_chat_sample(
    record_or_messages: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    engine: ChatTemplateEngine,
    *,
    tools: Sequence[Mapping[str, Any]] | None = None,
    template_kwargs: Mapping[str, Any] | None = None,
    max_length: int | None = None,
) -> TrainSample:
    """Encode messages (or an Alpaca/ShareGPT/OpenAI record) into a :class:`TrainSample`."""

    messages = (
        normalize_chat_record(record_or_messages)
        if isinstance(record_or_messages, Mapping)
        else list(record_or_messages)
    )
    encoded = engine.encode(
        messages,
        add_generation_prompt=False,
        tools=tools,
        template_kwargs=template_kwargs,
        max_length=max_length,
    )
    return TrainSample(token_ids=encoded.token_ids, loss_mask=encoded.loss_mask)


def load_chat_samples(
    path: str | Path,
    engine: ChatTemplateEngine,
    *,
    template_kwargs: Mapping[str, Any] | None = None,
    max_length: int | None = None,
    limit: int | None = None,
) -> list[TrainSample]:
    """Load a JSONL chat dataset (OpenAI / ShareGPT / Alpaca) into ``TrainSample``s."""

    samples: list[TrainSample] = []
    for record in iter_chat_jsonl(path):
        tools = record.get("tools")
        sample = encode_chat_sample(
            record,
            engine,
            tools=tools if isinstance(tools, Sequence) else None,
            template_kwargs=template_kwargs,
            max_length=max_length,
        )
        if sum(sample.loss_mask or ()) == 0:
            continue
        samples.append(sample)
        if limit is not None and len(samples) >= limit:
            break
    return samples


def encode_preference_sample(
    record: Mapping[str, Any],
    engine: ChatTemplateEngine,
    *,
    template_kwargs: Mapping[str, Any] | None = None,
    max_length: int | None = None,
) -> PreferenceSample:
    """Encode a preference record into paired ``chosen`` / ``rejected`` ``TrainSample``s.

    Accepts either:
    - ``{"prompt": str | list[msg], "chosen": str | msg, "rejected": str | msg}``
    - ``{"chosen": list[msg], "rejected": list[msg]}``
    """

    def _to_messages(side: Any, prompt: Any) -> list[dict[str, Any]]:
        if isinstance(side, Sequence) and not isinstance(side, (str, bytes)):
            return [dict(m) for m in side]
        base: list[dict[str, Any]] = []
        if isinstance(prompt, str):
            base.append({"role": "user", "content": prompt})
        elif isinstance(prompt, Sequence):
            base.extend(dict(m) for m in prompt)
        if isinstance(side, Mapping):
            base.append(dict(side))
        else:
            base.append({"role": "assistant", "content": str(side)})
        return base

    prompt = record.get("prompt", record.get("messages"))
    chosen_msgs = _to_messages(record["chosen"], prompt)
    rejected_msgs = _to_messages(record["rejected"], prompt)
    chosen = encode_chat_sample(
        chosen_msgs, engine, template_kwargs=template_kwargs, max_length=max_length
    )
    rejected = encode_chat_sample(
        rejected_msgs, engine, template_kwargs=template_kwargs, max_length=max_length
    )
    return PreferenceSample(chosen=chosen, rejected=rejected)


def collate_preferences(samples: Sequence[PreferenceSample]) -> PreferenceBatch:
    """Collate paired preference samples into aligned ``chosen`` and ``rejected`` batches."""

    if not samples:
        raise ValueError("cannot collate empty preference samples")
    return PreferenceBatch(
        chosen=collate([s.chosen for s in samples]),
        rejected=collate([s.rejected for s in samples]),
    )


def collate_preferences_paired(samples: Sequence[PreferenceSample]) -> TrainBatch:
    """Collate ``[chosen_0..B-1, rejected_0..B-1]`` into ONE right-padded ``TrainBatch``.

    Running chosen and rejected together in a single ``2 * B`` forward/backward
    halves weight-streaming HBM reads and preserves exact per-sequence ``loss_mask``
    parity under causal attention and GatedDeltaNet.
    """
    if not samples:
        raise ValueError("cannot collate empty preference samples")
    combined = [s.chosen for s in samples] + [s.rejected for s in samples]
    return collate(combined)


def concat_preference_batch(batch: PreferenceBatch) -> TrainBatch:
    """Concatenate an existing :class:`PreferenceBatch` into a single ``2 * B`` ``TrainBatch``."""
    max_len = max(batch.chosen.max_len, batch.rejected.max_len)

    def _pad_rows(
        tb: TrainBatch,
    ) -> tuple[list[list[int]], list[list[int]], list[list[int]], list[list[int]]]:
        pad = max_len - tb.max_len
        if pad == 0:
            return (
                [list(r) for r in tb.input_ids],
                [list(r) for r in tb.attention_mask],
                [list(r) for r in tb.loss_mask],
                [list(r) for r in tb.position_ids],
            )
        zeros = [0] * pad
        return (
            [list(r) + zeros for r in tb.input_ids],
            [list(r) + zeros for r in tb.attention_mask],
            [list(r) + zeros for r in tb.loss_mask],
            [list(r) + zeros for r in tb.position_ids],
        )

    c_ids, c_attn, c_loss, c_pos = _pad_rows(batch.chosen)
    r_ids, r_attn, r_loss, r_pos = _pad_rows(batch.rejected)
    c_off = batch.chosen.cu_seqlens[-1]
    cu_seqlens = list(batch.chosen.cu_seqlens) + [c_off + n for n in batch.rejected.cu_seqlens[1:]]
    return TrainBatch(
        input_ids=c_ids + r_ids,
        attention_mask=c_attn + r_attn,
        loss_mask=c_loss + r_loss,
        position_ids=c_pos + r_pos,
        cu_seqlens=cu_seqlens,
        max_len=max_len,
    )


def verify_inference_token_parity(
    messages: Sequence[Mapping[str, Any]],
    engine: ChatTemplateEngine,
    *,
    infer_render_fn: Any,
    tools: Sequence[Mapping[str, Any]] | None = None,
    template_kwargs: Mapping[str, Any] | None = None,
) -> None:
    """Verify training prompt rendering matches serving ``ModelTokenizer.render_chat``.

    Drops the final assistant turn, renders with ``add_generation_prompt=True``
    through ``engine``, and asserts exact string parity with ``infer_render_fn``.
    """

    prompt_messages = list(messages)
    if prompt_messages and prompt_messages[-1].get("role") == "assistant":
        prompt_messages = prompt_messages[:-1]
    train_prompt = engine.render(
        prompt_messages,
        add_generation_prompt=True,
        tools=tools,
        template_kwargs=template_kwargs,
    ).text
    infer_prompt = infer_render_fn(prompt_messages)
    if train_prompt != infer_prompt:
        raise ChatContractError(
            "train/infer prompt rendering mismatch:\n"
            f"  train={train_prompt!r}\n  infer={infer_prompt!r}"
        )


__all__ = [
    "CHAT_TEMPLATE_DIGEST_DOMAIN",
    "ChatContractError",
    "ChatTemplateEngine",
    "ChatTemplateSpec",
    "EncodedChat",
    "KTOSample",
    "PreferenceBatch",
    "PreferenceSample",
    "RenderedChat",
    "alpaca_to_messages",
    "chat_template_manifest_payload",
    "collate_preferences",
    "collate_preferences_paired",
    "concat_preference_batch",
    "encode_chat_sample",
    "encode_preference_sample",
    "iter_chat_jsonl",
    "load_chat_samples",
    "normalize_chat_record",
    "sharegpt_to_messages",
    "verify_chat_template_manifest",
    "verify_inference_token_parity",
]
