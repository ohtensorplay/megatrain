# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Interleaved multimodal Computer-Use Agent (CUA 2.0) data & collator for megaTrain.

Keeps ``megaTrain`` strictly decoupled from desktop/browser automation packages:
* :class:`CUATurn` & :class:`CUAEpisodeSample` model both single-turn GUI
  grounding examples and long-horizon multi-turn desktop/browser episodes with
  interleaved visual placeholder spans.
* :func:`collate_cua_episodes` constructs exact assistant-only ``loss_mask``
  (zeroing prompt, text/AXTree observations, and every visual token), builds
  ``modality_mask`` (1 = visual token, 0 = text token), enforces a sliding
  visual-history budget (``max_active_frames``, ``pin_initial_frame``), and
  constructs per-token ``coord_weight_mask`` to sharpen click/box precision.
* :func:`jitter_screen_geometry` produces resolution-jittered screen geometries
  whose normalized coordinates remain invariant.
* :func:`load_cua_jsonl` loads standard JSONL trajectory shards with zero extra
  dependencies.
"""

from __future__ import annotations

import dataclasses
import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import tensorplay as tp
from megainfer.contracts.cua import CoordinateSpaceSpec, ScreenGeometry


@dataclasses.dataclass(frozen=True, slots=True)
class CUAVisualAttachment:
    """Metadata locating one interleaved visual observation inside a flattened episode."""

    turn: int
    insert_at: int
    num_tokens: int
    grid_hw: tuple[int, int]
    content_hash: str
    media_handle: int | None = None
    evicted: bool = False


@dataclasses.dataclass(frozen=True, slots=True)
class CUATurn:
    """One environment-observation -> assistant-action turn inside a CUA episode."""

    turn_id: int
    assistant_tokens: Sequence[int]
    observation_tokens: Sequence[int] = ()
    visual_tokens: Sequence[int] = ()
    grid_hw: tuple[int, int] | None = None
    content_hash: str = ""
    media_handle: int | None = None
    coord_token_offsets: Sequence[int] = ()
    action_kind: str = ""
    screen_unchanged: bool = False


@dataclasses.dataclass(frozen=True, slots=True)
class CUAEpisodeSample:
    """One supervised CUA grounding / multi-turn episode training sample."""

    prompt_tokens: Sequence[int]
    turns: Sequence[CUATurn]
    coord_spec: CoordinateSpaceSpec = dataclasses.field(default_factory=CoordinateSpaceSpec)
    source: str = "demo"  # "grounding" | "demo" | "synthetic_rlvr" | "bbon"
    weight: float = 1.0


@dataclasses.dataclass(slots=True)
class CUABatch:
    """Collated interleaved multimodal CUA batch ready for ``GenericCUAForTraining``."""

    input_ids: tp.Tensor  # [B, T] int64
    attention_mask: tp.Tensor  # [B, T] int64
    loss_mask: tp.Tensor  # [B, T] float32 (1 only on trainable assistant tokens)
    modality_mask: tp.Tensor  # [B, T] int64 (1 on active visual tokens, 0 otherwise)
    coord_weight_mask: tp.Tensor  # [B, T] float32 (upweights coordinate tokens)
    cu_seqlens: list[int]
    attachments: list[list[CUAVisualAttachment]]
    sources: tuple[str, ...]
    weights: tp.Tensor  # [B] float32

    @property
    def size(self) -> int:
        return int(self.input_ids.shape[0])


def jitter_screen_geometry(
    base: ScreenGeometry,
    *,
    scale_range: tuple[float, float] = (0.75, 1.25),
    rng: random.Random | None = None,
) -> ScreenGeometry:
    """Sample a resolution-jittered :class:`ScreenGeometry` aligned to ``smart_resize_factor``."""
    base.validate()
    lo, hi = scale_range
    if lo <= 0.0 or hi < lo:
        raise ValueError(f"invalid scale_range: {scale_range!r}")
    gen = rng if rng is not None else random.Random()
    factor = base.smart_resize_factor
    scale_w = gen.uniform(lo, hi)
    scale_h = gen.uniform(lo, hi)
    new_w = max(factor * 4, int(round((base.width * scale_w) / factor)) * factor)
    new_h = max(factor * 4, int(round((base.height * scale_h) / factor)) * factor)
    jittered = ScreenGeometry(
        width=new_w,
        height=new_h,
        scale_factor=base.scale_factor,
        smart_resize_factor=factor,
        min_pixels=base.min_pixels,
        max_pixels=base.max_pixels,
    )
    jittered.validate()
    return jittered


def _apply_sliding_visual_budget(
    turns: Sequence[CUATurn],
    *,
    max_active_frames: int | None,
    pin_initial_frame: bool,
) -> set[int]:
    """Return turn indices whose visual tokens should be marked evicted."""
    visual_indices = [i for i, t in enumerate(turns) if len(t.visual_tokens) > 0]
    if max_active_frames is None or len(visual_indices) <= max_active_frames:
        return set()
    pinned = {visual_indices[0]} if (pin_initial_frame and visual_indices) else set()
    evictable = [i for i in visual_indices if i not in pinned]
    need_evict = len(visual_indices) - max_active_frames
    return set(evictable[: max(0, need_evict)])


def collate_cua_episodes(
    samples: Sequence[CUAEpisodeSample],
    *,
    max_active_frames: int | None = None,
    pin_initial_frame: bool = True,
    coord_token_weight: float = 1.0,
    pad_token_id: int = 0,
    device: Any = "cpu",
) -> CUABatch:
    """Collate interleaved CUA episodes into padded tensors with strict visual/assistant masks."""
    if not samples:
        raise ValueError("collate_cua_episodes requires at least one sample")
    if coord_token_weight <= 0.0:
        raise ValueError("coord_token_weight must be positive")
    if max_active_frames is not None and max_active_frames <= 0:
        raise ValueError("max_active_frames must be positive")

    seq_ids: list[list[int]] = []
    seq_loss: list[list[float]] = []
    seq_mod: list[list[int]] = []
    seq_coord_w: list[list[float]] = []
    all_attachments: list[list[CUAVisualAttachment]] = []
    sources: list[str] = []
    weights: list[float] = []

    for sample in samples:
        sample.coord_spec.validate()
        if not sample.prompt_tokens:
            raise ValueError("CUAEpisodeSample requires non-empty prompt_tokens")
        if not sample.turns:
            raise ValueError("CUAEpisodeSample requires at least one turn")

        evicted_set = _apply_sliding_visual_budget(
            sample.turns,
            max_active_frames=max_active_frames,
            pin_initial_frame=pin_initial_frame,
        )

        ids = [int(t) for t in sample.prompt_tokens]
        loss_m = [0.0] * len(ids)
        mod_m = [0] * len(ids)
        coord_m = [1.0] * len(ids)
        attachments: list[CUAVisualAttachment] = []

        for idx, turn in enumerate(sample.turns):
            vis = [int(t) for t in turn.visual_tokens]
            if vis:
                is_evicted = idx in evicted_set
                insert_at = len(ids)
                grid_hw = turn.grid_hw or sample.coord_spec.screen.patch_grid_hw()
                attachments.append(
                    CUAVisualAttachment(
                        turn=int(turn.turn_id),
                        insert_at=insert_at,
                        num_tokens=len(vis),
                        grid_hw=(int(grid_hw[0]), int(grid_hw[1])),
                        content_hash=turn.content_hash or f"turn-{turn.turn_id}",
                        media_handle=turn.media_handle,
                        evicted=is_evicted,
                    )
                )
                if not is_evicted:
                    ids.extend(vis)
                    loss_m.extend([0.0] * len(vis))
                    mod_m.extend([1] * len(vis))
                    coord_m.extend([1.0] * len(vis))

            obs = [int(t) for t in turn.observation_tokens]
            if obs:
                ids.extend(obs)
                loss_m.extend([0.0] * len(obs))
                mod_m.extend([0] * len(obs))
                coord_m.extend([1.0] * len(obs))

            asst = [int(t) for t in turn.assistant_tokens]
            if not asst:
                raise ValueError(f"turn {turn.turn_id} has empty assistant_tokens")
            asst_start = len(ids)
            ids.extend(asst)
            loss_m.extend([1.0] * len(asst))
            mod_m.extend([0] * len(asst))
            coord_m.extend([1.0] * len(asst))
            for rel in turn.coord_token_offsets:
                pos = asst_start + int(rel)
                if asst_start <= pos < len(ids):
                    coord_m[pos] = float(coord_token_weight)

        seq_ids.append(ids)
        seq_loss.append(loss_m)
        seq_mod.append(mod_m)
        seq_coord_w.append(coord_m)
        all_attachments.append(attachments)
        sources.append(sample.source)
        weights.append(float(sample.weight))

    max_len = max(len(row) for row in seq_ids)
    cu_seqlens = [0]
    padded_ids: list[list[int]] = []
    padded_attn: list[list[int]] = []
    padded_loss: list[list[float]] = []
    padded_mod: list[list[int]] = []
    padded_cw: list[list[float]] = []

    for ids, lm, mm, cw in zip(seq_ids, seq_loss, seq_mod, seq_coord_w, strict=True):
        pad = max_len - len(ids)
        padded_ids.append(ids + [int(pad_token_id)] * pad)
        padded_attn.append([1] * len(ids) + [0] * pad)
        padded_loss.append(lm + [0.0] * pad)
        padded_mod.append(mm + [0] * pad)
        padded_cw.append(cw + [0.0] * pad)
        cu_seqlens.append(cu_seqlens[-1] + len(ids))

    return CUABatch(
        input_ids=tp.tensor(padded_ids, dtype=tp.int64, device=device),
        attention_mask=tp.tensor(padded_attn, dtype=tp.int64, device=device),
        loss_mask=tp.tensor(padded_loss, dtype=tp.float32, device=device),
        modality_mask=tp.tensor(padded_mod, dtype=tp.int64, device=device),
        coord_weight_mask=tp.tensor(padded_cw, dtype=tp.float32, device=device),
        cu_seqlens=cu_seqlens,
        attachments=all_attachments,
        sources=tuple(sources),
        weights=tp.tensor(weights, dtype=tp.float32, device=device),
    )


def load_cua_jsonl(path: str | Path) -> list[CUAEpisodeSample]:
    """Load zero-dependency JSONL CUA grounding or multi-turn episode shards."""
    episodes: list[CUAEpisodeSample] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if not text:
                continue
            raw = json.loads(text)
            coord_spec = (
                CoordinateSpaceSpec.from_dict(raw["coord_spec"])
                if "coord_spec" in raw
                else CoordinateSpaceSpec()
            )
            turns: list[CUATurn] = []
            for idx, item in enumerate(raw["turns"]):
                ghw = item.get("grid_hw")
                turns.append(
                    CUATurn(
                        turn_id=int(item.get("turn_id", idx)),
                        assistant_tokens=tuple(int(t) for t in item["assistant_tokens"]),
                        observation_tokens=tuple(
                            int(t) for t in item.get("observation_tokens", ())
                        ),
                        visual_tokens=tuple(int(t) for t in item.get("visual_tokens", ())),
                        grid_hw=None if ghw is None else (int(ghw[0]), int(ghw[1])),
                        content_hash=str(item.get("content_hash", "")),
                        media_handle=(
                            None if item.get("media_handle") is None else int(item["media_handle"])
                        ),
                        coord_token_offsets=tuple(
                            int(i) for i in item.get("coord_token_offsets", ())
                        ),
                        action_kind=str(item.get("action_kind", "")),
                        screen_unchanged=bool(item.get("screen_unchanged", False)),
                    )
                )
            episodes.append(
                CUAEpisodeSample(
                    prompt_tokens=tuple(int(t) for t in raw["prompt_tokens"]),
                    turns=tuple(turns),
                    coord_spec=coord_spec,
                    source=str(raw.get("source", "demo")),
                    weight=float(raw.get("weight", 1.0)),
                )
            )
    return episodes


__all__ = [
    "CUABatch",
    "CUAEpisodeSample",
    "CUATurn",
    "CUAVisualAttachment",
    "collate_cua_episodes",
    "jitter_screen_geometry",
    "load_cua_jsonl",
]
