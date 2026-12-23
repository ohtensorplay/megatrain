# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Embodied AI data contracts & multi-embodiment collator for megaTrain.

Keeps ``megaTrain`` decoupled from third-party robotics packages:
* :class:`EmbodiedSample` represents one time-aligned observation + proprio +
  action chunk window (with optional latency jitter for Real-Time Chunking).
* :func:`compute_embodiment_norm_stats` derives canonical
  :class:`~megainfer.contracts.embodied.EmbodimentNormStats` directly from raw
  episode samples so training and deployment lock the exact same digest.
* :func:`collate_embodied` pads heterogeneous embodiments to
  ``(max_state_dim, max_action_dim)``, constructs exact ``action_mask`` tensors,
  and applies optional normalization.
* :func:`load_embodied_jsonl` reads standard JSONL episode shards with zero
  extra dependencies; :func:`load_lerobot_parquet` reads LeRobot-format Parquet
  tables when ``pyarrow`` is installed (no ``lerobot`` import required).
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import tensorplay as tp
from megainfer.contracts.embodied import EmbodimentNormStats


@dataclasses.dataclass(frozen=True, slots=True)
class EmbodiedSample:
    """One multi-embodiment supervised / co-training example."""

    proprio: Sequence[float]
    actions: Sequence[Sequence[float]]  # [chunk_horizon, action_dim]
    embodiment_id: str = "default"
    embodiment_idx: int = 0
    obs_ts_ns: int = 0
    text_context: Sequence[Sequence[float]] | None = None  # [N_ctx, prefix_cond_dim]
    pixel_values: Any = None  # optional [C, H, W] or [N_patches, P] Tensor / nested list
    delay_steps: int = 0  # simulated inference delay for RTC robustness
    source: str = "demo"  # "demo" | "policy" | "human"
    weight: float = 1.0


@dataclasses.dataclass(slots=True)
class ActionChunkBatch:
    """Collated, padded multi-embodiment batch ready for ``UniversalVLAModel``."""

    proprio: tp.Tensor  # [B, max_state_dim]
    actions: tp.Tensor  # [B, H, max_action_dim]
    action_mask: tp.Tensor  # [B, H, max_action_dim]
    embodiment_idx: tp.Tensor  # [B]
    text_context: tp.Tensor | None = None  # [B, N_ctx, prefix_cond_dim]
    pixel_values: tp.Tensor | None = None  # [B, ...]
    weights: tp.Tensor | None = None  # [B]
    embodiment_ids: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def compute_embodiment_norm_stats(
    samples: Sequence[EmbodiedSample],
    *,
    embodiment_id: str,
    mode: str = "mean_std",
    eps: float = 1e-6,
) -> EmbodimentNormStats:
    """Compute canonical :class:`EmbodimentNormStats` for one embodiment."""

    matched = [s for s in samples if s.embodiment_id == embodiment_id]
    if not matched:
        raise ValueError(f"no samples found for embodiment_id={embodiment_id!r}")

    action_dim = len(matched[0].actions[0])
    state_dim = len(matched[0].proprio)
    action_cols: list[list[float]] = [[] for _ in range(action_dim)]
    state_cols: list[list[float]] = [[] for _ in range(state_dim)]

    for sample in matched:
        if len(sample.proprio) != state_dim:
            raise ValueError("inconsistent proprio dimensions within embodiment")
        for i, v in enumerate(sample.proprio):
            state_cols[i].append(float(v))
        for step in sample.actions:
            if len(step) != action_dim:
                raise ValueError("inconsistent action dimensions within embodiment")
            for j, v in enumerate(step):
                action_cols[j].append(float(v))

    if mode == "mean_std":

        def _mean_std(cols: list[list[float]]) -> tuple[tuple[float, ...], tuple[float, ...]]:
            means: list[float] = []
            stds: list[float] = []
            for col in cols:
                n = len(col)
                mu = sum(col) / n
                var = sum((x - mu) ** 2 for x in col) / n
                means.append(mu)
                stds.append(math.sqrt(var))
            return tuple(means), tuple(stds)

        a_mean, a_std = _mean_std(action_cols)
        s_mean, s_std = _mean_std(state_cols)
        stats = EmbodimentNormStats(
            embodiment_id=embodiment_id,
            mode="mean_std",
            action_mean=a_mean,
            action_std=a_std,
            state_mean=s_mean,
            state_std=s_std,
            eps=eps,
        )
    elif mode == "quantile":
        a_q01 = tuple(_quantile(sorted(c), 0.01) for c in action_cols)
        a_q99 = tuple(_quantile(sorted(c), 0.99) for c in action_cols)
        s_q01 = tuple(_quantile(sorted(c), 0.01) for c in state_cols)
        s_q99 = tuple(_quantile(sorted(c), 0.99) for c in state_cols)
        stats = EmbodimentNormStats(
            embodiment_id=embodiment_id,
            mode="quantile",
            action_q01=a_q01,
            action_q99=a_q99,
            state_q01=s_q01,
            state_q99=s_q99,
            eps=eps,
        )
    else:
        raise ValueError(f"unsupported norm mode: {mode!r}")

    stats.validate()
    return stats


def _shift_for_delay(rows: list[list[float]], delay_steps: int) -> list[list[float]]:
    """Shift an action chunk forward by ``delay_steps`` (clamping tail) for RTC augmentation."""
    if delay_steps <= 0 or not rows:
        return rows
    horizon = len(rows)
    shift = min(int(delay_steps), horizon - 1)
    return rows[shift:] + [rows[-1]] * shift


def collate_embodied(
    samples: Sequence[EmbodiedSample],
    *,
    max_action_dim: int,
    max_state_dim: int,
    chunk_horizon: int,
    norm_stats: Mapping[str, EmbodimentNormStats] | EmbodimentNormStats | None = None,
    device: Any = "cpu",
    dtype: Any = tp.float32,
) -> ActionChunkBatch:
    """Collate heterogeneous :class:`EmbodiedSample` rows into one padded batch."""

    if not samples:
        raise ValueError("collate_embodied requires at least one sample")

    stats_map: dict[str, EmbodimentNormStats] = {}
    if isinstance(norm_stats, EmbodimentNormStats):
        stats_map[norm_stats.embodiment_id] = norm_stats
    elif norm_stats is not None:
        stats_map = {str(k): v for k, v in norm_stats.items()}

    proprio_rows: list[list[float]] = []
    action_rows: list[list[list[float]]] = []
    mask_rows: list[list[list[float]]] = []
    emb_indices: list[int] = []
    weights: list[float] = []
    text_list: list[tp.Tensor] = []
    pixel_list: list[tp.Tensor] = []

    for s in samples:
        st = stats_map.get(s.embodiment_id)
        raw_p = [float(v) for v in s.proprio]
        if len(raw_p) > max_state_dim:
            raise ValueError(f"proprio dim {len(raw_p)} exceeds max_state_dim {max_state_dim}")
        if st is not None and st.state_dim > 0:
            raw_p = list(st.normalize_state(raw_p))
        proprio_rows.append(raw_p + [0.0] * (max_state_dim - len(raw_p)))

        if len(s.actions) < chunk_horizon:
            raise ValueError(
                f"sample action horizon {len(s.actions)} < chunk_horizon {chunk_horizon}"
            )
        chunk = [[float(v) for v in row] for row in s.actions[:chunk_horizon]]
        chunk = _shift_for_delay(chunk, s.delay_steps)
        padded_chunk: list[list[float]] = []
        padded_mask: list[list[float]] = []
        for row in chunk:
            d = len(row)
            if d > max_action_dim:
                raise ValueError(f"action dim {d} exceeds max_action_dim {max_action_dim}")
            if st is not None:
                row = list(st.normalize_action(row))
            padded_chunk.append(row + [0.0] * (max_action_dim - d))
            padded_mask.append([1.0] * d + [0.0] * (max_action_dim - d))

        action_rows.append(padded_chunk)
        mask_rows.append(padded_mask)
        emb_indices.append(int(s.embodiment_idx))
        weights.append(float(s.weight))

        if s.text_context is not None:
            t_ctx = (
                s.text_context
                if isinstance(s.text_context, tp.Tensor)
                else tp.tensor(s.text_context, dtype=dtype, device=device)
            )
            text_list.append(t_ctx.to(device=device, dtype=dtype))
        if s.pixel_values is not None:
            pv = (
                s.pixel_values
                if isinstance(s.pixel_values, tp.Tensor)
                else tp.tensor(s.pixel_values, dtype=dtype, device=device)
            )
            pixel_list.append(pv.to(device=device, dtype=dtype))

    text_batch: tp.Tensor | None = None
    if text_list:
        if len(text_list) != len(samples):
            raise ValueError("either all samples or none must provide text_context")
        text_batch = tp.stack(text_list, dim=0)

    pixel_batch: tp.Tensor | None = None
    if pixel_list:
        if len(pixel_list) != len(samples):
            raise ValueError("either all samples or none must provide pixel_values")
        pixel_batch = tp.stack(pixel_list, dim=0)

    return ActionChunkBatch(
        proprio=tp.tensor(proprio_rows, dtype=dtype, device=device),
        actions=tp.tensor(action_rows, dtype=dtype, device=device),
        action_mask=tp.tensor(mask_rows, dtype=tp.float32, device=device),
        embodiment_idx=tp.tensor(emb_indices, dtype=tp.int64, device=device),
        text_context=text_batch,
        pixel_values=pixel_batch,
        weights=tp.tensor(weights, dtype=tp.float32, device=device),
        embodiment_ids=tuple(s.embodiment_id for s in samples),
        sources=tuple(s.source for s in samples),
    )


def load_embodied_jsonl(path: str | Path) -> list[EmbodiedSample]:
    """Load :class:`EmbodiedSample` rows from a JSONL file (zero extra deps)."""
    samples: list[EmbodiedSample] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if not text:
                continue
            row = json.loads(text)
            samples.append(
                EmbodiedSample(
                    proprio=row["proprio"],
                    actions=row["actions"],
                    embodiment_id=str(row.get("embodiment_id", "default")),
                    embodiment_idx=int(row.get("embodiment_idx", 0)),
                    obs_ts_ns=int(row.get("obs_ts_ns", 0)),
                    text_context=row.get("text_context"),
                    pixel_values=row.get("pixel_values"),
                    delay_steps=int(row.get("delay_steps", 0)),
                    source=str(row.get("source", "demo")),
                    weight=float(row.get("weight", 1.0)),
                )
            )
    return samples


def load_lerobot_parquet(
    path: str | Path,
    *,
    chunk_horizon: int,
    embodiment_id: str = "default",
    embodiment_idx: int = 0,
    state_column: str = "observation.state",
    action_column: str = "action",
    episode_column: str = "episode_index",
) -> list[EmbodiedSample]:
    """Read LeRobot-style Parquet episode tables into windowed :class:`EmbodiedSample` rows.

    Uses ``pyarrow.parquet`` lazily when available and never imports ``lerobot``.
    """
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("load_lerobot_parquet requires optional dependency 'pyarrow'") from exc

    table = pq.read_table(str(path), columns=[state_column, action_column, episode_column])
    states = table.column(state_column).to_pylist()
    actions = table.column(action_column).to_pylist()
    episodes = table.column(episode_column).to_pylist()

    by_ep: dict[int, list[tuple[list[float], list[float]]]] = {}
    for ep, st, act in zip(episodes, states, actions, strict=True):
        by_ep.setdefault(int(ep), []).append(([float(v) for v in st], [float(v) for v in act]))

    out: list[EmbodiedSample] = []
    for rows in by_ep.values():
        n = len(rows)
        for i in range(n):
            chunk = [rows[min(i + k, n - 1)][1] for k in range(chunk_horizon)]
            out.append(
                EmbodiedSample(
                    proprio=rows[i][0],
                    actions=chunk,
                    embodiment_id=embodiment_id,
                    embodiment_idx=embodiment_idx,
                )
            )
    return out


__all__ = [
    "ActionChunkBatch",
    "EmbodiedSample",
    "collate_embodied",
    "compute_embodiment_norm_stats",
    "load_embodied_jsonl",
    "load_lerobot_parquet",
]
