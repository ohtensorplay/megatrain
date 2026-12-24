# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Continuous physical field & unstructured geometry data pipeline for megaTrain.

Keeps ``megaTrain`` decoupled from third-party CAD/CFD/VTK packages:
* :class:`PhysicsFieldSample` represents one unstructured mesh, point cloud, or
  flattened structured grid example with coordinates, input channels, target
  physical fields, optional boundary mask, physics prompt, and time coordinate.
* :func:`compute_physics_norm_stats` derives canonical
  :class:`~megainfer.contracts.physics.PhysicsNormStats` directly from samples
  so training, RL, and serving lock the exact same SHA-256 digest.
* :func:`collate_physics_fields` pads variable-size meshes/point clouds to a
  common aligned point count, constructs exact ``point_mask`` tensors, and
  applies optional physical field normalization.
* :func:`load_physics_jsonl` reads standard JSONL geometry/field shards with
  zero external dependencies.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import tensorplay as tp
from megainfer.contracts.physics import PhysicsNormStats


@dataclasses.dataclass(frozen=True, slots=True)
class PhysicsFieldSample:
    """One unstructured mesh, point-cloud, or grid physics supervision sample."""

    coords: Sequence[Sequence[float]]  # [N_i, coord_dim]
    features: Sequence[Sequence[float]]  # [N_i, in_channels]
    target_fields: Sequence[Sequence[float]]  # [N_i, out_channels]
    domain_id: str = "default"
    boundary_mask: Sequence[float] | None = None  # optional [N_i] (1.0 boundary, 0.0 interior)
    physics_prompt: Sequence[float] | None = None  # optional [prompt_dim]
    t: float | None = None
    weight: float = 1.0


@dataclasses.dataclass(slots=True)
class PhysicsFieldBatch:
    """Collated variable-geometry batch ready for ``UniversalNeuralOperator``."""

    coords: tp.Tensor  # [B, N_max, coord_dim]
    features: tp.Tensor  # [B, N_max, in_channels]
    target_fields: tp.Tensor  # [B, N_max, out_channels]
    point_mask: tp.Tensor  # [B, N_max] (1.0 active, 0.0 pad)
    boundary_mask: tp.Tensor | None = None  # [B, N_max]
    physics_prompt: tp.Tensor | None = None  # [B, prompt_dim]
    t: tp.Tensor | None = None  # [B, 1]
    weights: tp.Tensor | None = None  # [B]
    domain_ids: tuple[str, ...] = ()
    point_counts: tuple[int, ...] = ()


def compute_physics_norm_stats(
    samples: Sequence[PhysicsFieldSample],
    *,
    domain_id: str,
    mode: str = "mean_std",
    eps: float = 1e-6,
) -> PhysicsNormStats:
    """Compute canonical :class:`PhysicsNormStats` for one physical domain."""
    matched = [s for s in samples if s.domain_id == domain_id]
    if not matched:
        raise ValueError(f"no samples found for domain_id={domain_id!r}")

    in_c = len(matched[0].features[0])
    out_c = len(matched[0].target_fields[0])
    in_cols: list[list[float]] = [[] for _ in range(in_c)]
    out_cols: list[list[float]] = [[] for _ in range(out_c)]

    for sample in matched:
        for row in sample.features:
            if len(row) != in_c:
                raise ValueError("inconsistent input channel count within domain")
            for i, v in enumerate(row):
                in_cols[i].append(float(v))
        for row in sample.target_fields:
            if len(row) != out_c:
                raise ValueError("inconsistent output channel count within domain")
            for j, v in enumerate(row):
                out_cols[j].append(float(v))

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

        in_mean, in_std = _mean_std(in_cols)
        out_mean, out_std = _mean_std(out_cols)
        stats = PhysicsNormStats(
            domain_id=domain_id,
            mode="mean_std",
            input_mean=in_mean,
            input_std=in_std,
            output_mean=out_mean,
            output_std=out_std,
            eps=eps,
        )
    elif mode == "min_max":
        stats = PhysicsNormStats(
            domain_id=domain_id,
            mode="min_max",
            input_min=tuple(min(c) for c in in_cols),
            input_max=tuple(max(c) for c in in_cols),
            output_min=tuple(min(c) for c in out_cols),
            output_max=tuple(max(c) for c in out_cols),
            eps=eps,
        )
    else:
        raise ValueError(f"unsupported norm mode: {mode!r}")

    stats.validate()
    return stats


def _resolve_stats(
    norm_stats: Mapping[str, PhysicsNormStats] | PhysicsNormStats | None,
    domain_id: str,
) -> PhysicsNormStats | None:
    if norm_stats is None:
        return None
    if isinstance(norm_stats, PhysicsNormStats):
        return norm_stats
    return norm_stats.get(domain_id)


def collate_physics_fields(
    samples: Sequence[PhysicsFieldSample],
    *,
    norm_stats: Mapping[str, PhysicsNormStats] | PhysicsNormStats | None = None,
    align_points: int = 1,
    dtype: Any = tp.float32,
) -> PhysicsFieldBatch:
    """Collate variable-size meshes/point clouds into aligned padded tensors."""
    if not samples:
        raise ValueError("collate_physics_fields requires at least one sample")
    if align_points < 1:
        raise ValueError("align_points must be >= 1")

    bsz = len(samples)
    coord_dim = len(samples[0].coords[0])
    in_c = len(samples[0].features[0])
    out_c = len(samples[0].target_fields[0])

    counts = tuple(len(s.coords) for s in samples)
    max_n = max(counts)
    if align_points > 1:
        max_n = ((max_n + align_points - 1) // align_points) * align_points

    coords_buf = [[[0.0] * coord_dim for _ in range(max_n)] for _ in range(bsz)]
    feats_buf = [[[0.0] * in_c for _ in range(max_n)] for _ in range(bsz)]
    targets_buf = [[[0.0] * out_c for _ in range(max_n)] for _ in range(bsz)]
    mask_buf = [[0.0] * max_n for _ in range(bsz)]

    has_boundary = any(s.boundary_mask is not None for s in samples)
    bmask_buf = [[0.0] * max_n for _ in range(bsz)] if has_boundary else None

    has_prompt = any(s.physics_prompt is not None for s in samples)
    prompt_dim = next((len(s.physics_prompt) for s in samples if s.physics_prompt is not None), 0)
    prompt_buf = [[0.0] * prompt_dim for _ in range(bsz)] if has_prompt else None

    has_time = any(s.t is not None for s in samples)
    time_buf = [[0.0] for _ in range(bsz)] if has_time else None

    weights_buf: list[float] = []
    domain_ids: list[str] = []

    for b_idx, sample in enumerate(samples):
        n_pts = len(sample.coords)
        if len(sample.features) != n_pts or len(sample.target_fields) != n_pts:
            raise ValueError("sample coords, features, and target_fields must share point count")
        st = _resolve_stats(norm_stats, sample.domain_id)
        for p in range(n_pts):
            coords_buf[b_idx][p] = [float(x) for x in sample.coords[p]]
            f_row = sample.features[p]
            t_row = sample.target_fields[p]
            feats_buf[b_idx][p] = (
                list(st.normalize_input(f_row)) if st is not None else [float(x) for x in f_row]
            )
            targets_buf[b_idx][p] = (
                list(st.normalize_output(t_row)) if st is not None else [float(x) for x in t_row]
            )
            mask_buf[b_idx][p] = 1.0
            if bmask_buf is not None and sample.boundary_mask is not None:
                bmask_buf[b_idx][p] = float(sample.boundary_mask[p])
        if prompt_buf is not None and sample.physics_prompt is not None:
            prompt_buf[b_idx] = [float(x) for x in sample.physics_prompt]
        if time_buf is not None and sample.t is not None:
            time_buf[b_idx] = [float(sample.t)]
        weights_buf.append(float(sample.weight))
        domain_ids.append(sample.domain_id)

    return PhysicsFieldBatch(
        coords=tp.tensor(coords_buf, dtype=dtype),
        features=tp.tensor(feats_buf, dtype=dtype),
        target_fields=tp.tensor(targets_buf, dtype=dtype),
        point_mask=tp.tensor(mask_buf, dtype=tp.float32),
        boundary_mask=tp.tensor(bmask_buf, dtype=tp.float32) if bmask_buf is not None else None,
        physics_prompt=tp.tensor(prompt_buf, dtype=dtype) if prompt_buf is not None else None,
        t=tp.tensor(time_buf, dtype=dtype) if time_buf is not None else None,
        weights=tp.tensor(weights_buf, dtype=tp.float32),
        domain_ids=tuple(domain_ids),
        point_counts=counts,
    )


def load_physics_jsonl(path: str | Path) -> list[PhysicsFieldSample]:
    """Read continuous-field training samples from a JSONL file."""
    samples: list[PhysicsFieldSample] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if not text:
                continue
            row = json.loads(text)
            samples.append(
                PhysicsFieldSample(
                    coords=row["coords"],
                    features=row["features"],
                    target_fields=row["target_fields"],
                    domain_id=str(row.get("domain_id", "default")),
                    boundary_mask=row.get("boundary_mask"),
                    physics_prompt=row.get("physics_prompt"),
                    t=None if row.get("t") is None else float(row["t"]),
                    weight=float(row.get("weight", 1.0)),
                )
            )
    return samples


__all__ = [
    "PhysicsFieldBatch",
    "PhysicsFieldSample",
    "collate_physics_fields",
    "compute_physics_norm_stats",
    "load_physics_jsonl",
]
