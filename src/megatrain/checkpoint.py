# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Core ``tensorplay.distributed.checkpoint`` (DCP) and HF safetensors I/O for megaTrain.

Retires ad-hoc per-rank JSON + ``.mega`` checkpointing in favor of TensorPlay's
native distributed checkpointer (``tensorplay.distributed.checkpoint`` with
``MegaStorageWriter`` / ``FileSystemWriter``) while preserving:

* SHA-256 tamper-evident manifest verification + atomic ``LATEST`` pointer;
* bidirectional HuggingFace ``*.safetensors`` weight export and import;
* read compatibility with historical format-1 / format-2 checkpoints.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import tensorplay as tp
import tensorplay.distributed.checkpoint as dcp

MANIFEST = "manifest.json"
DCP_FORMAT_VERSION = 3


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dcp_state_files(dcp_dir: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    if not dcp_dir.is_dir():
        return digests
    for child in sorted(dcp_dir.rglob("*")):
        if child.is_file() and not child.name.startswith(".tmp_"):
            rel = child.relative_to(dcp_dir).as_posix()
            digests[rel] = sha256_file(child)
    return digests


def _normalize_storage(storage: str) -> str:
    mode = storage.strip().lower()
    if mode not in ("mega", "filesystem"):
        raise ValueError(f"unsupported DCP storage backend: {storage!r}")
    return mode


def _make_writer(dcp_dir: Path, storage: str):
    if storage == "mega":
        return dcp.MegaStorageWriter(str(dcp_dir))
    return dcp.FileSystemWriter(str(dcp_dir))


def _make_reader(dcp_dir: Path, storage: str):
    if storage == "mega":
        return dcp.MegaStorageReader(str(dcp_dir))
    return dcp.FileSystemReader(str(dcp_dir))


def _flatten_tensors_for_dcp(prefix: str, obj: Any, out: dict[str, Any]) -> Any:
    """Split a nested dict/list/tuple tree into flat tensor leaves + JSON skeleton."""
    if isinstance(obj, tp.Tensor):
        out[prefix] = obj
        return {"__dcp_tensor__": prefix}
    if isinstance(obj, dict):
        return {str(k): _flatten_tensors_for_dcp(f"{prefix}.{k}", v, out) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_flatten_tensors_for_dcp(f"{prefix}[{i}]", v, out) for i, v in enumerate(obj)]
    if isinstance(obj, tuple):
        return {
            "__tuple__": [
                _flatten_tensors_for_dcp(f"{prefix}[{i}]", v, out) for i, v in enumerate(obj)
            ]
        }
    return obj


def _unflatten_tensors_from_dcp(node: Any, flat: Mapping[str, Any]) -> Any:
    if isinstance(node, dict):
        if "__dcp_tensor__" in node and len(node) == 1:
            return flat[node["__dcp_tensor__"]]
        if "__tuple__" in node and len(node) == 1:
            return tuple(_unflatten_tensors_from_dcp(v, flat) for v in node["__tuple__"])
        return {k: _unflatten_tensors_from_dcp(v, flat) for k, v in node.items()}
    if isinstance(node, list):
        return [_unflatten_tensors_from_dcp(v, flat) for v in node]
    return node


def save_dcp_checkpoint(
    target: Path,
    *,
    model_state: Mapping[str, Any],
    optimizer_state: Mapping[str, Any],
    scheduler_state: Mapping[str, Any] | None = None,
    ema_state: Mapping[str, Any] | None = None,
    artifacts: Mapping[str, Any] | None = None,
    step: int = 0,
    rng: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
    fields: Mapping[str, Any] | None = None,
    parallel_strategy: str = "none",
    storage: str = "mega",
    rank: int = 0,
    world_size: int = 1,
    no_dist: bool | None = None,
) -> Path:
    """Atomically save a checkpoint through ``tensorplay.distributed.checkpoint``."""
    storage_kind = _normalize_storage(storage)
    use_no_dist = (world_size <= 1) if no_dist is None else bool(no_dist)

    root = target.parent
    root.mkdir(parents=True, exist_ok=True)
    # Single-process saves stage into a temp directory and atomically rename.
    # Multi-rank collective saves write into ``target`` and rank 0 publishes manifest + LATEST.
    stage_dir = root / f".{target.name}.dcp.tmp" if use_no_dist else target
    if use_no_dist and stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)
    dcp_dir = stage_dir / "dcp"
    dcp_dir.mkdir(parents=True, exist_ok=True)

    flat_tensors: dict[str, Any] = {}
    layouts: dict[str, Any] = {
        "model": _flatten_tensors_for_dcp("model", dict(model_state), flat_tensors),
        "optimizer": _flatten_tensors_for_dcp("optimizer", dict(optimizer_state), flat_tensors),
    }
    if scheduler_state is not None:
        layouts["scheduler"] = _flatten_tensors_for_dcp(
            "scheduler", dict(scheduler_state), flat_tensors
        )
    if ema_state is not None:
        layouts["ema"] = _flatten_tensors_for_dcp("ema", dict(ema_state), flat_tensors)

    artifact_layouts: dict[str, Any] = {}
    if artifacts:
        for name, art in artifacts.items():
            artifact_layouts[name] = _flatten_tensors_for_dcp(f"artifact.{name}", art, flat_tensors)

    writer = _make_writer(dcp_dir, storage_kind)
    dcp.save(flat_tensors, storage_writer=writer, no_dist=use_no_dist)

    if not use_no_dist and world_size > 1:
        try:
            import tensorplay.distributed as dist

            if dist.is_available() and dist.is_initialized():
                dist.barrier()
        except Exception:
            pass

    if rank == 0:
        dcp_digests = _dcp_state_files(dcp_dir)
        payload: dict[str, Any] = {
            "format": DCP_FORMAT_VERSION,
            "backend": "dcp",
            "storage": storage_kind,
            "step": int(step),
            "world_size": int(world_size),
            "parallel": parallel_strategy,
            "extra": dict(extra or {}),
            "rng": dict(rng or {}),
            "layouts": layouts,
            "artifact_layouts": artifact_layouts,
            "dcp_files": dcp_digests,
            # Keep ``files`` populated for downstream manifest inspectors.
            "files": {f"dcp/{rel}": digest for rel, digest in dcp_digests.items()},
        }
        if fields:
            payload.update(dict(fields))
        manifest_tmp = stage_dir / f".{MANIFEST}.tmp"
        manifest_tmp.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        os.replace(manifest_tmp, stage_dir / MANIFEST)

        if use_no_dist:
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
            os.replace(stage_dir, target)

        pointer = root / "LATEST"
        tmp_pointer = root / ".LATEST.tmp"
        tmp_pointer.write_text(target.name, encoding="utf-8")
        os.replace(tmp_pointer, pointer)

    return target


def load_dcp_checkpoint(
    root: Path,
    *,
    model_template: Mapping[str, Any],
    optimizer_template: Mapping[str, Any] | None = None,
    scheduler_template: Mapping[str, Any] | None = None,
    ema_template: Mapping[str, Any] | None = None,
    artifact_templates: Mapping[str, Any] | None = None,
    world_size: int = 1,
    no_dist: bool | None = None,
    verify_checksums: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify SHA-256 digests and load a format-3 DCP checkpoint."""
    payload = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    if payload.get("format") != DCP_FORMAT_VERSION:
        raise ValueError(f"expected DCP format {DCP_FORMAT_VERSION}, got {payload.get('format')}")

    dcp_dir = root / "dcp"
    if verify_checksums:
        for rel, expected in payload.get("dcp_files", {}).items():
            file_path = dcp_dir / rel
            if not file_path.is_file():
                raise ValueError(f"missing DCP checkpoint file: {rel}")
            actual = sha256_file(file_path)
            if actual != expected:
                raise ValueError(f"checksum mismatch for dcp/{rel}: {actual} != {expected}")

    storage_kind = _normalize_storage(str(payload.get("storage", "mega")))
    use_no_dist = (world_size <= 1) if no_dist is None else bool(no_dist)
    reader = _make_reader(dcp_dir, storage_kind)

    # Read metadata to allocate matching placeholder tensors for every saved key,
    # allowing resharding and optimizer state restoration without stale shapes.
    metadata = reader.read_metadata()
    state_dict: dict[str, Any] = {}
    template_flat: dict[str, Any] = {}
    _flatten_tensors_for_dcp("model", dict(model_template), template_flat)
    if optimizer_template is not None:
        _flatten_tensors_for_dcp("optimizer", dict(optimizer_template), template_flat)
    if scheduler_template is not None:
        _flatten_tensors_for_dcp("scheduler", dict(scheduler_template), template_flat)
    if ema_template is not None:
        _flatten_tensors_for_dcp("ema", dict(ema_template), template_flat)
    if artifact_templates:
        for name, art in artifact_templates.items():
            _flatten_tensors_for_dcp(f"artifact.{name}", art, template_flat)

    for key, item_meta in metadata.state_dict_metadata.items():
        if key in template_flat and isinstance(template_flat[key], tp.Tensor):
            state_dict[key] = tp.empty_like(template_flat[key].detach().to("cpu"))
        elif hasattr(item_meta, "size") and hasattr(item_meta, "properties"):
            state_dict[key] = tp.empty(
                tuple(int(d) for d in item_meta.size),
                dtype=item_meta.properties.dtype,
                device="cpu",
            )
        else:
            state_dict[key] = None

    dcp.load(state_dict, storage_reader=reader, no_dist=use_no_dist)

    layouts = payload["layouts"]
    restored: dict[str, Any] = {
        "model": _unflatten_tensors_from_dcp(layouts["model"], state_dict),
        "optimizer": _unflatten_tensors_from_dcp(layouts["optimizer"], state_dict),
    }
    if "scheduler" in layouts:
        restored["scheduler"] = _unflatten_tensors_from_dcp(layouts["scheduler"], state_dict)
    if "ema" in layouts:
        restored["ema"] = _unflatten_tensors_from_dcp(layouts["ema"], state_dict)

    restored_artifacts: dict[str, Any] = {}
    for name, art_layout in payload.get("artifact_layouts", {}).items():
        restored_artifacts[name] = _unflatten_tensors_from_dcp(art_layout, state_dict)
    restored["artifacts"] = restored_artifacts
    return payload, restored


def export_hf_safetensors(
    state_dict: Mapping[str, tp.Tensor],
    output_dir: str | Path,
    *,
    filename: str = "model.safetensors",
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Export a model state dict to HuggingFace ``.safetensors`` format."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    target = out_root / filename
    tensors = {
        str(k): v.detach().to("cpu").contiguous()
        for k, v in state_dict.items()
        if isinstance(v, tp.Tensor)
    }
    if metadata:
        tp.save(tensors, str(target), metadata=dict(metadata))
    else:
        tp.save(tensors, str(target))
    return target


def load_hf_safetensors(
    source: str | Path,
    *,
    map_location: str = "cpu",
) -> dict[str, tp.Tensor]:
    """Load single-file or sharded HuggingFace ``.safetensors`` weights."""
    path = Path(source)
    if path.is_file():
        return dict(tp.load(str(path), map_location=map_location))
    if not path.is_dir():
        raise FileNotFoundError(f"safetensors source not found: {path}")
    index_path = path / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        shard_names = sorted(set(index.get("weight_map", {}).values()))
        shards = [path / name for name in shard_names]
    else:
        shards = sorted(
            p
            for p in path.glob("*.safetensors")
            if not p.name.startswith("adapter_") and p.name != "mtp.safetensors"
        )
    if not shards:
        raise FileNotFoundError(f"no .safetensors shards found under {path}")
    loaded: dict[str, tp.Tensor] = {}
    for shard in shards:
        loaded.update(tp.load(str(shard), map_location=map_location))
    return loaded


__all__ = [
    "DCP_FORMAT_VERSION",
    "MANIFEST",
    "export_hf_safetensors",
    "load_dcp_checkpoint",
    "load_hf_safetensors",
    "save_dcp_checkpoint",
    "sha256_file",
]
