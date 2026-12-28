# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""First-party streaming W4A16 (``compressed-tensors``) & native MEGA exporter.

Zero PyTorch / zero ``llm-compressor`` dependencies: streams sharded HF
``.safetensors`` or native ``.mega`` checkpoints one shard at a time on CPU (or
GPU), quantizes dense language-model projections into symmetric group-wise
``pack-quantized`` INT4 compatible out-of-the-box with **MegaInfer** (Triton /
Marlin fused W4A16 GEMM, 0-byte dense placeholder) AND **vLLM**
(``compressed-tensors``), preserves sensitive layers (embeddings, ``lm_head``,
norms, GDN ``conv1d``/``A_log``/``dt_bias``/``in_proj_a``/``in_proj_b``,
multimodal ``model.visual.*`` towers, ``mtp.*``) bit-for-bit untouched, and
optionally emits standalone native ``.mega`` + ``model.mega.index.json``
artifacts via ``tensorplay.serialization.convert_to_mega`` / ``megatensors``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import tensorplay as tp

from .lora.merge import _METADATA_FILES, _sha256_file

_NON_LANGUAGE_PREFIXES = (
    "model.visual.",
    "visual.",
    "vision_tower.",
    "vision_model.",
    "audio_tower.",
    "audio_model.",
    "mtp.",
    "model.mtp.",
)

_EXCLUDED_SUFFIXES = (
    ".embed_tokens.weight",
    ".conv1d.weight",
    ".in_proj_a.weight",
    ".in_proj_b.weight",
    ".in_proj_ba.weight",
    ".router.weight",
    ".gate.weight",
    ".norm.weight",
    "layernorm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
)

_DEFAULT_VLLM_IGNORE = [
    "lm_head",
    "re:.*embed_tokens.*",
    "re:.*visual.*",
    "re:.*mtp.*",
    "re:.*in_proj_a$",
    "re:.*in_proj_b$",
    "re:.*in_proj_ba$",
    "re:.*conv1d$",
]


def is_w4a16_target(
    key: str,
    tensor: tp.Tensor,
    *,
    group_size: int = 128,
    include_lm_head: bool = False,
) -> bool:
    """Return True when ``key`` is a dense language-model projection safe for W4A16."""

    if not key.endswith(".weight"):
        return False
    if tensor.ndim != 2:
        return False
    if tensor.dtype not in (tp.bfloat16, tp.float16, tp.float32):
        return False
    in_features = int(tensor.shape[1])
    if in_features < group_size or (in_features % group_size) != 0 or (in_features % 8) != 0:
        return False
    if key == "lm_head.weight" or key.endswith(".lm_head.weight"):
        return include_lm_head
    if key.startswith(_NON_LANGUAGE_PREFIXES):
        return False
    if key.endswith(_EXCLUDED_SUFFIXES) or ".shared_expert_gate." in key:
        return False
    # Require a transformer layer projection (dense attention, GDN, or MLP/MoE).
    return ".layers." in key or key.startswith("layers.")


def quantize_weight_w4a16(
    weight: tp.Tensor,
    *,
    group_size: int = 128,
    scale_dtype: Any = tp.bfloat16,
    device: str | tp.device | None = None,
) -> tuple[tp.Tensor, tp.Tensor, tp.Tensor, float]:
    """Symmetric group-wise W4A16 quantization into ``compressed-tensors`` layout.

    Packs 8 unsigned 4-bit codes ``(q_signed + 8)`` per ``int32`` word (low
    nibble first along ``in_features``), matching both ``MegaInfer``'s
    :class:`Int4GroupLinear` and ``vLLM``'s ``compressed-tensors``
    ``pack-quantized`` symmetric INT4 kernels.

    Returns ``(weight_packed [N, K//8] int32, weight_scale [N, K//g] scale_dtype,
    weight_shape [2] int64, rel_l2_error)``.
    """

    if weight.ndim != 2:
        raise ValueError(f"W4A16 requires a 2-D weight, got shape {tuple(weight.shape)}")
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if group_size <= 0 or (group_size % 8) != 0:
        raise ValueError(f"group_size must be a positive multiple of 8, got {group_size}")
    if (k % group_size) != 0 or (k % 8) != 0:
        raise ValueError(f"weight width {k} must be divisible by group_size={group_size} and 8")

    with tp.no_grad():
        target_dev = tp.device(device) if device is not None else weight.device
        w = weight.detach().to(device=target_dev, dtype=tp.float32).contiguous()
        groups = k // group_size
        wg = w.reshape(n, groups, group_size)
        max_abs = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-6)
        scale_f32 = max_abs / 7.0
        # Round using the exact stored BF16/FP16 scale to eliminate post-cast drift.
        scale = scale_f32.squeeze(-1).to(dtype=scale_dtype).contiguous()
        scale_eff = scale.to(tp.float32).unsqueeze(-1).clamp(min=1.0e-6)
        q_signed = tp.round(wg / scale_eff).clamp(-7, 7)
        codes = (q_signed + 8).to(tp.int32).reshape(n, k // 8, 8)
        packed = tp.zeros((n, k // 8), dtype=tp.int32, device=target_dev)
        for shift_idx in range(8):
            packed = packed | (codes[:, :, shift_idx] << (4 * shift_idx))

        deq = (q_signed * scale_eff).reshape(n, k)
        w_norm = float(w.square().sum().sqrt().item())
        err_norm = float((w - deq).square().sum().sqrt().item())
        rel_l2 = err_norm / max(w_norm, 1.0e-12)

        packed_cpu = packed.to(device="cpu").contiguous()
        scale_cpu = scale.to(device="cpu").contiguous()
        if bool(tp.isnan(scale_cpu).any()) or bool(tp.isinf(scale_cpu).any()):
            raise ValueError("non-finite values detected in W4A16 weight_scale")
        shape_cpu = tp.tensor([n, k], dtype=tp.int64, device="cpu")
        return packed_cpu, scale_cpu, shape_cpu, rel_l2


def dequantize_weight_w4a16(
    weight_packed: tp.Tensor,
    weight_scale: tp.Tensor,
    *,
    dtype: Any = tp.float32,
) -> tp.Tensor:
    """Exact inverse of :func:`quantize_weight_w4a16` for parity verification."""

    if weight_packed.ndim != 2 or weight_scale.ndim != 2:
        raise ValueError("weight_packed and weight_scale must be 2-D tensors")
    n, k_packed = int(weight_packed.shape[0]), int(weight_packed.shape[1])
    k = k_packed * 8
    groups = int(weight_scale.shape[1])
    if k % groups != 0:
        raise ValueError(f"weight width {k} not divisible by {groups} scale groups")
    group_size = k // groups
    shifts = tp.arange(0, 32, 4, dtype=tp.int32, device=weight_packed.device).reshape(1, 1, 8)
    codes = ((weight_packed.unsqueeze(-1) >> shifts) & 0xF).to(tp.float32)
    signed = codes.reshape(n, groups, group_size) - 8.0
    dense = (signed * weight_scale.to(tp.float32).unsqueeze(-1)).reshape(n, k)
    return dense.to(dtype).contiguous()


def _discover_input_shards(root: Path) -> list[Path]:
    for idx_name in ("model.safetensors.index.json", "model.mega.index.json"):
        idx_path = root / idx_name
        if idx_path.is_file():
            data = json.loads(idx_path.read_text(encoding="utf-8"))
            wm = data.get("weight_map")
            if isinstance(wm, dict) and wm:
                seen: set[str] = set()
                shards: list[Path] = []
                for fname in wm.values():
                    if isinstance(fname, str) and fname not in seen:
                        seen.add(fname)
                        cand = root / fname
                        if not cand.is_file():
                            raise FileNotFoundError(f"missing shard listed in {idx_name}: {cand}")
                        shards.append(cand)
                if shards:
                    return sorted(shards, key=lambda p: p.name)
    st_shards = sorted(
        p
        for p in root.glob("*.safetensors")
        if p.name != "mtp.safetensors" and not p.name.startswith("adapter_")
    )
    if st_shards:
        return st_shards
    mega_shards = sorted(
        p for p in root.glob("*.mega") if p.name != "mtp.mega" and not p.name.startswith("adapter_")
    )
    if mega_shards:
        return mega_shards
    raise FileNotFoundError(f"no .safetensors or .mega weight shards found under {root}")


def _copy_metadata_files(src_root: Path, dst_root: Path) -> list[str]:
    copied: list[str] = []
    for filename in _METADATA_FILES:
        src = src_root / filename
        if src.is_file():
            shutil.copy2(src, dst_root / filename)
            copied.append(filename)
    templates_dir = src_root / "chat_templates"
    if templates_dir.is_dir():
        shutil.copytree(templates_dir, dst_root / "chat_templates", dirs_exist_ok=True)
        copied.append("chat_templates/")
    return copied


def build_compressed_tensors_quant_config(
    *,
    group_size: int = 128,
    include_lm_head: bool = False,
    compression_ratio: float | None = None,
) -> dict[str, Any]:
    """Build exact ``compressed-tensors`` ``pack-quantized`` W4A16 config for MegaInfer & vLLM."""

    ignore = list(_DEFAULT_VLLM_IGNORE)
    if include_lm_head and "lm_head" in ignore:
        ignore.remove("lm_head")
    cfg: dict[str, Any] = {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "quantization_status": "compressed",
        "ignore": ignore,
        "config_groups": {
            "group_0": {
                "format": "pack-quantized",
                "targets": ["Linear"],
                "input_activations": None,
                "output_activations": None,
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "symmetric": True,
                    "strategy": "group",
                    "group_size": int(group_size),
                    "dynamic": False,
                    "actorder": None,
                    "observer": "minmax",
                    "observer_kwargs": {},
                },
            }
        },
    }
    if compression_ratio is not None:
        cfg["global_compression_ratio"] = round(float(compression_ratio), 4)
    return cfg


def export_mega_checkpoint(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    basename: str = "model",
    max_shard_size: int | str = "5GB",
    alignment: int = 4096,
    compression: str = "none",
    verbose: bool = False,
) -> dict[str, Any]:
    """Convert a safetensors checkpoint directory into a standalone native ``.mega`` package.

    Delegates zero-copy 4096-byte page-aligned shard writing to first-party
    ``tensorplay.serialization.convert_to_mega`` (``megatensors.convert_model``,
    zero PyTorch) and copies HF metadata/tokenizer/chat_template files so the
    output directory loads directly in ``MegaInfer`` and ``tensorplay.load``.
    """

    src_root = Path(input_dir).resolve()
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    res = tp.serialization.convert_to_mega(
        src_root,
        out_root,
        basename=basename,
        max_shard_size=max_shard_size,
        alignment=alignment,
        compression=compression,
    )
    copied = _copy_metadata_files(src_root, out_root)
    shard_sha256 = {p.name: _sha256_file(p) for p in res.shard_paths}
    shard_sizes = {p.name: int(p.stat().st_size) for p in res.shard_paths}
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "kind": "megatrain_native_mega_checkpoint",
        "source_checkpoint": str(src_root.name),
        "index_file": res.index_path.name,
        "shards": len(res.shard_paths),
        "tensor_count": int(res.tensor_count),
        "payload_nbytes": int(res.payload_nbytes),
        "total_disk_bytes": sum(shard_sizes.values()),
        "alignment": int(alignment),
        "compression": str(compression),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "copied_metadata": copied,
        "shard_sizes": shard_sizes,
        "shard_sha256": shard_sha256,
    }
    (out_root / "megatrain_mega_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if verbose:
        print(
            f"[mega-export] {len(res.shard_paths)} shards, {res.tensor_count} tensors, "
            f"{sum(shard_sizes.values()) / (1024**3):.2f} GiB -> {out_root} "
            f"({manifest['elapsed_seconds']:.1f}s)",
            flush=True,
        )
    return manifest


def quantize_checkpoint_w4a16(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    group_size: int = 128,
    scale_dtype: Any = tp.bfloat16,
    max_shard_bytes: int = 4 * 1024**3,
    include_lm_head: bool = False,
    device: str | tp.device = "cpu",
    mega_output_dir: str | Path | None = None,
    mega_max_shard_size: int | str = "5GB",
    mega_compression: str = "none",
    verbose: bool = False,
) -> dict[str, Any]:
    """Stream-quantize a BF16/FP16 checkpoint to W4A16 ``compressed-tensors`` (zero PyTorch).

    Streams one input shard at a time, quantizes eligible dense linear layers
    into ``(weight_packed [N, K//8] int32, weight_scale [N, K//g] bf16,
    weight_shape [2] int64)``, re-shards compactly into ``*.safetensors`` +
    ``model.safetensors.index.json``, writes ``config.json`` with exact
    ``compressed-tensors`` ``quantization_config``, and optionally converts the
    quantized checkpoint to standalone native ``.mega`` format.
    """

    src_root = Path(input_dir).resolve()
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    in_shards = _discover_input_shards(src_root)

    t0 = time.perf_counter()
    quantized_modules = 0
    preserved_tensors = 0
    input_bytes = 0
    output_bytes = 0
    rel_l2_sum = 0.0
    rel_l2_max = 0.0
    rel_l2_max_key = ""

    pending_tensors: dict[str, tp.Tensor] = {}
    pending_bytes = 0
    temp_shards: list[tuple[Path, list[str]]] = []

    def _flush_pending() -> None:
        nonlocal pending_tensors, pending_bytes
        if not pending_tensors:
            return
        tmp_path = out_root / f".tmp_shard_{len(temp_shards) + 1:05d}.safetensors"
        tp.save(pending_tensors, tmp_path, metadata={"format": "pt"})
        temp_shards.append((tmp_path, sorted(pending_tensors.keys())))
        pending_tensors = {}
        pending_bytes = 0

    for idx, shard in enumerate(in_shards, 1):
        shard_tensors = tp.load(str(shard), map_location="cpu")
        shard_q = 0
        for key in sorted(shard_tensors.keys()):
            tensor = shard_tensors[key]
            in_nbytes = int(tensor.numel()) * int(tensor.element_size())
            input_bytes += in_nbytes
            if is_w4a16_target(
                key,
                tensor,
                group_size=group_size,
                include_lm_head=include_lm_head,
            ):
                packed, scale, shape_t, rel_l2 = quantize_weight_w4a16(
                    tensor,
                    group_size=group_size,
                    scale_dtype=scale_dtype,
                    device=device,
                )
                out_items = (
                    (f"{key}_packed", packed),
                    (f"{key}_scale", scale),
                    (f"{key}_shape", shape_t),
                )
                item_bytes = sum(int(t.numel()) * int(t.element_size()) for _, t in out_items)
                if pending_tensors and (pending_bytes + item_bytes > max_shard_bytes):
                    _flush_pending()
                for out_k, out_t in out_items:
                    pending_tensors[out_k] = out_t
                pending_bytes += item_bytes
                output_bytes += item_bytes
                quantized_modules += 1
                shard_q += 1
                rel_l2_sum += rel_l2
                if rel_l2 > rel_l2_max:
                    rel_l2_max = rel_l2
                    rel_l2_max_key = key
            else:
                if pending_tensors and (pending_bytes + in_nbytes > max_shard_bytes):
                    _flush_pending()
                pending_tensors[key] = tensor.detach().contiguous()
                pending_bytes += in_nbytes
                output_bytes += in_nbytes
                preserved_tensors += 1
            del tensor
        del shard_tensors
        if verbose:
            elapsed = time.perf_counter() - t0
            print(
                f"[w4a16 {idx}/{len(in_shards)}] {shard.name}: quantized={shard_q}, "
                f"total_q={quantized_modules}, elapsed={elapsed:.1f}s",
                flush=True,
            )

    _flush_pending()
    if quantized_modules == 0:
        raise ValueError(f"no eligible W4A16 linear projections found under {src_root}")

    total_out_shards = len(temp_shards)
    weight_map: dict[str, str] = {}
    shard_sha256: dict[str, str] = {}
    shard_sizes: dict[str, int] = {}
    for s_idx, (tmp_path, keys) in enumerate(temp_shards, 1):
        final_name = (
            "model.safetensors"
            if total_out_shards == 1
            else f"model-{s_idx:05d}-of-{total_out_shards:05d}.safetensors"
        )
        final_path = out_root / final_name
        tmp_path.replace(final_path)
        for k in keys:
            weight_map[k] = final_name
        shard_sha256[final_name] = _sha256_file(final_path)
        shard_sizes[final_name] = int(final_path.stat().st_size)

    if total_out_shards > 1:
        index_payload = {
            "metadata": {"total_size": int(output_bytes)},
            "weight_map": weight_map,
        }
        (out_root / "model.safetensors.index.json").write_text(
            json.dumps(index_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    copied = _copy_metadata_files(src_root, out_root)
    compression_ratio = input_bytes / max(output_bytes, 1)
    cfg_path = out_root / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["quantization_config"] = build_compressed_tensors_quant_config(
            group_size=group_size,
            include_lm_head=include_lm_head,
            compression_ratio=compression_ratio,
        )
        cfg_path.write_text(
            json.dumps(cfg, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    mean_rel_l2 = rel_l2_sum / max(quantized_modules, 1)
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "kind": "megatrain_w4a16_checkpoint",
        "source_checkpoint": str(src_root.name),
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "num_bits": 4,
        "symmetric": True,
        "group_size": int(group_size),
        "scale_dtype": str(scale_dtype),
        "include_lm_head": bool(include_lm_head),
        "shards": total_out_shards,
        "quantized_modules": quantized_modules,
        "preserved_tensors": preserved_tensors,
        "total_output_tensors": len(weight_map),
        "input_bytes": int(input_bytes),
        "output_bytes": int(output_bytes),
        "compression_ratio": round(compression_ratio, 4),
        "mean_rel_l2_error": round(mean_rel_l2, 6),
        "max_rel_l2_error": round(rel_l2_max, 6),
        "max_rel_l2_key": rel_l2_max_key,
        "non_finite_tensors": 0,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "copied_metadata": copied,
        "shard_sizes": shard_sizes,
        "shard_sha256": shard_sha256,
    }
    if mega_output_dir is not None:
        manifest["mega_export"] = export_mega_checkpoint(
            out_root,
            mega_output_dir,
            max_shard_size=mega_max_shard_size,
            compression=mega_compression,
            verbose=verbose,
        )

    (out_root / "megatrain_quant_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "First-party TensorPlay W4A16 (compressed-tensors) & native MEGA "
            "exporter (zero PyTorch)."
        )
    )
    parser.add_argument("--input", required=True, help="Source BF16/FP16 checkpoint directory")
    parser.add_argument(
        "--output",
        default=None,
        help="Output directory for W4A16 safetensors checkpoint",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=128,
        help="Symmetric INT4 group size (default: 128)",
    )
    parser.add_argument(
        "--scale-dtype",
        choices=("bf16", "fp16", "fp32"),
        default="bf16",
        help="Dtype for weight_scale tensors (default: bf16)",
    )
    parser.add_argument(
        "--max-shard-gb",
        type=float,
        default=4.0,
        help="Max output shard size in GiB for W4A16 safetensors (default: 4.0)",
    )
    parser.add_argument(
        "--include-lm-head",
        action="store_true",
        help="Also quantize lm_head.weight",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Compute device for quantization (default: cpu)",
    )
    parser.add_argument(
        "--mega-output",
        default=None,
        help="Optional output directory for standalone native .mega checkpoint",
    )
    parser.add_argument(
        "--mega-only",
        action="store_true",
        help=(
            "Skip W4A16 quantization and convert --input directly to standalone "
            "native .mega at --mega-output"
        ),
    )
    parser.add_argument(
        "--mega-max-shard-size",
        default="5GB",
        help="Max shard size for native .mega shards (default: 5GB)",
    )
    parser.add_argument(
        "--mega-compression",
        choices=("none", "zstd", "auto"),
        default="none",
        help="Payload compression codec for native .mega shards (default: none)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-shard progress output",
    )
    args = parser.parse_args(argv)

    if args.mega_only:
        if not args.mega_output:
            parser.error("--mega-only requires --mega-output")
        manifest = export_mega_checkpoint(
            args.input,
            args.mega_output,
            max_shard_size=args.mega_max_shard_size,
            compression=args.mega_compression,
            verbose=not args.quiet,
        )
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return 0

    if not args.output:
        parser.error("--output is required unless --mega-only is set")
    scale_map = {"bf16": tp.bfloat16, "fp16": tp.float16, "fp32": tp.float32}
    manifest = quantize_checkpoint_w4a16(
        args.input,
        args.output,
        group_size=args.group_size,
        scale_dtype=scale_map[args.scale_dtype],
        max_shard_bytes=max(1, int(args.max_shard_gb * (1024**3))),
        include_lm_head=args.include_lm_head,
        device=args.device,
        mega_output_dir=args.mega_output,
        mega_max_shard_size=args.mega_max_shard_size,
        mega_compression=args.mega_compression,
        verbose=not args.quiet,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


__all__ = [
    "build_compressed_tensors_quant_config",
    "dequantize_weight_w4a16",
    "export_mega_checkpoint",
    "is_w4a16_target",
    "quantize_checkpoint_w4a16",
    "quantize_weight_w4a16",
]


if __name__ == "__main__":
    raise SystemExit(_cli())
