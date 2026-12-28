# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""LoRA / DoRA / QLoRA weight merging and streaming sharded checkpoint export.

Supports two clean Kern-compatible workflows with zero PyTorch / PEFT deps:
1. :func:`merge_lora`: in-place unwraps every :class:`LoRALinear` and
   :class:`DoRALinear` (including NF4 / FP8 / Int4 frozen quantized bases) back
   into standard :class:`tensorplay.nn.Linear` modules so ``save_pretrained``
   emits 100% clean HuggingFace weights.
2. :func:`merge_adapter_into_checkpoint`: streams sharded HF safetensors files
   shard-by-shard on CPU, merges LoRA/DoRA deltas into matching language-model
   weights, preserves non-targeted shards/tensors bit-for-bit (e.g. VLM
   ``model.visual.*`` towers in ``Qwen3.5`` / ``Qwen3.8``), copies
   tokenizer/template/processor metadata, and emits a SHA-256 export manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import time
from pathlib import Path
from typing import Any

import tensorplay as tp
import tensorplay.nn as nn
from megainfer.contracts.chat import ChatTemplateSpec, chat_template_manifest_payload
from megainfer.contracts.quant import dequantize_fp8_blockwise

from .base import LoRAError, LoRALinear
from .dora import DoRALinear

_STRIP_PREFIXES = (
    "base_model.model.",
    "model.language_model.",
    "language_model.model.",
    "model.decoder.",
    "transformer.",
    "model.",
)

_METADATA_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "chat_template.json",
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)


def _canonical_module_key(name: str) -> str:
    """Strip common HF / PEFT / VLM wrapper prefixes for prefix-agnostic matching."""

    out = name
    changed = True
    while changed:
        changed = False
        for prefix in _STRIP_PREFIXES:
            if out.startswith(prefix):
                out = out[len(prefix) :]
                changed = True
                break
    return out


def _compute_merged_weight(
    base_weight: tp.Tensor,
    lora_a: tp.Tensor,
    lora_b: tp.Tensor,
    *,
    scaling: float,
    magnitude: tp.Tensor | None = None,
    out_dtype: Any | None = None,
) -> tuple[tp.Tensor, float]:
    target_dtype = out_dtype or base_weight.dtype
    expected_shape = (int(lora_b.shape[0]), int(lora_a.shape[1]))
    if tuple(base_weight.shape) != expected_shape:
        raise LoRAError(
            f"shape mismatch during merge: base={tuple(base_weight.shape)} vs "
            f"lora_B@lora_A={expected_shape}"
        )
    w = base_weight.detach().to(tp.float32)
    a = lora_a.detach().to(device=w.device, dtype=tp.float32)
    b = lora_b.detach().to(device=w.device, dtype=tp.float32)
    delta = (b @ a) * float(scaling)
    merged = w + delta
    if magnitude is not None:
        mag = magnitude.detach().to(device=w.device, dtype=tp.float32).reshape(-1, 1)
        row_norm = (merged * merged).sum(dim=1, keepdim=True).sqrt().clamp(min=1.0e-12)
        merged = merged * (mag / row_norm)
    out = merged.to(target_dtype).contiguous()
    if bool(tp.isnan(out).any()) or bool(tp.isinf(out).any()):
        raise LoRAError("non-finite values detected in merged weight")
    max_abs_delta = float(delta.abs().max().item()) if delta.numel() > 0 else 0.0
    return out, max_abs_delta


_REASONING_EFFORT_DEFAULT_RE = re.compile(
    r"(reasoning_effort\s*\|\s*default\(\s*)(['\"])(xhigh|high|medium|low)\2(\s*(?:,\s*(?:true|false))?\s*\))"
)


def _patch_reasoning_effort_default(template_text: str, effort: str) -> tuple[str, int]:
    """Patch Jinja ``reasoning_effort|default('...')`` to the requested default."""

    return _REASONING_EFFORT_DEFAULT_RE.subn(
        lambda m: f"{m.group(1)}{m.group(2)}{effort}{m.group(2)}{m.group(4)}",
        template_text,
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def merge_lora(model: nn.Module, *, out_dtype: Any | None = None) -> int:
    """In-place merge every ``LoRALinear`` / ``DoRALinear`` into clean ``nn.Linear``."""

    merged_count = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, (LoRALinear, DoRALinear)):
            continue
        base = module.base
        base_weight = base.weight.detach()
        base_bias = base.bias.detach() if base.bias is not None else None
        target_dtype = out_dtype or base_weight.dtype
        magnitude = module.magnitude if isinstance(module, DoRALinear) else None
        new_weight, _ = _compute_merged_weight(
            base_weight,
            module.lora_A,
            module.lora_B,
            scaling=module.scaling,
            magnitude=magnitude,
            out_dtype=target_dtype,
        )
        linear = nn.Linear(
            int(new_weight.shape[1]),
            int(new_weight.shape[0]),
            bias=base_bias is not None,
            device=new_weight.device,
            dtype=target_dtype,
        )
        linear.weight.data = new_weight
        if base_bias is not None and linear.bias is not None:
            linear.bias.data = base_bias.to(
                device=new_weight.device, dtype=target_dtype
            ).contiguous()

        parts = name.split(".")
        parent: Any = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], linear)
        merged_count += 1
    return merged_count


def _parse_adapter_directory(
    adapter_dir: Path,
) -> tuple[float, bool, dict[str, dict[str, tp.Tensor]], str]:
    cfg_path = adapter_dir / "adapter_config.json"
    weights_path = adapter_dir / "adapter_model.safetensors"
    if not cfg_path.is_file() or not weights_path.is_file():
        raise LoRAError(
            f"adapter directory {adapter_dir} must contain "
            "adapter_config.json and adapter_model.safetensors"
        )
    cfg_bytes = cfg_path.read_bytes()
    cfg = json.loads(cfg_bytes.decode("utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    use_rslora = bool(cfg.get("use_rslora", False))
    use_dora = bool(cfg.get("use_dora", False))
    scaling = alpha / math.sqrt(r) if use_rslora else alpha / r

    raw = tp.load(str(weights_path), map_location="cpu")
    pairs: dict[str, dict[str, tp.Tensor]] = {}
    for key, tensor in raw.items():
        if ".lora_A." in key:
            mod = _canonical_module_key(key.split(".lora_A.", 1)[0])
            pairs.setdefault(mod, {})["a"] = tensor
        elif ".lora_B." in key:
            mod = _canonical_module_key(key.split(".lora_B.", 1)[0])
            pairs.setdefault(mod, {})["b"] = tensor
        elif ".lora_magnitude_vector." in key:
            mod = _canonical_module_key(key.split(".lora_magnitude_vector.", 1)[0])
            pairs.setdefault(mod, {})["mag"] = tensor

    for mod, entry in pairs.items():
        if "a" not in entry or "b" not in entry:
            raise LoRAError(f"incomplete adapter pair for {mod!r}")
        if use_dora and "mag" not in entry:
            raise LoRAError(f"DoRA adapter missing magnitude vector for {mod!r}")

    adapter_digest = hashlib.sha256(cfg_bytes).hexdigest()
    return scaling, use_dora, pairs, adapter_digest


def merge_adapter_into_checkpoint(
    base_checkpoint_dir: str | Path,
    adapter_dir: str | Path,
    output_dir: str | Path,
    *,
    dtype: Any | None = None,
    scale: float = 1.0,
    default_reasoning_effort: str | None = None,
    template_spec: ChatTemplateSpec | None = None,
    evidence_lock_digest: str | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Stream-merge a PEFT LoRA/DoRA adapter into a sharded HF checkpoint on CPU.

    Non-targeted weights (including multimodal ``model.visual.*`` /
    ``audio_tower.*`` / ``mtp.*`` tensors) are preserved bit-for-bit untouched.
    Emits ``megatrain_export_manifest.json`` with SHA-256 digests for Kern /
    HuggingFace / ``llama.cpp`` parity.
    """

    base_root = Path(base_checkpoint_dir)
    adapter_root = Path(adapter_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    base_scaling, use_dora, adapter_pairs, adapter_digest = _parse_adapter_directory(adapter_root)
    effective_scaling = float(base_scaling) * float(scale)

    shards = sorted(
        p
        for p in base_root.glob("*.safetensors")
        if p.name != "mtp.safetensors" and not p.name.startswith("adapter_")
    )
    if not shards:
        raise LoRAError(f"no safetensors shards found under {base_root}")

    matched_modules: set[str] = set()
    dropped_scale_keys: set[str] = set()
    shard_sha256: dict[str, str] = {}
    total_tensors = 0
    preserved_tensors = 0
    total_bytes = 0
    max_abs_delta = 0.0
    t0 = time.perf_counter()

    for idx, shard in enumerate(shards, 1):
        shard_tensors = tp.load(str(shard), map_location="cpu")
        scale_invs = {
            k[: -len("_scale_inv")]: v for k, v in shard_tensors.items() if k.endswith("_scale_inv")
        }
        out_tensors: dict[str, tp.Tensor] = {}
        shard_dropped: set[str] = set()
        shard_merged = 0

        for key, tensor in shard_tensors.items():
            if key.endswith("_scale_inv"):
                continue
            total_tensors += 1
            if key.endswith(".weight"):
                mod_key = _canonical_module_key(key[: -len(".weight")])
                pair = adapter_pairs.get(mod_key)
            else:
                mod_key = ""
                pair = None

            if pair is not None:
                base_w = tensor
                target_dtype = dtype
                if "float8" in str(base_w.dtype).lower():
                    inv_scale = scale_invs.get(key)
                    base_w = (
                        dequantize_fp8_blockwise(base_w, inv_scale)
                        if inv_scale is not None
                        else base_w.to(tp.float32)
                    )
                    shard_dropped.add(f"{key}_scale_inv")
                    target_dtype = target_dtype or tp.bfloat16
                else:
                    target_dtype = target_dtype or base_w.dtype
                merged, delta_max = _compute_merged_weight(
                    base_w,
                    pair["a"],
                    pair["b"],
                    scaling=effective_scaling,
                    magnitude=pair.get("mag") if use_dora else None,
                    out_dtype=target_dtype,
                )
                out_tensors[key] = merged
                matched_modules.add(mod_key)
                shard_merged += 1
                if delta_max > max_abs_delta:
                    max_abs_delta = delta_max
            else:
                out_tensors[key] = tensor
                preserved_tensors += 1

        for key, inv_scale in scale_invs.items():
            scale_key = f"{key}_scale_inv"
            if scale_key not in shard_dropped:
                out_tensors[scale_key] = inv_scale
            else:
                dropped_scale_keys.add(scale_key)

        for out_t in out_tensors.values():
            total_bytes += int(out_t.numel()) * int(out_t.element_size())

        out_shard = out_root / shard.name
        tp.save(out_tensors, out_shard, metadata={"format": "pt"})
        shard_sha256[shard.name] = _sha256_file(out_shard)
        if verbose:
            elapsed = time.perf_counter() - t0
            print(
                f"[merge {idx}/{len(shards)}] {shard.name}: merged={shard_merged}, "
                f"tensors={len(out_tensors)}, elapsed={elapsed:.1f}s",
                flush=True,
            )

    unmatched = sorted(set(adapter_pairs) - matched_modules)
    if unmatched:
        raise LoRAError(
            f"adapter contains {len(unmatched)} modules absent from base "
            f"checkpoint: {unmatched[:4]}"
        )

    # Copy index (removing any dropped FP8 *_scale_inv entries & syncing total_size) and metadata.
    index_src = base_root / "model.safetensors.index.json"
    if index_src.is_file():
        index_data = json.loads(index_src.read_text(encoding="utf-8"))
        if dropped_scale_keys and isinstance(index_data.get("weight_map"), dict):
            for k in dropped_scale_keys:
                index_data["weight_map"].pop(k, None)
        if isinstance(index_data.get("metadata"), dict):
            index_data["metadata"]["total_size"] = int(total_bytes)
        (out_root / index_src.name).write_text(
            json.dumps(index_data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    for filename in _METADATA_FILES:
        src = base_root / filename
        if src.is_file():
            shutil.copy2(src, out_root / filename)
    templates_dir = base_root / "chat_templates"
    if templates_dir.is_dir():
        shutil.copytree(templates_dir, out_root / "chat_templates", dirs_exist_ok=True)

    chat_template_patched = False
    if default_reasoning_effort is not None:
        patched_hits = 0
        jinja_path = out_root / "chat_template.jinja"
        if jinja_path.is_file():
            raw_tpl = jinja_path.read_text(encoding="utf-8")
            new_tpl, n_sub = _patch_reasoning_effort_default(raw_tpl, default_reasoning_effort)
            if n_sub > 0:
                jinja_path.write_text(new_tpl, encoding="utf-8")
                patched_hits += n_sub
        tok_cfg_path = out_root / "tokenizer_config.json"
        if tok_cfg_path.is_file():
            tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
            if isinstance(tok_cfg.get("chat_template"), str):
                new_tpl, n_sub = _patch_reasoning_effort_default(
                    tok_cfg["chat_template"], default_reasoning_effort
                )
                if n_sub > 0:
                    tok_cfg["chat_template"] = new_tpl
                    tok_cfg_path.write_text(
                        json.dumps(tok_cfg, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
                    patched_hits += n_sub
        if patched_hits == 0:
            raise LoRAError(
                f"default_reasoning_effort={default_reasoning_effort!r} requested, "
                f"but no `reasoning_effort|default(...)` clause found in {out_root}"
            )
        chat_template_patched = True

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "kind": "megatrain_merged_checkpoint",
        "base_checkpoint": str(base_root.name),
        "adapter_config_sha256": adapter_digest,
        "lora_scale": float(scale),
        "effective_scaling": effective_scaling,
        "use_dora": use_dora,
        "shards": len(shards),
        "merged_modules": len(matched_modules),
        "preserved_tensors": preserved_tensors,
        "total_tensors": total_tensors,
        "total_size_bytes": int(total_bytes),
        "non_finite_tensors": 0,
        "max_abs_delta": float(max_abs_delta),
        "chat_template_patched": chat_template_patched,
        "default_reasoning_effort": default_reasoning_effort,
        "shard_sha256": shard_sha256,
    }
    if template_spec is not None:
        manifest["chat_template"] = chat_template_manifest_payload(template_spec)
    if evidence_lock_digest:
        manifest["evidence_lock_digest"] = evidence_lock_digest

    (out_root / "megatrain_export_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Stream-merge a TensorPlay megaTrain LoRA/DoRA adapter into "
            "sharded HF safetensors (zero PyTorch)."
        )
    )
    parser.add_argument("--base", required=True, help="Base HF safetensors checkpoint directory")
    parser.add_argument(
        "--adapter",
        required=True,
        help="LoRA adapter directory (adapter_config.json + adapter_model.safetensors)",
    )
    parser.add_argument("--output", required=True, help="Output directory for merged HF checkpoint")
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Post-hoc LoRA alpha multiplier (default: 1.0)",
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "bf16", "fp16", "fp32"),
        default="auto",
        help="Target weight dtype for merged projections (default: preserve base weight dtype)",
    )
    parser.add_argument(
        "--default-reasoning-effort",
        default=None,
        help="Patch chat_template default reasoning_effort (e.g. 'medium' for Qwen3.8/SoulPlay)",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress per-shard progress output")
    args = parser.parse_args(argv)

    dtype_map = {"auto": None, "bf16": tp.bfloat16, "fp16": tp.float16, "fp32": tp.float32}
    manifest = merge_adapter_into_checkpoint(
        args.base,
        args.adapter,
        args.output,
        dtype=dtype_map[args.dtype],
        scale=args.scale,
        default_reasoning_effort=args.default_reasoning_effort,
        verbose=not args.quiet,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


__all__ = [
    "merge_adapter_into_checkpoint",
    "merge_lora",
]


if __name__ == "__main__":
    raise SystemExit(_cli())
