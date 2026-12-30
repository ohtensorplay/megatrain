# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Post-hoc interference-free Multi-LoRA adapter merging (Linear, TIES, DARE-TIES).

Canonical persistence uses strictly ``adapter_config.json`` +
``adapter_model.safetensors`` (directly loadable by ``MegaInfer`` and
``megaRL.AdapterRegistry``):
1. Loads 2+ LoRA checkpoints and reconstructs exact FP32 dense deltas
   ``Delta_i = s_i * (B_i @ A_i)`` using each adapter's exact ``use_rslora``
   scaling.
2. Applies ``linear``, ``ties`` (Trim -> Elect Sign -> Disjoint Mean), or
   ``dare_ties`` (Bernoulli Drop-And-REscale + TIES Elect & Merge), with
   optional ``anchor_index`` so a primary adapter retains 100% of its weights
   untouched while secondary adapters are DARE-sparsified and TIES-projected.
3. Re-factors the merged delta back into balanced low-rank ``(A_new, B_new)``
   via exact truncated SVD and writes ``adapter_config.json``,
   ``adapter_model.safetensors``, and ``merge_telemetry.json``.

CLI usage::

    python -m megatrain.lora.adapter_merge \\
        --adapters path/to/opd_lora path/to/identity_lora \\
        --weights 1.0 0.4 \\
        --output path/to/merged_lora \\
        --method dare_ties --density 0.5 --anchor-index 0 --target-rank 16
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import tensorplay as tp

from .base import LoRAError
from .init_svd import _deterministic_randn, _ensure_cpu_lapack
from .merge import _canonical_module_key

VALID_MERGE_METHODS: tuple[str, ...] = ("linear", "ties", "dare_ties")


def _load_adapter_weights_file(adapter_dir: Path) -> tuple[dict[str, tp.Tensor], Path]:
    st_path = adapter_dir / "adapter_model.safetensors"
    if not st_path.is_file():
        raise LoRAError(f"adapter directory {adapter_dir} must contain adapter_model.safetensors")
    return dict(tp.load(str(st_path), map_location="cpu")), st_path


def _load_adapter_bundle(adapter_dir: Path) -> dict[str, Any]:
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.is_file():
        raise LoRAError(f"missing adapter_config.json in {adapter_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    use_rslora = bool(cfg.get("use_rslora", False))
    scaling = alpha / math.sqrt(r) if use_rslora else alpha / r

    raw, weights_path = _load_adapter_weights_file(adapter_dir)
    pairs: dict[str, dict[str, Any]] = {}
    orig_prefix: dict[str, str] = {}
    for key, tensor in raw.items():
        if ".lora_A." in key:
            raw_mod = key.split(".lora_A.", 1)[0]
            canon = _canonical_module_key(raw_mod)
            pairs.setdefault(canon, {})["a"] = tensor
            orig_prefix.setdefault(canon, raw_mod)
        elif ".lora_B." in key:
            raw_mod = key.split(".lora_B.", 1)[0]
            canon = _canonical_module_key(raw_mod)
            pairs.setdefault(canon, {})["b"] = tensor
            orig_prefix.setdefault(canon, raw_mod)

    for canon, entry in pairs.items():
        if "a" not in entry or "b" not in entry:
            raise LoRAError(f"incomplete adapter pair for {canon!r} in {adapter_dir}")

    return {
        "path": str(adapter_dir),
        "weights_path": str(weights_path),
        "config": cfg,
        "r": r,
        "lora_alpha": alpha,
        "use_rslora": use_rslora,
        "scaling": scaling,
        "pairs": pairs,
        "orig_prefix": orig_prefix,
    }


def _trim_by_density(delta: tp.Tensor, density: float) -> tp.Tensor:
    """Keep top-``density`` fraction of entries by magnitude; zero the rest."""
    if density >= 1.0 or delta.numel() == 0:
        return delta
    flat_abs = delta.abs().reshape(-1)
    n = int(flat_abs.numel())
    k_keep = max(1, min(n, int(round(n * density))))
    if k_keep >= n:
        return delta
    # topk avoids full sort and works identically on CPU & CUDA/DCU
    vals, _ = tp.topk(flat_abs, k_keep)
    threshold = vals[-1]
    return tp.where(delta.abs() >= threshold, delta, tp.zeros_like(delta))


def _dare_sparsify(delta: tp.Tensor, density: float, *, seed: int) -> tp.Tensor:
    """Bernoulli drop with prob ``(1 - density)`` and rescale kept entries by ``1 / density``."""
    if density >= 1.0 or delta.numel() == 0:
        return delta
    cpu_state = None
    get_rng = getattr(tp, "get_rng_state", None)
    set_rng = getattr(tp, "set_rng_state", None)
    if callable(get_rng) and callable(set_rng):
        try:
            cpu_state = get_rng()
        except Exception:
            cpu_state = None
    try:
        tp.manual_seed(int(seed) & 0x7FFFFFFF)
        u = tp.rand(tuple(delta.shape), dtype=tp.float32, device="cpu")
    finally:
        if cpu_state is not None and callable(set_rng):
            with contextlib.suppress(Exception):
                set_rng(cpu_state)
    mask = (u < float(density)).to(device=delta.device, dtype=tp.float32)
    return (delta * mask) * (1.0 / float(density))


def _ties_elect_and_merge(weighted_deltas: list[tp.Tensor]) -> tuple[tp.Tensor, float]:
    """Elect majority sign weighted by magnitude and compute disjoint mean."""
    agg = weighted_deltas[0].clone()
    for d in weighted_deltas[1:]:
        agg = agg + d
    # Elected sign: +1 where agg > 0, -1 where agg < 0, 0 where agg == 0
    pos = (agg > 0.0).to(tp.float32)
    neg = (agg < 0.0).to(tp.float32)
    gamma = pos - neg

    merged_sum = tp.zeros_like(agg)
    agree_count = tp.zeros_like(agg)
    total_nonzero = tp.zeros_like(agg)
    disagree_nonzero = tp.zeros_like(agg)

    for d in weighted_deltas:
        nz = (d != 0.0).to(tp.float32)
        agree = ((d * gamma) > 0.0).to(tp.float32)
        disagree = ((d * gamma) < 0.0).to(tp.float32)
        merged_sum = merged_sum + d * agree
        agree_count = agree_count + agree
        total_nonzero = total_nonzero + nz
        disagree_nonzero = disagree_nonzero + disagree

    merged = merged_sum / agree_count.clamp(min=1.0)
    nz_total = float(total_nonzero.sum().item())
    conflict_rate = float(disagree_nonzero.sum().item()) / nz_total if nz_total > 0.0 else 0.0
    return merged, conflict_rate


def _truncated_svd(
    delta: tp.Tensor,
    r_layer: int,
    *,
    oversample: int = 16,
    n_iter: int = 2,
    seed: int = 42,
) -> tuple[tp.Tensor, tp.Tensor, tp.Tensor, float]:
    """Compute top-``r_layer`` SVD ``(U_r, S_r, Vh_r, retained_energy_ratio)``.

    Uses exact compact SVD for small matrices and Halko-Martinsson-Tropp
    randomized truncated SVD for large 27B-scale matrices
    (``min(m, n) > max(128, 4 * r_layer)``).
    """
    out_dim, in_dim = int(delta.shape[0]), int(delta.shape[1])
    total_energy = float((delta * delta).sum().item())
    if total_energy <= 1e-18:
        dev = delta.device
        return (
            tp.zeros((out_dim, r_layer), dtype=tp.float32, device=dev),
            tp.zeros((r_layer,), dtype=tp.float32, device=dev),
            tp.zeros((r_layer, in_dim), dtype=tp.float32, device=dev),
            1.0,
        )

    if getattr(delta.device, "type", str(delta.device)) == "cpu":
        _ensure_cpu_lapack()

    min_dim = min(out_dim, in_dim)
    if min_dim <= max(128, 4 * r_layer):
        u, s, vh = tp.linalg.svd(delta, full_matrices=False)
        u_r = u[:, :r_layer]
        s_r = s[:r_layer]
        vh_r = vh[:r_layer, :]
    else:
        transposed = out_dim < in_dim
        mat = delta.t().contiguous() if transposed else delta
        n = int(mat.shape[1])
        p = min(r_layer + max(8, int(oversample)), n)
        omega = _deterministic_randn((n, p), device=mat.device, dtype=tp.float32, seed=seed)
        y = mat @ omega
        q, _ = tp.linalg.qr(y)
        for _ in range(max(1, int(n_iter))):
            z = mat.t() @ q
            z, _ = tp.linalg.qr(z)
            y = mat @ z
            q, _ = tp.linalg.qr(y)
        b_small = q.t() @ mat  # [p, n] with n == min(out_dim, in_dim)
        u_b, s_all, vh_all = tp.linalg.svd(b_small, full_matrices=False)
        u_r = q @ u_b[:, :r_layer]
        s_r = s_all[:r_layer]
        vh_r = vh_all[:r_layer, :]
        if transposed:
            u_r, vh_r = vh_r.t().contiguous(), u_r.t().contiguous()

    kept_energy = float((s_r * s_r).sum().item())
    energy_ratio = min(1.0, kept_energy / total_energy)
    return u_r, s_r, vh_r, energy_ratio


def merge_lora_adapters(
    adapter_paths: Sequence[str | Path],
    weights: Sequence[float],
    output_path: str | Path,
    *,
    method: str = "dare_ties",
    density: float = 0.5,
    target_rank: int | None = None,
    anchor_index: int | None = None,
    seed: int = 42,
    device: str = "cpu",
    out_dtype: Any | None = None,
) -> dict[str, Any]:
    """Merge 2+ LoRA checkpoints via Linear, TIES, or DARE-TIES into a standard LoRA adapter.

    Args:
        adapter_paths: Directories each containing ``adapter_config.json`` and
            ``adapter_model.safetensors``.
        weights: Per-adapter scalar weights matching ``adapter_paths``.
        output_path: Destination directory for the merged adapter.
        method: ``"linear"`` | ``"ties"`` | ``"dare_ties"``.
        density: Kept fraction in ``(0, 1]`` for TIES trim / DARE Bernoulli keep prob.
        target_rank: Rank of the re-factored merged LoRA (defaults to max input rank).
        anchor_index: Optional index (e.g. ``0``) whose adapter bypasses DARE drop
            and TIES trimming so the primary adapter preserves 100% of its weights.
        seed: Deterministic seed for DARE masks.
        device: Computation device (``"cpu"``, ``"auto"``, or ``"cuda"`` / ``"cuda:0"``).
            When ``"auto"``, selects ``"cuda:0"`` if an accelerator is available,
            else ``"cpu"``.
        out_dtype: Output tensor dtype (defaults to first adapter's dtype).
    """
    if len(adapter_paths) < 2:
        raise LoRAError("merge_lora_adapters requires at least 2 adapter paths")
    if len(adapter_paths) != len(weights):
        raise LoRAError(
            f"weights length ({len(weights)}) must match adapter_paths length "
            f"({len(adapter_paths)})"
        )
    if method not in VALID_MERGE_METHODS:
        raise LoRAError(
            f"unsupported merge method {method!r}; expected one of {VALID_MERGE_METHODS}"
        )
    if not (0.0 < float(density) <= 1.0):
        raise LoRAError(f"density must be in (0, 1], got {density}")
    if anchor_index is not None and not (0 <= int(anchor_index) < len(adapter_paths)):
        raise LoRAError(
            f"anchor_index={anchor_index} out of range for {len(adapter_paths)} adapters"
        )

    t0 = time.perf_counter()
    bundles = [_load_adapter_bundle(Path(p)) for p in adapter_paths]
    eff_weights = [float(w) for w in weights]

    all_modules = sorted({mod for b in bundles for mod in b["pairs"]})
    if not all_modules:
        raise LoRAError("no LoRA modules found across input adapters")

    max_in_rank = max(b["r"] for b in bundles)
    req_rank = int(target_rank) if target_rank is not None else max_in_rank
    if req_rank < 1:
        raise LoRAError(f"target_rank must be positive, got {req_rank}")

    resolved_device = (
        ("cuda:0" if tp.cuda.is_available() else "cpu") if device == "auto" else device
    )

    # Preserve primary/anchor adapter's naming prefix, dtype, rsLoRA mode, and lora_alpha
    primary = bundles[anchor_index if anchor_index is not None else 0]
    first_pair = next(iter(primary["pairs"].values()))
    save_dtype = out_dtype or first_pair["a"].dtype
    use_rslora_out = bool(primary["use_rslora"])
    raw_alpha = float(primary["lora_alpha"])
    alpha_out: int | float = int(raw_alpha) if raw_alpha.is_integer() else raw_alpha
    scaling_out = (
        float(alpha_out) / math.sqrt(req_rank)
        if use_rslora_out
        else float(alpha_out) / float(req_rank)
    )
    if scaling_out <= 0.0:
        raise LoRAError(f"invalid output LoRA scaling {scaling_out} from alpha={alpha_out}")

    merged_state: dict[str, tp.Tensor] = {}
    per_layer_telemetry: dict[str, dict[str, float]] = {}
    cosine_conflicts: list[float] = []
    sign_conflicts: list[float] = []
    energy_ratios: list[float] = []
    global_max_abs_delta = 0.0

    with tp.no_grad():
        for layer_idx, mod in enumerate(all_modules):
            # Resolve canonical shape and preferred export key prefix
            ref_a = None
            ref_b = None
            export_mod = None
            for b in bundles:
                if mod in b["pairs"]:
                    ref_a = b["pairs"][mod]["a"]
                    ref_b = b["pairs"][mod]["b"]
                    export_mod = b["orig_prefix"][mod]
                    break
            assert ref_a is not None and ref_b is not None and export_mod is not None
            if mod in primary["orig_prefix"]:
                export_mod = primary["orig_prefix"][mod]

            out_dim = int(ref_b.shape[0])
            in_dim = int(ref_a.shape[1])

            raw_deltas: list[tp.Tensor] = []
            for b in bundles:
                entry = b["pairs"].get(mod)
                if entry is None:
                    raw_deltas.append(
                        tp.zeros((out_dim, in_dim), dtype=tp.float32, device=resolved_device)
                    )
                else:
                    a_f = entry["a"].to(device=resolved_device, dtype=tp.float32)
                    b_f = entry["b"].to(device=resolved_device, dtype=tp.float32)
                    raw_deltas.append((b_f @ a_f) * float(b["scaling"]))

            # Measure pairwise cosine conflict across active adapters
            neg_cos = 0
            pair_cnt = 0
            for i in range(len(raw_deltas)):
                ni = float(raw_deltas[i].norm().item())
                if ni <= 1e-12:
                    continue
                for j in range(i + 1, len(raw_deltas)):
                    nj = float(raw_deltas[j].norm().item())
                    if nj <= 1e-12:
                        continue
                    cos_ij = float((raw_deltas[i] * raw_deltas[j]).sum().item()) / (ni * nj)
                    pair_cnt += 1
                    if cos_ij < 0.0:
                        neg_cos += 1
            layer_cos_conflict = float(neg_cos) / float(pair_cnt) if pair_cnt > 0 else 0.0
            cosine_conflicts.append(layer_cos_conflict)

            if method == "linear":
                delta_merged = tp.zeros((out_dim, in_dim), dtype=tp.float32, device=resolved_device)
                for w_i, d_i in zip(eff_weights, raw_deltas, strict=True):
                    delta_merged = delta_merged + w_i * d_i
                layer_sign_conflict = 0.0
            elif method == "ties":
                proc: list[tp.Tensor] = []
                for idx, (w_i, d_i) in enumerate(zip(eff_weights, raw_deltas, strict=True)):
                    if anchor_index is not None and idx == anchor_index:
                        proc.append(w_i * d_i)
                    else:
                        proc.append(w_i * _trim_by_density(d_i, density))
                delta_merged, layer_sign_conflict = _ties_elect_and_merge(proc)
            else:  # dare_ties
                proc = []
                for idx, (w_i, d_i) in enumerate(zip(eff_weights, raw_deltas, strict=True)):
                    if anchor_index is not None and idx == anchor_index:
                        proc.append(w_i * d_i)
                    else:
                        d_sparse = _dare_sparsify(
                            d_i, density, seed=seed + idx * 10007 + layer_idx * 31
                        )
                        proc.append(w_i * d_sparse)
                delta_merged, layer_sign_conflict = _ties_elect_and_merge(proc)

            sign_conflicts.append(layer_sign_conflict)

            # Truncated SVD back into balanced LoRA (A_new, B_new)
            r_layer = min(req_rank, out_dim, in_dim)
            u_r, s_r, vh_r, energy_ratio = _truncated_svd(
                delta_merged,
                r_layer,
                oversample=16,
                n_iter=2,
                seed=seed + layer_idx * 997,
            )
            energy_ratios.append(energy_ratio)

            # Pad to req_rank with zeros if matrix dim < req_rank (edge case)
            s_scaled = (s_r / float(scaling_out)).clamp(min=0.0)
            sqrt_s = s_scaled.sqrt()
            b_new = u_r * sqrt_s.unsqueeze(0)  # [out_dim, r_layer]
            a_new = sqrt_s.unsqueeze(1) * vh_r  # [r_layer, in_dim]
            if r_layer < req_rank:
                pad_r = req_rank - r_layer
                b_pad = tp.zeros((out_dim, pad_r), dtype=tp.float32, device=resolved_device)
                a_pad = tp.zeros((pad_r, in_dim), dtype=tp.float32, device=resolved_device)
                b_new = tp.cat((b_new, b_pad), dim=1)
                a_new = tp.cat((a_new, a_pad), dim=0)

            layer_max_delta = (
                float(delta_merged.abs().max().item()) if delta_merged.numel() > 0 else 0.0
            )
            if layer_max_delta > global_max_abs_delta:
                global_max_abs_delta = layer_max_delta

            a_save = a_new.to(device="cpu", dtype=save_dtype).contiguous()
            b_save = b_new.to(device="cpu", dtype=save_dtype).contiguous()
            if bool(tp.isnan(a_save).any()) or bool(tp.isnan(b_save).any()):
                raise LoRAError(f"non-finite values produced while merging module {mod!r}")

            merged_state[f"{export_mod}.lora_A.default.weight"] = a_save
            merged_state[f"{export_mod}.lora_B.default.weight"] = b_save
            per_layer_telemetry[mod] = {
                "cosine_conflict": round(layer_cos_conflict, 6),
                "sign_conflict_rate": round(layer_sign_conflict, 6),
                "retained_energy_ratio": round(energy_ratio, 6),
                "max_abs_delta": round(layer_max_delta, 8),
            }

    out_root = Path(output_path)
    out_root.mkdir(parents=True, exist_ok=True)

    target_modules = sorted({mod.rsplit(".", 1)[-1] for mod in all_modules})
    adapter_cfg = {
        "peft_type": "LORA",
        "r": req_rank,
        "lora_alpha": alpha_out,
        "lora_dropout": float(primary["config"].get("lora_dropout", 0.0)),
        "bias": "none",
        "task_type": str(primary["config"].get("task_type", "CAUSAL_LM")),
        "target_modules": target_modules,
        "use_rslora": use_rslora_out,
        "init_method": str(primary["config"].get("init_method", "kaiming")),
        "merge_method": method,
        "merge_density": float(density),
        "merge_weights": eff_weights,
        "merge_anchor_index": anchor_index,
    }
    (out_root / "adapter_config.json").write_text(
        json.dumps(adapter_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    st_out = out_root / "adapter_model.safetensors"
    tp.save(merged_state, st_out)

    telemetry: dict[str, Any] = {
        "schema_version": 1,
        "kind": "megatrain_multi_lora_merge",
        "method": method,
        "density": float(density),
        "anchor_index": anchor_index,
        "weights": eff_weights,
        "source_adapters": [str(Path(p)) for p in adapter_paths],
        "output_path": str(out_root),
        "safetensors_path": str(st_out),
        "target_rank": req_rank,
        "use_rslora": use_rslora_out,
        "scaling": scaling_out,
        "merged_modules": len(all_modules),
        "cosine_conflict_rate": (
            sum(cosine_conflicts) / len(cosine_conflicts) if cosine_conflicts else 0.0
        ),
        "sign_conflict_rate": (
            sum(sign_conflicts) / len(sign_conflicts) if sign_conflicts else 0.0
        ),
        "retained_energy_ratio": (
            sum(energy_ratios) / len(energy_ratios) if energy_ratios else 1.0
        ),
        "min_retained_energy_ratio": min(energy_ratios) if energy_ratios else 1.0,
        "max_abs_delta": global_max_abs_delta,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "per_layer": per_layer_telemetry,
    }
    (out_root / "merge_telemetry.json").write_text(
        json.dumps(telemetry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return telemetry


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Interference-free multi-LoRA adapter merger (Linear / TIES / DARE-TIES) "
            "using standard adapter_config.json + adapter_model.safetensors."
        )
    )
    parser.add_argument("--adapters", nargs="+", required=True, help="2+ LoRA adapter directories")
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        required=True,
        help="Per-adapter scalar merge weights",
    )
    parser.add_argument("--output", required=True, help="Output directory for merged LoRA adapter")
    parser.add_argument(
        "--method",
        choices=VALID_MERGE_METHODS,
        default="dare_ties",
        help="Merging algorithm (default: dare_ties)",
    )
    parser.add_argument(
        "--density",
        type=float,
        default=0.5,
        help="Kept density in (0, 1] for TIES trim / DARE keep prob (default: 0.5)",
    )
    parser.add_argument(
        "--target-rank",
        type=int,
        default=None,
        help="Rank for SVD re-factorization (default: max input rank)",
    )
    parser.add_argument(
        "--anchor-index",
        type=int,
        default=None,
        help="Optional anchor adapter index (e.g. 0) kept 100% untrimmed/un-dropped",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed for DARE")
    parser.add_argument("--device", default="cpu", help="Compute device (cpu or cuda)")
    args = parser.parse_args(argv)

    summary = merge_lora_adapters(
        args.adapters,
        args.weights,
        args.output,
        method=args.method,
        density=args.density,
        target_rank=args.target_rank,
        anchor_index=args.anchor_index,
        seed=args.seed,
        device=args.device,
    )
    printable = {k: v for k, v in summary.items() if k != "per_layer"}
    print(json.dumps(printable, indent=2, ensure_ascii=False))
    return 0


__all__ = [
    "VALID_MERGE_METHODS",
    "merge_lora_adapters",
]


if __name__ == "__main__":
    raise SystemExit(_cli())
