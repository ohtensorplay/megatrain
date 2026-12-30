# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for frontier LoRA: rsLoRA, Base-Immutable MiLoRA-Zero / PiSSA-Zero, and TIES/DARE-TIES."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import pytest
import tensorplay as tp
import tensorplay.nn as nn

from megatrain.lora import (
    DoRAConfig,
    LoraConfig,
    LoRAError,
    LoRALinear,
    compute_top_right_singular_basis,
    init_lora_a_svd,
    inject_dora,
    inject_lora,
    load_lora,
    merge_adapter_into_checkpoint,
    merge_lora,
    merge_lora_adapters,
    rslora_scaling,
    verify_adapter_scaling,
)


class _ToyBlock(nn.Module):
    def __init__(
        self,
        d_in: int = 64,
        d_mid: int = 96,
        d_out: int = 64,
        *,
        device: str = "cpu",
        dtype=tp.float32,
    ) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_in, d_mid, bias=False, device=device, dtype=dtype)
        self.o_proj = nn.Linear(d_mid, d_out, bias=False, device=device, dtype=dtype)

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        return self.o_proj(self.q_proj(x))


def test_rslora_scaling_dora_export_load_and_merge_roundtrip(tmp_path: Path) -> None:
    tp.manual_seed(7)
    cfg = LoraConfig(
        r=16,
        lora_alpha=16,
        target_modules=("q_proj", "o_proj"),
        use_rslora=True,
        init_method="milora_zero",
        milora_top_k=16,
    )
    assert math.isclose(cfg.scaling, 4.0, rel_tol=1e-6)
    assert math.isclose(cfg.scaling, rslora_scaling(cfg), rel_tol=1e-6)

    dora_cfg = DoRAConfig(
        r=16,
        lora_alpha=16,
        target_modules=("q_proj",),
        use_rslora=True,
        init_method="milora_zero",
        milora_top_k=16,
    )
    assert math.isclose(dora_cfg.scaling, 4.0, rel_tol=1e-6)

    model = _ToyBlock(64, 96, 64)
    base_q = model.q_proj.weight.detach().clone()
    base_o = model.o_proj.weight.detach().clone()
    state = inject_lora(model, cfg)

    # Set non-zero B so scaling actually affects output
    for layer in state.layers.values():
        layer.lora_B.data = tp.randn_like(layer.lora_B.data) * 0.05

    x = tp.randn(4, 64)
    y_lora = model(x).detach()

    # Export and verify adapter_config.json persists use_rslora + init_method + milora_top_k
    adapter_dir = tmp_path / "adapter_rslora"
    state.export(adapter_dir)
    manifest = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert manifest["use_rslora"] is True
    assert manifest["init_method"] == "milora_zero"
    assert manifest["milora_top_k"] == 16

    # Reload into fresh model with identical base weights and verify exact output match
    model_reloaded = _ToyBlock(64, 96, 64)
    model_reloaded.q_proj.weight.data = base_q.clone()
    model_reloaded.o_proj.weight.data = base_o.clone()
    reloaded_state = load_lora(model_reloaded, adapter_dir)
    assert reloaded_state.config.use_rslora is True
    assert reloaded_state.config.init_method == "milora_zero"
    assert (model_reloaded(x) - y_lora).abs().max().item() < 1e-5

    # In-place merge_lora must preserve exact rsLoRA scaling
    merged_cnt = merge_lora(model_reloaded)
    assert merged_cnt == 2
    assert (model_reloaded(x) - y_lora).abs().max().item() < 1e-5

    # Sharded checkpoint merge_adapter_into_checkpoint must also respect use_rslora
    base_dir = tmp_path / "base_ckpt"
    base_dir.mkdir()
    tp.save({"q_proj.weight": base_q, "o_proj.weight": base_o}, base_dir / "model.safetensors")
    out_dir = tmp_path / "merged_ckpt"
    res = merge_adapter_into_checkpoint(base_dir, adapter_dir, out_dir)
    assert math.isclose(res["effective_scaling"], 4.0, rel_tol=1e-6)
    merged_w = tp.load(out_dir / "model.safetensors", map_location="cpu")
    q_diff = (merged_w["q_proj.weight"] - model_reloaded.q_proj.weight.detach()).abs().max()
    o_diff = (merged_w["o_proj.weight"] - model_reloaded.o_proj.weight.detach()).abs().max()
    assert q_diff.item() < 1e-5
    assert o_diff.item() < 1e-5

    # DoRA with rsLoRA + milora_zero has zero step-0 perturbation
    dora_model = _ToyBlock(64, 96, 64)
    y_before = dora_model(x).detach()
    inject_dora(dora_model, dora_cfg)
    assert (dora_model(x) - y_before).abs().max().item() < 1e-5


def test_milora_zero_and_pissa_zero_orthogonality_and_immutability() -> None:
    tp.manual_seed(123)
    # Construct a weight with strong principal spectrum so top-k subspace is well-separated
    u_true, _ = tp.linalg.qr(tp.randn(256, 64))
    v_true, _ = tp.linalg.qr(tp.randn(384, 64))
    s_top = tp.linspace(20.0, 5.0, 32)
    s_tail = tp.linspace(0.5, 0.1, 32)
    s_all = tp.cat((s_top, s_tail), dim=0)
    w0 = (u_true * s_all.unsqueeze(0)) @ v_true.t()
    w0_snapshot = w0.clone()

    # Exact top-32 right-singular basis
    _, _, vh_exact = tp.linalg.svd(w0, full_matrices=False)
    v_top_32 = vh_exact[:32]

    # 1. milora_zero orthogonality (< 1e-4), exact Kaiming row norm, determinism, immutability
    a1 = init_lora_a_svd(w0, r=16, method="milora_zero", top_k=32, seed=42)
    a2 = init_lora_a_svd(w0, r=16, method="milora_zero", top_k=32, seed=42)
    assert (w0 - w0_snapshot).abs().max().item() == 0.0  # Base-immutable!
    assert (a1 - a2).abs().max().item() == 0.0  # Seed-deterministic!
    assert tuple(a1.shape) == (16, 384)

    # Orthogonality to top-32 right-singular subspace of W_0
    proj_norm = float((a1 @ v_top_32.t()).norm().item())
    assert proj_norm < 1e-4, f"milora_zero not orthogonal to top-k subspace: {proj_norm}"

    # Row norms match Kaiming (1/sqrt(3)) and rows are mutually orthogonal
    gram = a1 @ a1.t()
    expected_gram = tp.eye(16) * (1.0 / 3.0)
    assert (gram - expected_gram).abs().max().item() < 1e-5

    # 2. pissa_zero aligns with top-r right-singular subspace
    a_pissa = init_lora_a_svd(w0, r=16, method="pissa_zero", seed=42)
    assert (w0 - w0_snapshot).abs().max().item() == 0.0
    a_pissa_unit = a_pissa * math.sqrt(3.0)
    top16_energy = float(((a_pissa_unit @ vh_exact[:16].t()) ** 2).sum().item())
    assert top16_energy > 15.99, (
        f"pissa_zero should span top-16 right singular vectors, got {top16_energy}"
    )

    # 3. Full inject_lora step-0 perturbation is strictly zero
    model = _ToyBlock(128, 96, 128)
    w_q_orig = model.q_proj.weight.detach().clone()
    x = tp.randn(8, 128)
    y_base = model(x).detach()
    cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=("q_proj", "o_proj"),
        use_rslora=True,
        init_method="milora_zero",
        milora_top_k=64,
    )
    inject_lora(model, cfg)
    assert (model.q_proj.base.weight - w_q_orig).abs().max().item() == 0.0
    assert (model(x) - y_base).abs().max().item() == 0.0

    # 4. Small-matrix clamping (milora_top_k=64 on 24x32 matrix with r=8 -> clamps cleanly)
    w_small = tp.randn(24, 32)
    a_small = init_lora_a_svd(w_small, r=8, method="milora_zero", top_k=64, seed=7)
    assert tuple(a_small.shape) == (8, 32)
    assert not bool(tp.isnan(a_small).any())


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required for large-matrix speed check")
def test_milora_zero_cuda_large_matrix_orthogonality_and_speed() -> None:
    tp.manual_seed(99)
    # 2048 x 4096 BF16 weight (representative of 27B projections)
    u, _ = tp.linalg.qr(tp.randn(2048, 80, device="cuda"))
    v, _ = tp.linalg.qr(tp.randn(4096, 80, device="cuda"))
    s_hi = tp.linspace(30.0, 10.0, 64, device="cuda")
    s_lo = tp.linspace(1.0, 0.2, 16, device="cuda")
    s = tp.cat((s_hi, s_lo))
    w_bf16 = ((u * s.unsqueeze(0)) @ v.t()).to(tp.bfloat16)
    v_top_64 = v[:, :64].t().float()

    # Warmup
    _ = init_lora_a_svd(w_bf16, r=16, method="milora_zero", top_k=64, seed=1)
    tp.cuda.synchronize()

    t0 = time.perf_counter()
    a_bf16 = init_lora_a_svd(w_bf16, r=16, method="milora_zero", top_k=64, seed=42)
    tp.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert a_bf16.dtype == tp.bfloat16
    assert a_bf16.device.type == "cuda"
    # Note: BF16 cast introduces ~1e-3 rounding; verify randomized basis itself is < 1e-4
    q_top = compute_top_right_singular_basis(w_bf16, 64, seed=42)
    orth_err_f32 = float((a_bf16.float() @ q_top.t()).norm().item())
    assert orth_err_f32 < 2e-2  # BF16 quantization floor
    # Verify FP32 weight achieves < 1e-4 exact orthogonality
    w_f32 = (u * s.unsqueeze(0)) @ v.t()
    a_f32 = init_lora_a_svd(w_f32, r=16, method="milora_zero", top_k=64, seed=42)
    proj_f32 = float((a_f32 @ v_top_64.t()).norm().item())
    assert proj_f32 < 1e-4, f"CUDA FP32 milora_zero orthogonality error {proj_f32}"
    assert elapsed_ms < 500.0, f"milora_zero too slow on 2048x4096 CUDA: {elapsed_ms:.1f}ms"


def _write_synthetic_adapter(
    directory: Path,
    delta_q: tp.Tensor,
    delta_o: tp.Tensor,
    *,
    r: int = 8,
    lora_alpha: int | None = None,
    use_rslora: bool = True,
) -> None:
    """Factor exact low-rank deltas into a standard LoRA adapter directory."""
    directory.mkdir(parents=True, exist_ok=True)
    alpha = r if lora_alpha is None else int(lora_alpha)
    scaling = alpha / math.sqrt(r) if use_rslora else float(alpha) / float(r)
    state: dict[str, tp.Tensor] = {}
    for name, delta in (("q_proj", delta_q), ("o_proj", delta_o)):
        u, s, vh = tp.linalg.svd(delta.float(), full_matrices=False)
        sr = (s[:r] / scaling).clamp(min=0.0).sqrt()
        b = (u[:, :r] * sr.unsqueeze(0)).contiguous()
        a = (sr.unsqueeze(1) * vh[:r, :]).contiguous()
        state[f"{name}.lora_A.default.weight"] = a
        state[f"{name}.lora_B.default.weight"] = b
    cfg = {
        "peft_type": "LORA",
        "r": r,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": ["q_proj", "o_proj"],
        "use_rslora": use_rslora,
    }
    (directory / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tp.save(state, directory / "adapter_model.safetensors")


def test_ties_and_dare_ties_non_interference_conflict_and_roundtrip(tmp_path: Path) -> None:
    tp.manual_seed(55)
    # 1. Orthogonal/disjoint support adapters: TIES preserves BOTH without interference!
    dq1 = tp.zeros(48, 32)
    dq1[:24, :16] = tp.randn(24, 4) @ tp.randn(4, 16) * 0.2
    do1 = tp.zeros(32, 48)
    do1[:16, :24] = tp.randn(16, 4) @ tp.randn(4, 24) * 0.2

    dq2 = tp.zeros(48, 32)
    dq2[24:, 16:] = tp.randn(24, 4) @ tp.randn(4, 16) * 0.2
    do2 = tp.zeros(32, 48)
    do2[16:, 24:] = tp.randn(16, 4) @ tp.randn(4, 24) * 0.2

    a1_dir = tmp_path / "a1"
    a2_dir = tmp_path / "a2"
    _write_synthetic_adapter(a1_dir, dq1, do1, r=4, use_rslora=True)
    _write_synthetic_adapter(a2_dir, dq2, do2, r=4, use_rslora=True)

    ties_out = tmp_path / "merged_ties"
    tel_ties = merge_lora_adapters(
        [a1_dir, a2_dir],
        [1.0, 0.5],
        ties_out,
        method="ties",
        density=1.0,
        target_rank=8,
    )
    assert tel_ties["merged_modules"] == 2
    assert tel_ties["retained_energy_ratio"] > 0.999
    assert (ties_out / "adapter_config.json").is_file()
    assert (ties_out / "adapter_model.safetensors").is_file()
    assert (ties_out / "merge_telemetry.json").is_file()

    # Load merged adapter into a model and verify exact combined delta (dq1 + 0.5 * dq2)
    model_base = _ToyBlock(32, 48, 32)
    x = tp.randn(4, 32)
    w_q0 = model_base.q_proj.weight.detach().clone()
    w_o0 = model_base.o_proj.weight.detach().clone()
    expected_y = (x @ (w_q0 + dq1 + 0.5 * dq2).t()) @ (w_o0 + do1 + 0.5 * do2).t()

    state_loaded = load_lora(model_base, ties_out)
    assert state_loaded.config.r == 8
    assert state_loaded.config.use_rslora is True
    assert (model_base(x) - expected_y).abs().max().item() < 1e-4

    # 2. Sign conflict resolution: strong +adapter vs weak -adapter -> majority sign wins
    dq_pos = tp.ones(48, 32) * 0.4
    do_pos = tp.ones(32, 48) * 0.4
    dq_neg = tp.ones(48, 32) * -0.1
    do_neg = tp.ones(32, 48) * -0.1
    c1_dir = tmp_path / "c1"
    c2_dir = tmp_path / "c2"
    _write_synthetic_adapter(c1_dir, dq_pos, do_pos, r=2, use_rslora=False)
    _write_synthetic_adapter(c2_dir, dq_neg, do_neg, r=2, use_rslora=False)

    conflict_out = tmp_path / "merged_conflict"
    tel_c = merge_lora_adapters(
        [c1_dir, c2_dir],
        [1.0, 1.0],
        conflict_out,
        method="ties",
        density=1.0,
        target_rank=2,
    )
    assert tel_c["cosine_conflict_rate"] == 1.0
    assert tel_c["sign_conflict_rate"] > 0.4
    # Reconstructed delta should equal +0.4 (not 0.4 - 0.1 = 0.3) because opposing sign is dropped
    c_weights = tp.load(conflict_out / "adapter_model.safetensors", map_location="cpu")
    c_cfg = json.loads((conflict_out / "adapter_config.json").read_text(encoding="utf-8"))
    c_scale = c_cfg["lora_alpha"] / c_cfg["r"]
    rec_dq = (
        c_weights["q_proj.lora_B.default.weight"] @ c_weights["q_proj.lora_A.default.weight"]
    ) * c_scale
    assert (rec_dq - dq_pos).abs().max().item() < 1e-4

    # 3. DARE-TIES with anchor_index=0 preserves primary adapter 100% when secondary is zero
    z_dir = tmp_path / "z2"
    _write_synthetic_adapter(z_dir, tp.zeros(48, 32), tp.zeros(32, 48), r=4, use_rslora=True)
    dare_out = tmp_path / "merged_dare_anchor"
    tel_d = merge_lora_adapters(
        [a1_dir, z_dir],
        [1.0, 0.5],
        dare_out,
        method="dare_ties",
        density=0.25,
        anchor_index=0,
        target_rank=4,
        seed=42,
    )
    assert tel_d["anchor_index"] == 0
    d_weights = tp.load(dare_out / "adapter_model.safetensors", map_location="cpu")
    d_cfg = json.loads((dare_out / "adapter_config.json").read_text(encoding="utf-8"))
    d_scale = d_cfg["lora_alpha"] / math.sqrt(d_cfg["r"])
    rec_anchor_q = (
        d_weights["q_proj.lora_B.default.weight"] @ d_weights["q_proj.lora_A.default.weight"]
    ) * d_scale
    assert (rec_anchor_q - dq1).abs().max().item() < 1e-4

    # 4. CLI smoke test
    cli_out = tmp_path / "cli_out"
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "megatrain.lora.adapter_merge",
            "--adapters",
            str(a1_dir),
            str(a2_dir),
            "--weights",
            "1.0",
            "0.4",
            "--output",
            str(cli_out),
            "--method",
            "dare_ties",
            "--density",
            "0.5",
            "--anchor-index",
            "0",
            "--target-rank",
            "8",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(res.stdout)
    assert payload["method"] == "dare_ties"
    assert (cli_out / "adapter_model.safetensors").is_file()
    assert (cli_out / "adapter_config.json").is_file()
    assert (cli_out / "merge_telemetry.json").is_file()


def test_randomized_truncated_svd_large_rectangular_accuracy() -> None:
    """Verify randomized truncated SVD matches exact top-r reconstruction on large shapes."""
    from megatrain.lora.adapter_merge import _truncated_svd

    tp.manual_seed(321)
    for out_dim, in_dim in ((256, 192), (192, 256)):
        u_true, _ = tp.linalg.qr(tp.randn(out_dim, 24))
        v_true, _ = tp.linalg.qr(tp.randn(in_dim, 24))
        s_true = tp.cat((tp.linspace(12.0, 2.0, 16), tp.linspace(0.2, 0.05, 8)))
        mat = (u_true * s_true.unsqueeze(0)) @ v_true.t()

        u_r, s_r, vh_r, energy_ratio = _truncated_svd(mat, 16, oversample=16, n_iter=2, seed=42)
        assert tuple(u_r.shape) == (out_dim, 16)
        assert tuple(s_r.shape) == (16,)
        assert tuple(vh_r.shape) == (16, in_dim)

        exact_top16 = (u_true[:, :16] * s_true[:16].unsqueeze(0)) @ v_true[:, :16].t()
        rec_top16 = (u_r * s_r.unsqueeze(0)) @ vh_r
        rel_err = float((rec_top16 - exact_top16).norm().item() / exact_top16.norm().item())
        assert rel_err < 1e-4, f"randomized SVD mismatch for {(out_dim, in_dim)}: {rel_err}"

        exact_ratio = float((s_true[:16] ** 2).sum().item() / (s_true**2).sum().item())
        assert abs(energy_ratio - exact_ratio) < 1e-4

        # Zero matrix short-circuit returns finite zeros with energy_ratio == 1.0
        uz, sz, vhz, ez = _truncated_svd(tp.zeros(out_dim, in_dim), 16)
        assert ez == 1.0
        assert float(sz.abs().max().item()) == 0.0
        assert tuple(uz.shape) == (out_dim, 16) and tuple(vhz.shape) == (16, in_dim)


def test_merge_preserves_anchor_lora_alpha_and_rslora_scaling(tmp_path: Path) -> None:
    """Regression: r=16, lora_alpha=8, use_rslora=True (scaling=2.0) preserves alpha & delta."""
    tp.manual_seed(77)
    dq1 = tp.randn(48, 8) @ tp.randn(8, 32) * 0.05
    do1 = tp.randn(32, 8) @ tp.randn(8, 48) * 0.05
    dq2 = tp.zeros(48, 32)
    do2 = tp.zeros(32, 48)

    anchor_dir = tmp_path / "anchor_r16_a8"
    other_dir = tmp_path / "other_r16_a16"
    _write_synthetic_adapter(anchor_dir, dq1, do1, r=16, lora_alpha=8, use_rslora=True)
    _write_synthetic_adapter(other_dir, dq2, do2, r=16, lora_alpha=16, use_rslora=False)

    merged_dir = tmp_path / "merged_r16_a8"
    tel = merge_lora_adapters(
        [anchor_dir, other_dir],
        [1.0, 0.5],
        merged_dir,
        method="dare_ties",
        density=0.5,
        anchor_index=0,
        target_rank=16,
        seed=42,
    )
    cfg = json.loads((merged_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg["r"] == 16
    assert cfg["lora_alpha"] == 8
    assert cfg["use_rslora"] is True
    assert math.isclose(tel["scaling"], 2.0, rel_tol=1e-6)

    # Exact delta reconstruction under anchor scaling=2.0 (< 1e-4)
    w = tp.load(merged_dir / "adapter_model.safetensors", map_location="cpu")
    scale = cfg["lora_alpha"] / math.sqrt(cfg["r"])
    rec_dq = (w["q_proj.lora_B.default.weight"] @ w["q_proj.lora_A.default.weight"]) * scale
    rec_do = (w["o_proj.lora_B.default.weight"] @ w["o_proj.lora_A.default.weight"]) * scale
    assert (rec_dq - dq1).abs().max().item() < 1e-4
    assert (rec_do - do1).abs().max().item() < 1e-4

    # Full load_lora round-trip into a fresh model preserves exact forward output
    model = _ToyBlock(32, 48, 32)
    x = tp.randn(4, 32)
    w_q0 = model.q_proj.weight.detach().clone()
    w_o0 = model.o_proj.weight.detach().clone()
    expected = (x @ (w_q0 + dq1).t()) @ (w_o0 + do1).t()
    state = load_lora(model, merged_dir)
    assert state.config.r == 16
    assert state.config.lora_alpha == 8
    assert state.config.use_rslora is True
    assert math.isclose(state.config.scaling, 2.0, rel_tol=1e-6)
    assert (model(x) - expected).abs().max().item() < 1e-4


def test_lora_state_merged_context_exact_restore_and_exception_safety() -> None:
    """Verify LoRAState.merged() unwraps for fast inference and restores weights cleanly."""
    tp.manual_seed(2026)
    model = _ToyBlock(64, 96, 64)
    w_q0 = model.q_proj.weight.detach().clone()
    w_o0 = model.o_proj.weight.detach().clone()
    cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=("q_proj", "o_proj"),
        use_rslora=True,
        init_method="milora_zero",
        milora_top_k=16,
    )
    state = inject_lora(model, cfg)
    for layer in state.layers.values():
        layer.lora_B.data = tp.randn_like(layer.lora_B.data) * 0.08

    q_param_a = state.layers["q_proj"].lora_A
    q_param_b = state.layers["q_proj"].lora_B
    x = tp.randn(4, 64)
    with tp.no_grad():
        y_expected = model(x).detach()

    # 1. exact_restore=True: unwraps to nn.Linear inside block, bit-for-bit restore on exit.
    with state.merged(exact_restore=True):
        assert isinstance(model.q_proj, nn.Linear)
        assert not isinstance(model.q_proj, LoRALinear)
        assert isinstance(model.o_proj, nn.Linear)
        with tp.no_grad():
            y_merged = model(x).detach()
        assert (y_merged - y_expected).abs().max().item() < 1e-5

        # Re-entrant nested merged() must be a clean no-op (must not double-add delta).
        with state.merged(exact_restore=True):
            with tp.no_grad():
                y_nested = model(x).detach()
            assert (y_nested - y_expected).abs().max().item() < 1e-5

    assert isinstance(model.q_proj, LoRALinear)
    assert isinstance(model.o_proj, LoRALinear)
    assert model.q_proj.lora_A is q_param_a
    assert model.q_proj.lora_B is q_param_b
    assert (model.q_proj.base.weight - w_q0).abs().max().item() == 0.0
    assert (model.o_proj.base.weight - w_o0).abs().max().item() == 0.0
    with tp.no_grad():
        assert (model(x) - y_expected).abs().max().item() < 1e-5

    # 2. Exception safety: failing inside merged() still restores wrappers and base weights.
    with pytest.raises(RuntimeError, match="boom"), state.merged(exact_restore=True):
        assert isinstance(model.q_proj, nn.Linear)
        raise RuntimeError("boom")
    assert isinstance(model.q_proj, LoRALinear)
    assert (model.q_proj.base.weight - w_q0).abs().max().item() == 0.0
    assert (model.o_proj.base.weight - w_o0).abs().max().item() == 0.0

    # 3. exact_restore=False: merges/unwraps without CPU snapshot and subtracts back on exit.
    with state.merged(exact_restore=False):
        assert isinstance(model.q_proj, nn.Linear)
        with tp.no_grad():
            assert (model(x) - y_expected).abs().max().item() < 1e-5
    assert isinstance(model.q_proj, LoRALinear)
    assert (model.q_proj.base.weight - w_q0).abs().max().item() < 1e-5
    assert (model.o_proj.base.weight - w_o0).abs().max().item() < 1e-5


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required for BF16 merged() check")
def test_lora_state_merged_cuda_bf16_exact_restore() -> None:
    """Verify BF16 CUDA LoRAState.merged(exact_restore=True) restores weights bit-for-bit."""
    tp.manual_seed(404)
    model = _ToyBlock(64, 96, 64, device="cuda", dtype=tp.bfloat16)
    w_q0 = model.q_proj.weight.detach().clone()
    cfg = LoraConfig(
        r=16,
        lora_alpha=16,
        target_modules=("q_proj", "o_proj"),
        use_rslora=True,
        init_method="milora_zero",
        milora_top_k=16,
    )
    state = inject_lora(model, cfg)
    for layer in state.layers.values():
        layer.lora_B.data = (tp.randn_like(layer.lora_B.data.float()) * 0.05).to(tp.bfloat16)

    x = tp.randn(4, 64, device="cuda", dtype=tp.bfloat16)
    with tp.no_grad():
        y_ref = model(x).detach()
    with state.merged(exact_restore=True):
        assert isinstance(model.q_proj, nn.Linear)
        with tp.no_grad():
            y_merged = model(x).detach()
        assert (y_merged.float() - y_ref.float()).abs().max().item() < 5e-2
    assert isinstance(model.q_proj, LoRALinear)
    assert (model.q_proj.base.weight - w_q0).abs().max().item() == 0.0


def test_load_lora_strict_scaling_and_verify_adapter_scaling(tmp_path: Path) -> None:
    """Verify load_lora auto-reads adapter_config.json and verify_adapter_scaling catches drift."""
    tp.manual_seed(91)
    adapter_dir = tmp_path / "r32_a16_rslora"
    model = _ToyBlock(64, 96, 64)
    w_q0 = model.q_proj.weight.detach().clone()
    w_o0 = model.o_proj.weight.detach().clone()
    cfg = LoraConfig(
        r=32,
        lora_alpha=16,
        target_modules=("q_proj", "o_proj"),
        use_rslora=True,
        init_method="milora_zero",
        milora_top_k=16,
    )
    state = inject_lora(model, cfg)
    for layer in state.layers.values():
        layer.lora_B.data = tp.randn_like(layer.lora_B.data) * 0.03
    state.export(adapter_dir)

    expected_scaling = 16.0 / math.sqrt(32.0)
    verified = verify_adapter_scaling(state, adapter_dir)
    assert math.isclose(verified, expected_scaling, rel_tol=0.0, abs_tol=1e-12)

    # Fresh model auto-reads r=32, lora_alpha=16, use_rslora=True, target_modules, init_method.
    fresh = _ToyBlock(64, 96, 64)
    fresh.q_proj.weight.data = w_q0.clone()
    fresh.o_proj.weight.data = w_o0.clone()
    loaded = load_lora(fresh, adapter_dir, strict_scaling=True)
    assert loaded.config.r == 32
    assert loaded.config.lora_alpha == 16
    assert loaded.config.use_rslora is True
    assert loaded.config.init_method == "milora_zero"
    assert loaded.config.target_modules == ("q_proj", "o_proj")
    assert math.isclose(verify_adapter_scaling(loaded, adapter_dir), expected_scaling, abs_tol=1e-9)

    x = tp.randn(4, 64)
    with tp.no_grad():
        assert (fresh(x) - model(x)).abs().max().item() < 1e-5

    # Tampering with a single layer's scaling by > 1e-6 raises LoRAError.
    loaded.layers["q_proj"].scaling = expected_scaling + 5e-6
    with pytest.raises(LoRAError, match="adapter scaling mismatch"):
        verify_adapter_scaling(loaded, adapter_dir)

    # Pre-injected model with mismatched scaling fails under strict_scaling=True.
    mismatched = _ToyBlock(64, 96, 64)
    inject_lora(
        mismatched,
        LoraConfig(
            r=32,
            lora_alpha=32,  # wrong alpha (scaling=5.656 vs 2.828)
            target_modules=("q_proj", "o_proj"),
            use_rslora=True,
        ),
    )
    with pytest.raises(LoRAError, match="adapter scaling mismatch"):
        load_lora(mismatched, adapter_dir, strict_scaling=True)

    # Non-strict mode skips the strict_scaling invariant check.
    relaxed = load_lora(mismatched, adapter_dir, strict_scaling=False)
    assert set(relaxed.layers) == {"q_proj", "o_proj"}

    # Pre-injected model with matching scaling reloads cleanly under strict_scaling=True.
    matching = _ToyBlock(64, 96, 64)
    matching.q_proj.weight.data = w_q0.clone()
    matching.o_proj.weight.data = w_o0.clone()
    inject_lora(matching, cfg)
    reloaded = load_lora(matching, adapter_dir, strict_scaling=True)
    assert math.isclose(
        verify_adapter_scaling(reloaded, adapter_dir), expected_scaling, abs_tol=1e-9
    )
    with tp.no_grad():
        assert (matching(x) - model(x)).abs().max().item() < 1e-5

    # Missing adapter_config.json raises LoRAError.
    with pytest.raises(LoRAError, match="missing adapter_config.json"):
        verify_adapter_scaling(reloaded, tmp_path / "nonexistent")


def test_frontier_lora_pure_tensorplay_imports() -> None:
    """Ensure frontier LoRA modules stay strictly free of external framework imports."""
    root = Path(__file__).resolve().parents[1] / "src" / "megatrain" / "lora"
    forbidden = ("import " + "torch", "from " + "torch")
    for fname in ("init_svd.py", "adapter_merge.py", "base.py", "dora.py", "merge.py"):
        src = (root / fname).read_text(encoding="utf-8")
        for tok in forbidden:
            assert tok not in src, f"forbidden external import found in {fname}"
