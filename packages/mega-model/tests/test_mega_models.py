# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for mega_spec pure-Python contracts and mega_models modules."""

from __future__ import annotations

import subprocess
import sys

import tensorplay as tp


def test_mega_spec_has_zero_runtime_imports() -> None:
    """mega_spec must remain pure Python stdlib with zero tensorplay/runtime imports."""
    code = (
        "import sys, mega_spec; "
        "assert 'tensorplay' not in sys.modules; "
        "assert 'megainfer' not in sys.modules; "
        "assert 'megatrain' not in sys.modules; "
        "assert 'megarl' not in sys.modules; "
        "assert 'triton' not in sys.modules; "
        "print('OK')"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert out.strip() == "OK"


def test_universal_vision_tower_5d_conv3d_vit() -> None:
    """UniversalVisionTower supports 5D Conv3d weights and both 4D/5D inputs."""
    from mega_models.vision import UniversalVisionTower
    from mega_spec.multimodal import VisionTowerGeometry

    geom = VisionTowerGeometry(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        patch_size=4,
        image_size=16,
        text_hidden_size=48,
        num_channels=3,
        temporal_patch_size=2,
        spatial_merge_size=2,
        projector_type="mlp_gelu",
        projector_hidden_size=48,
        vision_prefix="visual.",
        projector_prefix="visual.merger.",
    )
    tower = UniversalVisionTower(geom, device="cpu", dtype=tp.float32, requires_grad=False)

    # Load 5D Conv3d patch_embed weight [D, C, T_p, P, P] and mismatched pos_embed length
    conv3d_w = tp.randn((32, 3, 2, 4, 4), dtype=tp.float32) * 0.02
    pos_w = tp.randn((25, 32), dtype=tp.float32) * 0.02
    loaded = tower.load_hf_tensors(
        {
            "visual.patch_embed.proj.weight": conv3d_w,
            "visual.pos_embed.weight": pos_w,
        }
    )
    assert loaded >= 2
    assert tuple(tower.position_embedding.weight.shape) == (25, 32)

    # 4D image input [B, C, H, W] auto-expands along temporal_patch_size=2
    img = tp.randn((1, 3, 16, 16), dtype=tp.float32)
    feats_4d = tower.forward_features(img)
    assert tuple(feats_4d["patch_tokens"].shape) == (1, 16, 32)

    # 5D video input [B, C, T, H, W] with odd T=3 pads cleanly to 2 temporal groups
    vid = tp.randn((1, 3, 3, 16, 16), dtype=tp.float32)
    feats_5d = tower.forward_features(vid)
    assert tuple(feats_5d["patch_tokens"].shape) == (2, 16, 32)

    # Packed VisionPipeline forward
    packed = tp.randn((16, 3 * 2 * 4 * 4), dtype=tp.float32)
    grid = tp.tensor([[1, 4, 4]], dtype=tp.int64)
    out = tower.encode_images(packed, grid)
    assert tuple(out.shape) == (4, 48)


def test_mega_models_subpackages_import_and_forward() -> None:
    """Smoke-test all mega_models subpackages on CPU with zero serving imports."""
    # RotaryCache
    from types import SimpleNamespace

    from mega_models.diffusion import UniversalDiTModel, UniversalUNet2D
    from mega_models.embodied import AsymmetricActorCritic
    from mega_models.llm import (
        GatedDeltaNet,
        GatedRMSNorm,
        KimiDeltaAttention,
        RotaryCache,
        dequantize_fp8_blockwise,
    )
    from mega_models.physics import UniversalNeuralOperator
    from mega_spec.diffusion import DiTGeometry, UNet2DGeometry
    from mega_spec.embodied import LocomotionPolicyGeometry
    from mega_spec.physics import NeuralOperatorGeometry, PhysicalFieldSpec

    rotary = RotaryCache(
        SimpleNamespace(head_dim=16, max_position_embeddings=64, rope_theta=10000.0),
        device="cpu",
    )
    q = tp.randn((2, 4, 8, 16), dtype=tp.float32)
    k = tp.randn((2, 4, 8, 16), dtype=tp.float32)
    pos = tp.arange(8, dtype=tp.int64).unsqueeze(0).expand(2, 8)
    q2, k2 = rotary.apply_qk(q, k, pos)
    assert tuple(q2.shape) == tuple(q.shape) and tuple(k2.shape) == tuple(k.shape)
    assert callable(dequantize_fp8_blockwise)

    # Linear-attention LLM modules
    g_norm = GatedRMSNorm(8, activation="silu")
    assert tuple(g_norm(tp.randn((1, 4, 8)), tp.randn((1, 4, 8))).shape) == (1, 4, 8)
    gdn = GatedDeltaNet(hidden_size=32, num_v_heads=4, num_k_heads=2, head_k_dim=8, head_v_dim=8)
    assert tuple(gdn(tp.randn((1, 6, 32))).shape) == (1, 6, 32)
    kda = KimiDeltaAttention(hidden_size=32, num_heads=4, head_dim=8)
    assert tuple(kda(tp.randn((1, 6, 32))).shape) == (1, 6, 32)

    # DiT
    dit = UniversalDiTModel(
        DiTGeometry(
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            in_channels=8,
            out_channels=8,
            cond_dim=16,
        ),
        device="cpu",
        dtype=tp.float32,
    )
    x = tp.randn((1, 4, 8), dtype=tp.float32)
    t = tp.tensor([0.5], dtype=tp.float32)
    assert tuple(dit(x, t).shape) == (1, 4, 8)

    # UNet2D
    unet = UniversalUNet2D(
        UNet2DGeometry(
            in_channels=4,
            out_channels=4,
            block_out_channels=(16, 32),
            layers_per_block=1,
            down_block_types=("DownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "UpBlock2D"),
            norm_num_groups=8,
            attention_head_dim=8,
        )
    )
    assert tuple(unet(tp.randn((1, 4, 8, 8)), tp.tensor([10])).shape) == (1, 4, 8, 8)

    # Locomotion actor-critic
    actor = AsymmetricActorCritic(
        LocomotionPolicyGeometry(
            actor_obs_dim=8,
            critic_obs_dim=12,
            action_dim=4,
            actor_hidden_dims=(16,),
            critic_hidden_dims=(16,),
        ),
        device="cpu",
        dtype=tp.float32,
    )
    assert tuple(actor.act_inference(tp.randn((2, 8))).shape) == (2, 4)

    # Physics neural operator
    phys = UniversalNeuralOperator(
        NeuralOperatorGeometry(
            coord_dim=2,
            in_channels=2,
            out_channels=2,
            hidden_dim=16,
            num_layers=1,
            num_heads=4,
            num_slices=4,
        ),
        device="cpu",
        dtype=tp.float32,
    )
    coords = tp.randn((1, 8, 2), dtype=tp.float32)
    fields = tp.randn((1, 8, 2), dtype=tp.float32)
    assert tuple(phys(coords, fields).shape) == (1, 8, 2)
    assert PhysicalFieldSpec(field_names=("u", "v")).num_channels == 2
