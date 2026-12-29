# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""SSOT & end-to-end training tests for megaTrain's VLA and World-Model entrypoints."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import tensorplay as tp
from mega_spec.diffusion import DiTGeometry
from mega_spec.embodied import (
    ActionSpaceSpec,
    EmbodiedConfigError,
    JEPAGeometry,
    ProprioSpec,
    VLAGeometry,
    WorldModelGeometry,
)

from megatrain import BaseTrainer, TrainerConfig
from megatrain.embodied_data import (
    EmbodiedSample,
    collate_embodied,
    compute_embodiment_norm_stats,
    load_embodied_jsonl,
)
from megatrain.models.generic_vla import (
    ActionChunkBatchAdapter,
    GenericJEPAForTraining,
    GenericVLAForTraining,
    GenericWorldModelForTraining,
    embodiment_stats_manifest_payload,
    jepa_world_model_loss,
    verify_embodiment_stats_manifest,
    vla_flow_loss,
    vla_trainer_forward,
    vla_trainer_loss,
    world_model_flow_loss,
)


def test_generic_vla_imports_stay_isolated_from_serving_runtime() -> None:
    """Importing megatrain VLA modules never pulls serving runtime or robotics SDKs."""
    code = (
        "import sys; "
        "import megatrain.models.generic_vla as mv; "
        "import megatrain.embodied_data as ed; "
        "forbidden = ('megainfer.runtime', 'megainfer.gateway', 'fastapi', 'triton', 'lerobot'); "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'unexpected imports: {loaded}'; "
        "assert mv.GenericVLAForTraining is mv.UniversalVLAModel"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_multi_embodiment_collation_norm_stats_and_vla_training_step(tmp_path: Path) -> None:
    raw_samples = [
        EmbodiedSample(
            proprio=[0.1, 0.2, 0.3, 0.4],
            actions=[[float(t) * 0.1, -0.2, 0.5, 1.0] for t in range(6)],
            embodiment_id="so101",
            embodiment_idx=0,
            text_context=[[0.1] * 32 for _ in range(3)],
            delay_steps=1,
        ),
        EmbodiedSample(
            proprio=[0.5, -0.1, 0.2, 0.8, 0.9, 1.0],
            actions=[[0.2, 0.3, -0.1, 0.0, 0.4, 0.6] for _ in range(6)],
            embodiment_id="franka",
            embodiment_idx=1,
            text_context=[[0.2] * 32 for _ in range(3)],
            delay_steps=0,
        ),
    ]

    # JSONL serialization roundtrip
    jsonl_path = tmp_path / "episodes.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for s in raw_samples:
            fh.write(
                json.dumps(
                    {
                        "proprio": list(s.proprio),
                        "actions": [list(r) for r in s.actions],
                        "embodiment_id": s.embodiment_id,
                        "embodiment_idx": s.embodiment_idx,
                        "text_context": s.text_context,
                        "delay_steps": s.delay_steps,
                    }
                )
                + "\n"
            )
    loaded = load_embodied_jsonl(jsonl_path)
    assert len(loaded) == 2

    stats_so101 = compute_embodiment_norm_stats(loaded, embodiment_id="so101", mode="mean_std")
    stats_franka = compute_embodiment_norm_stats(loaded, embodiment_id="franka", mode="quantile")

    manifest = embodiment_stats_manifest_payload({"so101": stats_so101, "franka": stats_franka})
    verified = verify_embodiment_stats_manifest(manifest)
    assert verified["so101"].digest() == stats_so101.digest()
    assert verified["franka"].digest() == stats_franka.digest()

    manifest["embodiment_norm_stats"]["so101"]["action_mean"][0] = 42.0
    with pytest.raises(EmbodiedConfigError, match="digest mismatch"):
        verify_embodiment_stats_manifest(manifest)

    batch = collate_embodied(
        loaded,
        max_action_dim=8,
        max_state_dim=8,
        chunk_horizon=6,
        norm_stats={"so101": stats_so101, "franka": stats_franka},
        device="cpu",
        dtype=tp.float32,
    )
    assert batch.proprio.shape == (2, 8)
    assert batch.actions.shape == (2, 6, 8)
    assert batch.action_mask.shape == (2, 6, 8)
    # Row 0 (4 active dims) has zeros in dims [4:8], Row 1 (6 active dims) in [6:8]
    assert batch.action_mask[0, 0, 3].item() == 1.0
    assert batch.action_mask[0, 0, 4].item() == 0.0
    assert batch.action_mask[1, 0, 5].item() == 1.0
    assert batch.action_mask[1, 0, 6].item() == 0.0

    cfg = VLAGeometry(
        action_expert=DiTGeometry(
            modality="action_chunk",
            in_channels=8,
            out_channels=8,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            patch_size=(1,),
            cond_dim=32,
            pooled_cond_dim=32,
        ),
        action_space=ActionSpaceSpec(action_dim=6, max_action_dim=8, chunk_horizon=6),
        proprio=ProprioSpec(state_dim=6, max_state_dim=8),
        prefix_cond_dim=32,
        num_embodiments=2,
    )
    model = GenericVLAForTraining(cfg, device="cpu", dtype=tp.float32)
    opt = tp.optim.AdamW(model.parameters(), lr=1e-3)

    loss, diag = vla_flow_loss(model, batch)
    assert float(loss.item()) > 0.0
    assert 0.0 < float(diag["vla/active_action_ratio"].item()) < 1.0
    opt.zero_grad()
    loss.backward()
    opt.step()

    # Verify VLA also trains cleanly through BaseTrainer with ActionChunkBatchAdapter
    trainer = BaseTrainer(
        model,
        TrainerConfig(
            device="cpu",
            learning_rate=1e-3,
            gradient_accumulation_steps=2,
            amp=False,
        ),
        batch_adapter=ActionChunkBatchAdapter(),
        forward_fn=vla_trainer_forward,
    )
    metrics = trainer.train_step(batch, loss_fn=vla_trainer_loss)
    assert metrics["train/loss"] > 0.0
    assert metrics["train/step"] == 1.0


def test_generic_world_model_training_step() -> None:
    wm_cfg = WorldModelGeometry(
        dit=DiTGeometry(
            modality="world_latent",
            in_channels=8,
            out_channels=8,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            patch_size=(1,),
            cond_dim=32,
            pooled_cond_dim=32,
        ),
        action_dim=4,
        latent_dim=8,
        frame_chunk_size=3,
        context_frames=2,
    )
    wm = GenericWorldModelForTraining(wm_cfg, device="cpu", dtype=tp.float32)
    opt = tp.optim.AdamW(wm.parameters(), lr=1e-3)

    loss, diag = world_model_flow_loss(
        wm,
        context_latents=tp.randn((2, 2, 8), dtype=tp.float32),
        actions=tp.randn((2, 3, 4), dtype=tp.float32),
        target_latents=tp.randn((2, 3, 8), dtype=tp.float32),
        target_reward=tp.tensor([0.0, 1.0], dtype=tp.float32),
        target_done=tp.tensor([0.0, 1.0], dtype=tp.float32),
    )
    assert float(loss.item()) > 0.0
    assert "world_model/total_loss" in diag
    opt.zero_grad()
    loss.backward()
    opt.step()


def test_generic_jepa_world_model_training_step() -> None:
    jepa_cfg = JEPAGeometry(
        latent_dim=8,
        action_dim=4,
        state_dim=6,
        predictor_dim=32,
        predictor_layers=2,
        predictor_heads=4,
        tokens_per_frame=2,
        context_frames=2,
        rollout_steps=2,
    )
    jepa = GenericJEPAForTraining(jepa_cfg, device="cpu", dtype=tp.float32)
    opt = tp.optim.AdamW(jepa.parameters(), lr=1e-3)

    loss, diag = jepa_world_model_loss(
        jepa,
        z_seq=tp.randn((2, 4, 2, 8), dtype=tp.float32),
        actions=tp.randn((2, 3, 4), dtype=tp.float32),
        states=tp.randn((2, 3, 6), dtype=tp.float32),
    )
    assert float(loss.item()) > 0.0
    assert "jepa/tf_loss" in diag and "jepa/rollout_loss" in diag
    opt.zero_grad()
    loss.backward()
    opt.step()
