# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for next-gen CUA 2.0 interleaved multimodal SFT data, manifest locks, & loss."""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest
import tensorplay as tp
from megainfer.contracts.cua import CoordinateSpaceSpec, CUAConfigError, ScreenGeometry

from megatrain.cua_data import (
    CUAEpisodeSample,
    CUATurn,
    collate_cua_episodes,
    jitter_screen_geometry,
    load_cua_jsonl,
)
from megatrain.models.generic_cua import (
    cua_coord_spec_manifest_payload,
    cua_sft_loss,
    verify_cua_coord_spec_manifest,
)


def test_megatrain_cua_ssot_isolation() -> None:
    code = (
        "import sys; "
        "import megatrain; "
        "assert 'megainfer' not in sys.modules; "
        "from megatrain.models import cua_sft_loss, CoordinateSpaceSpec; "
        "assert 'megainfer.runtime' not in sys.modules; "
        "assert 'fastapi' not in sys.modules; "
        "assert 'playwright' not in sys.modules; "
        "assert 'pyautogui' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_collate_sliding_visual_window_and_mask_invariants() -> None:
    coord = CoordinateSpaceSpec(mode="normalized_1000", screen=ScreenGeometry(1280, 720))
    turns = [
        CUATurn(
            turn_id=i,
            visual_tokens=[900 + i, 910 + i],
            observation_tokens=[50 + i],
            assistant_tokens=[10 + i, 20 + i, 30 + i],
            grid_hw=(2, 1),
            content_hash=f"hash-{i}",
            coord_token_offsets=(1,),
        )
        for i in range(4)
    ]
    sample = CUAEpisodeSample(prompt_tokens=[1, 2, 3], turns=turns, coord_spec=coord)

    batch = collate_cua_episodes(
        [sample],
        max_active_frames=2,
        pin_initial_frame=True,
        coord_token_weight=2.5,
    )
    assert batch.size == 1
    atts = batch.attachments[0]
    assert len(atts) == 4
    # Turn 0 pinned, turns 1 & 2 evicted, turn 3 active
    assert [a.evicted for a in atts] == [False, True, True, False]

    # Visual tokens and observation tokens must NEVER have loss_mask == 1
    mod = batch.modality_mask[0].tolist()
    lm = batch.loss_mask[0].tolist()
    cw = batch.coord_weight_mask[0].tolist()
    assert sum(mod) == 4  # 2 active frames * 2 visual tokens
    assert all(mask_val == 0.0 for m, mask_val in zip(mod, lm, strict=True) if m == 1)
    assert sum(lm) == 12.0  # 4 turns * 3 assistant tokens
    assert cw.count(2.5) == 4


def test_cua_sft_loss_zero_grad_on_visual_and_obs_tokens() -> None:
    coord = CoordinateSpaceSpec(mode="normalized_1000", screen=ScreenGeometry(1000, 1000))
    sample = CUAEpisodeSample(
        prompt_tokens=[1, 2],
        turns=[
            CUATurn(
                turn_id=0,
                visual_tokens=[30, 31],
                observation_tokens=[40],
                assistant_tokens=[5, 6, 7],
                coord_token_offsets=(1,),
            )
        ],
        coord_spec=coord,
    )
    batch = collate_cua_episodes([sample], coord_token_weight=3.0)
    # Sequence layout: [prompt(2), visual(2), obs(1), asst(3)] -> len=8
    vocab = 64
    logits = tp.randn((1, 8, vocab), requires_grad=True)
    loss, diag = cua_sft_loss(logits, batch)
    assert float(loss.item()) > 0.0
    assert float(diag["cua/trainable_tokens"].item()) == 3.0
    assert float(diag["cua/visual_tokens"].item()) == 2.0

    loss.backward()
    grad = logits.grad
    assert grad is not None
    # Shifted targets at t -> logits at t-1.
    # Assistant tokens sit at indices 5, 6, 7 -> gradients live ONLY on logits[0, 4:7, :]!
    # Positions 0, 1, 2, 3 (predicting prompt[1], visual[0], visual[1], obs[0]) and 7 must be 0.
    for pos in (0, 1, 2, 3, 7):
        assert float(grad[0, pos].abs().max().item()) == 0.0
    for pos in (4, 5, 6):
        assert float(grad[0, pos].abs().max().item()) > 0.0


def test_resolution_jitter_jsonl_and_manifest_lock(tmp_path: Path) -> None:
    base = ScreenGeometry(width=1920, height=1080, smart_resize_factor=28)
    jittered = jitter_screen_geometry(base, scale_range=(0.8, 1.2), rng=random.Random(42))
    assert jittered.width % 28 == 0 and jittered.height % 28 == 0

    coord = CoordinateSpaceSpec(mode="normalized_1000", screen=base)
    manifest = cua_coord_spec_manifest_payload(coord)
    restored = verify_cua_coord_spec_manifest(manifest)
    assert restored.digest() == coord.digest()

    bad_manifest = {"cua_coord_spec": dict(manifest["cua_coord_spec"], mode="native_pixels")}
    with pytest.raises(CUAConfigError, match="digest mismatch"):
        verify_cua_coord_spec_manifest(bad_manifest)

    shard = tmp_path / "cua_shard.jsonl"
    record = {
        "prompt_tokens": [1, 2, 3],
        "coord_spec": coord.to_dict(),
        "source": "grounding",
        "weight": 1.5,
        "turns": [
            {
                "turn_id": 0,
                "visual_tokens": [100, 101],
                "observation_tokens": [10],
                "assistant_tokens": [20, 21],
                "coord_token_offsets": [0],
                "action_kind": "click",
            }
        ],
    }
    shard.write_text(json.dumps(record) + "\n", encoding="utf-8")
    loaded = load_cua_jsonl(shard)
    assert len(loaded) == 1
    assert loaded[0].source == "grounding"
    assert loaded[0].coord_spec.digest() == coord.digest()
