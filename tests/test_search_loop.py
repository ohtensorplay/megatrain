# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for the kern-train offline search loop & evidence lock."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import tensorplay as tp
import tensorplay.nn as nn
from megainfer.contracts.search import (
    EvidenceError,
    SearchContractError,
    VerificationGate,
)
from tp_observability import MetricRegistry

from megatrain import (
    TrainerConfig,
    TrainingBlackBoxVerifier,
    TrainingRecipeSpace,
    TrainingSearchSession,
    TrainSample,
    collate,
    compute_model_digest,
    detect_hardware_target,
    load_locked_trainer_config,
)
from megatrain.search import main as search_cli_main


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)
        self.proj = nn.Linear(hidden, vocab)

    def forward(self, input_ids: tp.Tensor) -> tp.Tensor:
        return self.proj(self.emb(input_ids))


def _make_batch() -> object:
    samples = [
        TrainSample(token_ids=[1, 2, 3, 4, 5, 6], loss_mask=[0, 1, 1, 1, 1, 1]),
        TrainSample(token_ids=[2, 4, 6, 8, 10, 12], loss_mask=[0, 1, 1, 1, 1, 1]),
    ]
    return collate(samples)


def test_megatrain_search_stays_isolated_from_serving_runtime() -> None:
    code = (
        "import sys\n"
        "import megatrain.search as s\n"
        "for bad in (\n"
        "    'megainfer.runtime', 'megainfer.kernels', 'megainfer.gateway',\n"
        "    'megainfer.models', 'triton', 'fastapi',\n"
        "):\n"
        "    assert bad not in sys.modules, f'leaked {bad}'\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_recipe_space_rejects_invalid_combinations() -> None:
    cpu_space = TrainingRecipeSpace.default(device="cpu")
    with pytest.raises(SearchContractError):
        cpu_space.validate_params({"amp": True})

    cuda_space = TrainingRecipeSpace.default(device="cuda")
    with pytest.raises(SearchContractError):
        cuda_space.validate_params({"compile_policy": False, "compile_dynamic": True})
    valid = cuda_space.enumerate_valid(limit=20)
    assert len(valid) > 1


def test_agent_search_session_verifies_seals_and_reloads_lock(tmp_path: Path) -> None:
    tp.manual_seed(42)

    def factory() -> nn.Module:
        tp.manual_seed(42)
        return _TinyLM()

    seed_model = factory()
    model_digest = compute_model_digest(seed_model)
    hw = detect_hardware_target("cpu", world_size=1)
    space = TrainingRecipeSpace.default(device="cpu")
    base_cfg = TrainerConfig(device="cpu", learning_rate=1e-3, seed=42)
    gate = VerificationGate(max_loss_delta=1e-3, max_grad_norm_rel_diff=1e-2, require_finite=True)

    verifier = TrainingBlackBoxVerifier(
        model_factory=factory,
        batch=_make_batch(),
        base_config=base_cfg,
        space=space,
        hardware=hw,
        model_digest=model_digest,
        workload_signature="tiny_seq6_bs2",
        gate=gate,
        warmup_steps=1,
        measure_steps=2,
    )
    reg = MetricRegistry()
    session = TrainingSearchSession(work_dir=tmp_path / "search", verifier=verifier, registry=reg)

    base_trial = session.record_baseline()
    assert base_trial.passed
    assert base_trial.proposer == "baseline"

    suggestions = session.propose_next(strategy="grid", count=2)
    assert len(suggestions) == 2

    for idx, cand in enumerate(suggestions):
        trial = session.evaluate_candidate(
            cand,
            proposer="agent",
            rationale=f"probe candidate {idx}",
        )
        assert trial.record_digest

    feedback = session.agent_feedback(max_top_k=3, max_failures=3, suggest_count=2)
    assert feedback["total_trials"] == 3
    assert feedback["best"] is not None
    assert feedback["model_digest"] == model_digest

    lock, lock_path = session.seal_lock()
    assert len(lock.entries) == 1
    assert "megatrain_search_trials" in reg.render(prefix="megatrain")

    locked_cfg = load_locked_trainer_config(
        base_cfg,
        lock_path,
        hardware=hw,
        model_digest=model_digest,
        workload_signature="tiny_seq6_bs2",
        registry=reg,
    )
    assert isinstance(locked_cfg, TrainerConfig)

    # Wrong workload fails closed in strict mode
    with pytest.raises(EvidenceError):
        load_locked_trainer_config(
            base_cfg,
            lock_path,
            hardware=hw,
            model_digest=model_digest,
            workload_signature="other_workload",
            strict=True,
        )

    # CLI verification and ledger summarization work cleanly
    assert search_cli_main(["verify-lock", str(lock_path), "--json"]) == 0
    assert search_cli_main(["summarize-ledger", str(tmp_path / "search" / "trials.jsonl")]) == 0
    assert search_cli_main(["inspect-space", "--device", "cpu"]) == 0
