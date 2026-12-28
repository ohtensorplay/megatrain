# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Offline searchable training-recipe optimization and verification-first lock loader.

Implements the ``kern-train`` offline optimization loop for ``megaTrain`` while
keeping production training runs 100% deterministic (zero online autotuning):

1. :class:`TrainingRecipeSpace` declares the typed, constraint-checked search
   space over :class:`megatrain.TrainerConfig` knobs.
2. :class:`TrainingBlackBoxVerifier` executes real :class:`megatrain.BaseTrainer`
   steps from identical initial weights, checks numerical parity, memory limits,
   and optional GPU quietness, and emits signed :class:`TrialEvidence` records.
3. :class:`TrainingSearchSession` maintains an append-only
   :class:`EvidenceLedger` (``trials.jsonl``), projects live metrics into
   ``tp_observability``, serves compact :meth:`agent_feedback` JSON for an
   Agent optimizer, and seals winners into ``evidence.lock.json``.
4. :func:`load_locked_trainer_config` verifies and loads a sealed evidence lock
   deterministically in production with zero online search.

Isolation boundary: imports only pure ``megainfer.contracts.search`` (never
``megainfer.runtime``, ``megainfer.kernels``, ``megainfer.gateway``, or
``triton``).
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
import itertools
import json
import math
import platform
import random
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import tensorplay as tp
from megainfer.contracts.search import (
    EvidenceError,
    EvidenceLedger,
    EvidenceLockEntry,
    GateCheck,
    HardwareTarget,
    OptimizationEvidenceLock,
    SearchContractError,
    SearchDimension,
    SearchSpaceSpec,
    TrialEvidence,
    VerificationGate,
    canonical_digest,
)

from .batch import TrainBatch
from .config import TrainerConfig
from .losses import sft_loss
from .trainer import BaseTrainer


def detect_hardware_target(device: str = "cpu", *, world_size: int = 1) -> HardwareTarget:
    """Detect a canonical :class:`HardwareTarget` for the active device."""

    if device.startswith("cuda") and tp.cuda.is_available():
        idx = 0
        if ":" in device:
            try:
                idx = int(device.split(":", 1)[1])
            except ValueError:
                idx = 0
        try:
            name = str(tp.cuda.get_device_name(idx))
        except Exception:
            name = "cuda_device"
        cc = ""
        try:
            major, minor = tp.cuda.get_device_capability(idx)
            cc = f"sm{major}{minor}"
        except Exception:
            cc = ""
        mem_mib = 0
        try:
            props = tp.cuda.get_device_properties(idx)
            mem_mib = int(getattr(props, "total_memory", 0) // (1024 * 1024))
        except Exception:
            mem_mib = 0
        return HardwareTarget(
            accelerator="cuda",
            device_name=name,
            compute_capability=cc,
            world_size=world_size,
            memory_mib=mem_mib,
        )
    return HardwareTarget(
        accelerator="cpu",
        device_name=platform.machine() or "generic",
        compute_capability="",
        world_size=world_size,
        memory_mib=0,
    )


def check_gpu_quiet(*, min_free_mib: int = 8000) -> tuple[bool, str]:
    """Check whether NVIDIA GPUs are idle and meet the free-memory floor."""

    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"nvidia-smi unavailable: {exc}"
    if proc.returncode != 0 or not proc.stdout.strip():
        return False, proc.stderr.strip() or "nvidia-smi returned no data"
    for idx, line in enumerate(proc.stdout.strip().splitlines()):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2:
            continue
        free_mib, util = int(parts[0]), int(parts[1])
        if free_mib < min_free_mib:
            return False, f"gpu{idx} free={free_mib} MiB < {min_free_mib} MiB"
        if util != 0:
            return False, f"gpu{idx} util={util}% != 0%"
    return True, "quiet"


_TRAINER_CONFIG_FIELDS = frozenset(f.name for f in dataclasses.fields(TrainerConfig))


class TrainingRecipeSpace:
    """Constraint-checked searchable space over :class:`TrainerConfig` parameters."""

    def __init__(self, spec: SearchSpaceSpec, *, device: str = "cpu") -> None:
        self.spec = spec
        self.device = device
        unknown = [dim.name for dim in spec.dimensions if dim.name not in _TRAINER_CONFIG_FIELDS]
        if unknown:
            raise SearchContractError(
                f"TrainingRecipeSpace dimensions not in TrainerConfig: {unknown}"
            )

    @classmethod
    def default(
        cls,
        *,
        device: str = "cpu",
        world_size: int = 1,
        name: str = "megatrain_recipe_v1",
    ) -> TrainingRecipeSpace:
        """Build the standard searchable training-recipe space for ``device``."""

        dims: list[SearchDimension] = [
            SearchDimension(
                "gradient_accumulation_steps",
                "categorical",
                choices=(1, 2, 4),
                default=1,
                description="Microbatch accumulation count per optimizer step",
            ),
            SearchDimension(
                "optimizer_kind",
                "categorical",
                choices=("adamw", "stateless_adam"),
                default="adamw",
                description="Optimizer backend",
            ),
            SearchDimension(
                "ce_chunk_tokens",
                "categorical",
                choices=(None, 64, 256, 1024),
                default=None,
                description="Cross-entropy chunk cap to bound logits peak memory",
            ),
            SearchDimension(
                "gradient_checkpointing",
                "bool",
                default=False,
                description="Activation checkpointing to bound peak activation memory",
            ),
        ]
        if device.startswith("cuda"):
            dims.extend(
                [
                    SearchDimension(
                        "amp",
                        "bool",
                        default=False,
                        description="Enable CUDA autocast mixed precision",
                    ),
                    SearchDimension(
                        "amp_dtype",
                        "categorical",
                        choices=("bfloat16", "float16"),
                        default="bfloat16",
                        description="AMP compute dtype when amp=True",
                    ),
                    SearchDimension(
                        "fused_optimizer",
                        "bool",
                        default=False,
                        description="Use TensorPlay fused multi-tensor AdamW",
                    ),
                    SearchDimension(
                        "compile_policy",
                        "bool",
                        default=False,
                        description="Enable tp.compile on policy forward/backward",
                    ),
                    SearchDimension(
                        "compile_dynamic",
                        "bool",
                        default=False,
                        description="Dynamic shape capture when compile_policy=True",
                    ),
                ]
            )
        if world_size > 1:
            dims.extend(
                [
                    SearchDimension(
                        "parallel",
                        "categorical",
                        choices=("ddp", "fsdp", "fsdp-blocks"),
                        default="ddp",
                        description="Multi-GPU parallel strategy",
                    ),
                    SearchDimension(
                        "zero_optimizer",
                        "bool",
                        default=False,
                        description="Enable ZeRO-1 optimizer state sharding",
                    ),
                    SearchDimension(
                        "sparse_grad_embeddings",
                        "bool",
                        default=False,
                        description="Row-wise sparse embedding gradient reduction",
                    ),
                ]
            )
        spec = SearchSpaceSpec(
            name=name,
            target_kind="training_recipe",
            dimensions=tuple(dims),
            primary_metric="tokens_per_sec",
            direction="maximize",
            description="Searchable megaTrain TrainerConfig optimization space",
        )
        return cls(spec, device=device)

    @property
    def space_digest(self) -> str:
        return self.spec.space_digest

    def validate_params(self, params: Mapping[str, Any]) -> dict[str, Any]:
        resolved = self.spec.validate_params(params)
        if resolved.get("compile_dynamic") and not resolved.get("compile_policy"):
            raise SearchContractError("compile_dynamic=True requires compile_policy=True")
        if resolved.get("zero_optimizer") and resolved.get("parallel") == "ep":
            raise SearchContractError("zero_optimizer=True is incompatible with parallel='ep'")
        if not self.device.startswith("cuda"):
            if resolved.get("amp"):
                raise SearchContractError("amp=True is not applicable on CPU")
            if resolved.get("fused_optimizer"):
                raise SearchContractError("fused_optimizer=True is CUDA-only")
        return resolved

    def is_valid(self, params: Mapping[str, Any]) -> bool:
        try:
            self.validate_params(params)
            return True
        except SearchContractError:
            return False

    def apply_params(
        self,
        base_config: TrainerConfig,
        params: Mapping[str, Any],
    ) -> TrainerConfig:
        resolved = self.validate_params(params)
        return dataclasses.replace(base_config, **resolved)

    def enumerate_valid(self, *, limit: int = 64) -> list[dict[str, Any]]:
        names = [dim.name for dim in self.spec.dimensions]
        value_lists = [dim.discrete_values() for dim in self.spec.dimensions]
        valid: list[dict[str, Any]] = []
        seen: set[str] = set()
        for combo in itertools.product(*value_lists):
            raw = dict(zip(names, combo, strict=True))
            try:
                resolved = self.validate_params(raw)
            except SearchContractError:
                continue
            digest = self.spec.candidate_digest(resolved)
            if digest in seen:
                continue
            seen.add(digest)
            valid.append(resolved)
            if len(valid) >= limit:
                break
        return valid


def _snapshot_state_dict(model: Any) -> dict[str, tp.Tensor]:
    return {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}


def _sync_device(device: str) -> None:
    if device.startswith("cuda") and tp.cuda.is_available():
        tp.cuda.synchronize()


def _reset_peak_memory(device: str) -> None:
    if device.startswith("cuda") and tp.cuda.is_available():
        with contextlib.suppress(Exception):
            tp.cuda.reset_peak_memory_stats()


def _peak_memory_mib(device: str) -> float:
    if device.startswith("cuda") and tp.cuda.is_available():
        try:
            return float(tp.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
        except Exception:
            return 0.0
    return 0.0


class TrainingBlackBoxVerifier:
    """Runs real ``BaseTrainer.train_step`` checks from identical initial weights."""

    def __init__(
        self,
        *,
        model_factory: Callable[[], Any],
        batch: TrainBatch,
        base_config: TrainerConfig,
        space: TrainingRecipeSpace,
        hardware: HardwareTarget,
        model_digest: str,
        workload_signature: str,
        gate: VerificationGate | None = None,
        loss_fn: Callable[..., Any] = sft_loss,
        loss_kwargs: Mapping[str, Any] | None = None,
        warmup_steps: int = 1,
        measure_steps: int = 3,
        min_free_mib: int = 8000,
    ) -> None:
        if measure_steps < 1:
            raise ValueError("measure_steps must be >= 1")
        self.model_factory = model_factory
        self.batch = batch
        self.base_config = base_config
        self.space = space
        self.hardware = hardware
        self.model_digest = model_digest
        self.workload_signature = workload_signature
        self.gate = gate or VerificationGate(
            max_loss_delta=0.05,
            max_grad_norm_rel_diff=0.25,
            require_finite=True,
        )
        self.loss_fn = loss_fn
        self.loss_kwargs = dict(loss_kwargs or {})
        self.warmup_steps = warmup_steps
        self.measure_steps = measure_steps
        self.min_free_mib = min_free_mib

        # Freeze one deterministic initial state so every candidate starts identically.
        seed_model = self.model_factory()
        self._initial_state = _snapshot_state_dict(seed_model)
        self._batch_tokens = batch.token_count

    def _build_fresh_model(self) -> Any:
        model = self.model_factory()
        model.load_state_dict(
            {k: v.clone() for k, v in self._initial_state.items()},
        )
        return model

    def evaluate(
        self,
        params: Mapping[str, Any],
        *,
        candidate_id: str,
        proposer: str = "agent",
        parent_id: str = "",
        rationale: str = "",
        baseline: TrialEvidence | None = None,
    ) -> TrialEvidence:
        resolved = self.space.validate_params(params)
        cfg = self.space.apply_params(self.base_config, resolved)
        if cfg.seed is None:
            cfg = dataclasses.replace(cfg, seed=0)

        observations: dict[str, Any] = {"finite": True}
        if self.gate.require_quiet_gpu and cfg.device.startswith("cuda"):
            quiet, _msg = check_gpu_quiet(min_free_mib=self.min_free_mib)
            observations["gpu_quiet"] = quiet

        metrics: dict[str, float] = {}
        try:
            model = self._build_fresh_model()
            trainer = BaseTrainer(model, cfg)
            loss_kw = copy.deepcopy(self.loss_kwargs)

            first_metrics: dict[str, float] | None = None
            for _ in range(self.warmup_steps):
                step_m = trainer.train_step(self.batch, loss_fn=self.loss_fn, loss_kwargs=loss_kw)
                if first_metrics is None:
                    first_metrics = step_m
            _sync_device(cfg.device)
            _reset_peak_memory(cfg.device)

            t0 = time.perf_counter()
            last_metrics: dict[str, float] = {}
            for _ in range(self.measure_steps):
                last_metrics = trainer.train_step(
                    self.batch, loss_fn=self.loss_fn, loss_kwargs=loss_kw
                )
                if first_metrics is None:
                    first_metrics = last_metrics
            _sync_device(cfg.device)
            elapsed_s = max(time.perf_counter() - t0, 1e-9)

            assert first_metrics is not None
            first_loss = float(first_metrics.get("train/loss", float("nan")))
            final_loss = float(last_metrics.get("train/loss", float("nan")))
            grad_norm = float(first_metrics.get("train/grad_norm", 0.0))
            step_ms = (elapsed_s / self.measure_steps) * 1000.0
            tokens_per_sec = (self._batch_tokens * self.measure_steps) / elapsed_s
            peak_mib = _peak_memory_mib(cfg.device)

            finite_ok = all(
                math.isfinite(val) for val in (first_loss, final_loss, grad_norm, step_ms)
            )
            observations["finite"] = finite_ok
            observations["peak_memory_mib"] = peak_mib

            metrics = {
                "final_loss": final_loss if math.isfinite(final_loss) else 1e9,
                "first_loss": first_loss if math.isfinite(first_loss) else 1e9,
                "grad_norm": grad_norm if math.isfinite(grad_norm) else 1e9,
                "peak_memory_mib": peak_mib,
                "step_ms": step_ms,
                "tokens_per_sec": tokens_per_sec,
            }

            speedup: float | None = 1.0 if proposer == "baseline" else None
            if baseline is not None and finite_ok:
                base_loss = baseline.metrics.get("first_loss")
                if base_loss is not None:
                    observations["loss_delta"] = abs(first_loss - base_loss)
                base_gn = baseline.metrics.get("grad_norm")
                if base_gn is not None and base_gn > 0.0:
                    observations["grad_norm_rel_diff"] = abs(grad_norm - base_gn) / max(
                        abs(base_gn), 1e-6
                    )
                base_primary = baseline.primary_value
                cand_primary = metrics.get(self.space.spec.primary_metric)
                if base_primary and cand_primary and base_primary > 0 and cand_primary > 0:
                    if self.space.spec.direction == "maximize":
                        speedup = cand_primary / base_primary
                    else:
                        speedup = base_primary / cand_primary
                    observations["speedup_vs_baseline"] = speedup

            passed, checks = self.gate.evaluate(observations, is_baseline=(proposer == "baseline"))
        except Exception as exc:
            passed = False
            speedup = None
            checks = (
                GateCheck(
                    name="execution_succeeded",
                    passed=False,
                    observed=type(exc).__name__,
                    threshold="no_exception",
                    message=str(exc),
                ),
            )
            metrics = {"step_ms": 1e9, "tokens_per_sec": 0.0}

        return TrialEvidence.create(
            candidate_id=candidate_id,
            parent_id=parent_id,
            target_kind=self.space.spec.target_kind,
            space_digest=self.space.space_digest,
            hardware_fingerprint=self.hardware.fingerprint,
            model_digest=self.model_digest,
            workload_signature=self.workload_signature,
            proposer=proposer,
            params=resolved,
            gates=checks,
            passed=passed,
            metrics=metrics,
            primary_metric=self.space.spec.primary_metric,
            direction=self.space.spec.direction,
            speedup_vs_baseline=speedup,
            rationale=rationale,
        )


class TrainingSearchSession:
    """Agent-driven offline optimization controller backed by ``EvidenceLedger``."""

    def __init__(
        self,
        *,
        work_dir: str | Path,
        verifier: TrainingBlackBoxVerifier,
        registry: Any | None = None,
    ) -> None:
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.verifier = verifier
        self.ledger = EvidenceLedger(self.work_dir / "trials.jsonl", registry=registry)
        self._write_space_metadata()

    def _write_space_metadata(self) -> None:
        meta = {
            "gate": self.verifier.gate.to_dict(),
            "hardware": self.verifier.hardware.to_dict(),
            "model_digest": self.verifier.model_digest,
            "space": self.verifier.space.spec.to_dict(),
            "space_digest": self.verifier.space.space_digest,
            "workload_signature": self.verifier.workload_signature,
        }
        (self.work_dir / "space.json").write_text(
            json.dumps(meta, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )

    def _tried_digests(self) -> set[str]:
        tried: set[str] = set()
        for rec in self.ledger.records:
            with contextlib.suppress(SearchContractError):
                tried.add(self.verifier.space.spec.candidate_digest(rec.params))
        return tried

    def _next_candidate_id(self, prefix: str = "trial") -> str:
        return f"{prefix}-{len(self.ledger.records):04d}"

    def record_baseline(
        self,
        params: Mapping[str, Any] | None = None,
        *,
        rationale: str = "reference baseline",
    ) -> TrialEvidence:
        existing = self.ledger.baseline()
        if existing is not None:
            return existing
        base_params = (
            dict(params) if params is not None else self.verifier.space.spec.default_params()
        )
        trial = self.verifier.evaluate(
            base_params,
            candidate_id="baseline-0000",
            proposer="baseline",
            rationale=rationale,
            baseline=None,
        )
        return self.ledger.append(trial)

    def evaluate_candidate(
        self,
        params: Mapping[str, Any],
        *,
        candidate_id: str | None = None,
        proposer: str = "agent",
        parent_id: str = "",
        rationale: str = "",
    ) -> TrialEvidence:
        baseline = self.ledger.baseline()
        cid = candidate_id or self._next_candidate_id(proposer)
        trial = self.verifier.evaluate(
            params,
            candidate_id=cid,
            proposer=proposer,
            parent_id=parent_id or (baseline.candidate_id if baseline is not None else ""),
            rationale=rationale,
            baseline=baseline,
        )
        return self.ledger.append(trial)

    def propose_next(
        self,
        *,
        strategy: str = "grid",
        count: int = 1,
        seed: int = 0,
        pool_limit: int = 128,
    ) -> list[dict[str, Any]]:
        """Propose untried valid parameter dictionaries from the search space."""

        tried = self._tried_digests()
        pool = [
            cand
            for cand in self.verifier.space.enumerate_valid(limit=pool_limit)
            if self.verifier.space.spec.candidate_digest(cand) not in tried
        ]
        if strategy == "random":
            rng = random.Random(seed + len(self.ledger.records))
            rng.shuffle(pool)
        elif strategy != "grid":
            raise ValueError(f"unsupported proposal strategy: {strategy!r}")
        return pool[: max(count, 0)]

    def agent_feedback(
        self,
        *,
        max_top_k: int = 5,
        max_failures: int = 5,
        suggest_count: int = 3,
    ) -> dict[str, Any]:
        """Return a token-budgeted structured feedback payload for an Agent turn."""

        summary = self.ledger.summarize_for_agent(max_top_k=max_top_k, max_failures=max_failures)
        summary["hardware_fingerprint"] = self.verifier.hardware.fingerprint
        summary["model_digest"] = self.verifier.model_digest
        summary["workload_signature"] = self.verifier.workload_signature
        summary["space_digest"] = self.verifier.space.space_digest
        summary["untried_suggestions"] = self.propose_next(strategy="grid", count=suggest_count)
        return summary

    def seal_lock(
        self,
        lock_path: str | Path | None = None,
    ) -> tuple[OptimizationEvidenceLock, Path]:
        """Seal the best verified candidate into a tamper-evident evidence lock."""

        winner = self.ledger.best()
        if winner is None:
            raise EvidenceError("cannot seal evidence lock: no admitted trial in ledger")
        baseline = self.ledger.baseline()
        entry = EvidenceLockEntry.from_trials(winner, baseline)
        target = (
            Path(lock_path) if lock_path is not None else (self.work_dir / "evidence.lock.json")
        )
        if target.is_file():
            lock = OptimizationEvidenceLock.load(target, verify=True).upsert(entry)
        else:
            lock = OptimizationEvidenceLock.create([entry])
        saved = lock.save(target)
        return lock, saved


def load_locked_trainer_config(
    base_config: TrainerConfig,
    lock_path: str | Path,
    *,
    hardware: HardwareTarget | str,
    model_digest: str,
    workload_signature: str,
    target_kind: str = "training_recipe",
    strict: bool = True,
    registry: Any | None = None,
) -> TrainerConfig:
    """Deterministically load and verify a locked ``TrainerConfig`` (zero search)."""

    lock = OptimizationEvidenceLock.load(lock_path, verify=True, registry=registry)
    hw_fp = hardware.fingerprint if isinstance(hardware, HardwareTarget) else str(hardware)
    entry = lock.lookup(
        target_kind=target_kind,
        hardware_fingerprint=hw_fp,
        model_digest=model_digest,
        workload_signature=workload_signature,
    )
    if entry is None:
        if strict:
            raise EvidenceError(
                f"no evidence lock entry for ({target_kind!r}, {hw_fp!r}, "
                f"{model_digest[:12]!r}, {workload_signature!r})"
            )
        return base_config
    unknown = sorted(set(entry.params) - _TRAINER_CONFIG_FIELDS)
    if unknown:
        raise EvidenceError(f"evidence lock contains unknown TrainerConfig fields: {unknown}")
    return dataclasses.replace(base_config, **entry.params)


def compute_model_digest(model: Any) -> str:
    """Compute a lightweight structural digest over model parameter shapes and dtypes."""

    descriptor = [
        {
            "dtype": str(param.dtype),
            "name": name,
            "shape": [int(d) for d in param.shape],
        }
        for name, param in sorted(model.named_parameters(), key=lambda pair: pair[0])
    ]
    return canonical_digest(descriptor, domain="megatrain-model-structure-v1")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m megatrain.search",
        description="Inspect searchable training spaces, trial ledgers, and evidence locks.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_space = sub.add_parser("inspect-space", help="Print the default training search space")
    p_space.add_argument("--device", default="cpu")
    p_space.add_argument("--world-size", type=int, default=1)
    p_space.add_argument("--json", action="store_true")

    p_sum = sub.add_parser(
        "summarize-ledger",
        help="Verify trials.jsonl and print the compact Agent feedback digest",
    )
    p_sum.add_argument("ledger_path", help="Path to trials.jsonl")
    p_sum.add_argument("--top-k", type=int, default=5)
    p_sum.add_argument("--max-failures", type=int, default=5)
    p_sum.add_argument("--json", action="store_true")

    p_lock = sub.add_parser("verify-lock", help="Cryptographically verify evidence.lock.json")
    p_lock.add_argument("lock_path", help="Path to evidence.lock.json")
    p_lock.add_argument("--json", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "inspect-space":
            space = TrainingRecipeSpace.default(device=args.device, world_size=args.world_size)
            payload = {
                "space": space.spec.to_dict(),
                "space_digest": space.space_digest,
                "valid_candidates_sample": len(space.enumerate_valid(limit=256)),
            }
            print(json.dumps(payload, indent=2, sort_keys=True))
            return 0
        if args.command == "summarize-ledger":
            ledger = EvidenceLedger(args.ledger_path)
            summary = ledger.summarize_for_agent(
                max_top_k=args.top_k, max_failures=args.max_failures
            )
            print(json.dumps(summary, indent=2, sort_keys=True))
            return 0
        if args.command == "verify-lock":
            lock = OptimizationEvidenceLock.load(args.lock_path, verify=True)
            payload = {
                "entries": len(lock.entries),
                "lock_digest": lock.lock_digest,
                "ok": True,
            }
            print(json.dumps(payload, indent=2, sort_keys=True))
            return 0
    except (EvidenceError, SearchContractError) as exc:
        print(f"error: {exc}")
        return 1
    return 1


__all__ = [
    "TrainingBlackBoxVerifier",
    "TrainingRecipeSpace",
    "TrainingSearchSession",
    "check_gpu_quiet",
    "compute_model_digest",
    "detect_hardware_target",
    "load_locked_trainer_config",
]


if __name__ == "__main__":
    raise SystemExit(main())
