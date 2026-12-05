# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Drive :mod:`bench.scale` over a world-size / parallel-mode matrix.

Each cell runs ``bench/scale.py`` through the TensorPlay launcher in a fresh
process group and parses the ``SCALE_RESULT`` JSON line, then prints a table
with the multi-GPU speedup and scaling efficiency relative to the single-GPU
baseline of the same geometry.

Usage::

    python bench/scaling_suite.py --gpus 2                       # full matrix
    python bench/scaling_suite.py --gpus 2 --modes ddp --phases  # breakdown

Run it from the repository root with the same interpreter that can import
``megatrain`` and ``tensorplay``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def mode_args(mode: str) -> list[str]:
    """Translate a suite mode into scale.py flags."""
    if mode == "zero":
        return ["--parallel", "ddp", "--zero"]
    if mode == "tp-sp":
        return ["--parallel", "tp", "--tp-sequence"]
    return ["--parallel", mode]


def run_cell(args, mode: str, world: int) -> dict:
    fd, out_path = tempfile.mkstemp(prefix=f"scale-{mode}-{world}-", suffix=".json")
    os.close(fd)
    os.unlink(out_path)
    cmd = [
        sys.executable,
        "-m",
        "tensorplay.distributed.run",
        "--nproc-per-node",
        str(world),
        str(HERE / "scale.py"),
        "--out-json",
        out_path,
        *mode_args(mode),
        "--steps",
        str(args.steps),
        "--warmup",
        str(args.warmup),
        "--seq",
        str(args.seq),
        "--batch",
        str(args.batch),
        "--hidden",
        str(args.hidden),
        "--layers",
        str(args.layers),
        "--heads",
        str(args.heads),
        "--vocab",
        str(args.vocab),
        "--tag",
        f"{mode}-w{world}",
    ]
    for flag, value in (
        ("--accum", args.accum),
        ("--bucket-mb", args.bucket_mb),
    ):
        if value is not None:
            cmd += [flag, str(value)]
    cmd += args.extra
    print("$ " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, timeout=args.timeout)
    payload = None
    if os.path.exists(out_path):
        try:
            payload = json.loads(Path(out_path).read_text(encoding="utf-8"))
        finally:
            os.unlink(out_path)
    if payload is None:
        for line in proc.stdout.splitlines():
            marker = line.find("SCALE_RESULT ")
            if marker >= 0:
                payload = json.loads(line[marker + len("SCALE_RESULT ") :])
    if payload is None:
        tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-40:])
        raise SystemExit(f"cell {mode}/{world} produced no SCALE_RESULT:\n{tail}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=[
            "none",
            "independent",
            "ddp",
            "zero",
            "fsdp",
            "fsdp-blocks",
            "tp",
            "tp-sp",
            "cp",
            "vocab-dense",
            "vocab",
        ],
    )
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--seq", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--vocab", type=int, default=65536)
    parser.add_argument("--accum", type=int, default=None)
    parser.add_argument("--bucket-mb", type=float, default=None)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--phases", action="store_true")
    parser.add_argument("--out", default=None, help="write every cell as JSON lines")
    parser.add_argument("extra", nargs="*", help="extra flags forwarded to scale.py")
    args = parser.parse_args()
    if args.phases:
        args.extra = [*args.extra, "--phases"]

    cells = []
    for mode in args.modes:
        worlds = [1] if mode == "none" else [1, args.gpus]
        for world in worlds:
            cells.append((mode, world))

    results = []
    for mode, world in cells:
        try:
            results.append(run_cell(args, mode, world))
        except SystemExit as exc:
            print(f"!! {mode}/w{world} failed: {exc}", flush=True)

    if args.out:
        Path(args.out).write_text(
            "\n".join(json.dumps(r) for r in results) + "\n", encoding="utf-8"
        )

    baseline = next((r for r in results if r["parallel"] == "none" and r["world_size"] == 1), None)
    header = (
        f"{'mode':<14}{'gpus':>5}{'tok/s':>12}{'tok/s/gpu':>12}"
        f"{'step ms':>10}{'speedup':>9}{'efficiency':>11}{'peak MiB':>10}"
    )
    print("\n" + header)
    print("-" * len(header))
    for r in results:
        speedup = efficiency = None
        if baseline and r["tokens_per_second"] and baseline["tokens_per_second"]:
            speedup = r["tokens_per_second"] / baseline["tokens_per_second"]
            efficiency = speedup / r["world_size"]
        print(
            f"{r['parallel']:<14}{r['world_size']:>5}"
            f"{r['tokens_per_second']:>12,.0f}{r['tokens_per_second_per_gpu']:>12,.0f}"
            f"{r['step_ms_mean']:>10.2f}"
            f"{(f'{speedup:.3f}x' if speedup else '-'):>9}"
            f"{(f'{efficiency * 100:.1f}%' if efficiency else '-'):>11}"
            f"{r.get('peak_memory_mib', 0):>10,.0f}"
        )
    phased = [r for r in results if "phase_ms_mean" in r]
    if phased:
        names = ["zero", "forward", "loss", "backward", "optimizer"]
        print("\nphase means (ms)")
        print(f"{'mode':<14}{'gpus':>5}" + "".join(f"{n:>11}" for n in names))
        for r in phased:
            print(
                f"{r['parallel']:<14}{r['world_size']:>5}"
                + "".join(f"{r['phase_ms_mean'].get(n, 0.0):>11.2f}" for n in names)
            )


if __name__ == "__main__":
    main()
