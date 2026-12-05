# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Draw the Qwen4-shaped expert-parallel comparison from the recorded run.

    python bench/plot_qwen4_train.py

Reads ``bench/results/qwen4_ep_5090.json`` and writes the SVG next to it, so the
figure is a pure function of the recorded medians.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent / "results"
SOURCE = ROOT / "qwen4_ep_5090.json"
TARGET = ROOT / "qwen4_ep_5090.svg"

COLORS = {
    "single GPU": "#7f7f7f",
    "DDP, 2 GPU": "#ff7f0e",
    "expert parallel, 2 GPU": "#1f77b4",
}


def main() -> None:
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    runs = data["runs"]
    names = [run["name"] for run in runs]
    steps = [run["step_ms"] for run in runs]
    rates = [run.get("tokens_per_second_global", run["tokens_per_second"]) for run in runs]
    memory = [run["peak_mib"] for run in runs]
    parameters = [run["parameters_per_rank"] / 1e6 for run in runs]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
        }
    )
    fig, axes = plt.subplots(1, 4, figsize=(14.0, 3.6), constrained_layout=True)

    def bars(axis, values, title, unit, fmt="{:,.0f}"):
        positions = range(len(names))
        bars_ = axis.bar(positions, values, color=[COLORS[name] for name in names], width=0.62)
        axis.set_xticks(list(positions))
        axis.set_xticklabels(names, rotation=15, ha="right")
        axis.set_title(title, fontsize=11, pad=8)
        axis.set_ylabel(unit)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.grid(axis="y", color="#dddddd", linewidth=0.7)
        axis.set_axisbelow(True)
        top = max(values)
        axis.set_ylim(0, top * 1.18)
        for rect, value in zip(bars_, values, strict=True):
            axis.text(
                rect.get_x() + rect.get_width() / 2,
                rect.get_height() + top * 0.03,
                fmt.format(value),
                ha="center",
                va="bottom",
                fontsize=9,
            )

    bars(axes[0], steps, "Training step", "ms (lower is better)", "{:.0f}")
    bars(axes[1], rates, "Throughput", "tokens/s (higher is better)", "{:,}")
    bars(axes[2], memory, "Peak memory", "MiB (lower is better)", "{:,}")
    bars(axes[3], parameters, "Parameters per rank", "millions", "{:.0f}")

    fig.suptitle(
        "Qwen4-shaped MoE on RTX 5090 x2, batch 4 x 256 tokens, fp32"
        " (median of 3 interleaved rounds)",
        fontsize=11,
    )
    fig.savefig(TARGET, format="svg", bbox_inches="tight")
    print(f"wrote {TARGET}")

    single, ddp, ep = runs
    print(
        f"expert parallel is {single['step_ms'] / ep['step_ms']:.2f}x the single-GPU step "
        f"and {ddp['step_ms'] / ep['step_ms']:.2f}x the DDP step; "
        f"peak memory is {ep['peak_mib'] / single['peak_mib']:.2f} of the single-GPU run"
    )


if __name__ == "__main__":
    main()
