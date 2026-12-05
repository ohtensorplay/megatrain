# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Draw the CIFAR-10 ResNet-18 comparison from the recorded benchmark.

    python bench/plot_cifar_resnet.py

Reads ``bench/results/cifar_resnet_5090.json`` and writes the SVG next to it, so
the figure is a pure function of the recorded medians.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent / "results"
SOURCE = ROOT / "cifar_resnet_5090.json"
TARGET = ROOT / "cifar_resnet_5090.svg"

COLORS = {
    "TensorPlay": "#1f77b4",
    "InfiniTrain": "#ff7f0e",
    "torch": "#7f7f7f",
}


def main() -> None:
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    compute = data["compute"]
    names = [row["name"] for row in compute]
    steps = [row["step_ms"] for row in compute]
    rates = [row["images_per_second"] for row in compute]
    memory = [row for row in compute if row["peak_mib"] is not None]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.6), constrained_layout=True)

    def bars(axis, labels, values, title, unit, colours, fmt="{:,.0f}"):
        positions = range(len(labels))
        height = [value for value in values]
        bars_ = axis.bar(positions, height, color=colours, width=0.62)
        axis.set_xticks(list(positions))
        axis.set_xticklabels(labels, rotation=15, ha="right")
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

    colours = [COLORS[name] for name in names]
    bars(axes[0], names, steps, "Training step", "ms (lower is better)", colours, "{:.2f}")
    bars(axes[1], names, rates, "Throughput", "img/s (higher is better)", colours, "{:,}")
    mem_names = [row["name"] for row in memory]
    mem_values = [row["peak_mib"] for row in memory]
    bars(
        axes[2],
        mem_names,
        mem_values,
        "Peak memory",
        "MiB (lower is better)",
        [COLORS[name] for name in mem_names],
        "{:,}",
    )

    fig.suptitle(
        "CIFAR-10 ResNet-18 on RTX 5090, batch 128, fp32 (compute mode,"
        " median of 3 interleaved rounds)",
        fontsize=11,
    )
    fig.savefig(TARGET, format="svg", bbox_inches="tight")
    print(f"wrote {TARGET}")

    tp, infini, torch = compute
    print(
        f"TensorPlay is {100 * (infini['step_ms'] / tp['step_ms'] - 1):.1f}% faster "
        f"than InfiniTrain and "
        f"{100 * (torch['step_ms'] / tp['step_ms'] - 1):.1f}% faster than torch"
    )


if __name__ == "__main__":
    main()
