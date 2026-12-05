# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""CIFAR-10 ResNet-18 training throughput on TensorPlay.

The model, optimizer, batch size and precision match the CIFAR-10 reference
configuration: 3x32x32, batch 128, FP32, SGD(momentum 0.9, weight decay 5e-4),
cosine learning rate. The script reads the same ``cifar10_train.bin`` layout
(``int64`` count, ``count`` x ``3*32*32`` uint8 images, ``count`` uint8 labels)
that the reference harness writes.

``--mode compute`` preloads a fixed batch on the device and times the
forward/loss/backward/update loop, which isolates framework and kernel cost
from host data work. ``--mode data`` runs the real pad-4 random-crop plus
horizontal-flip augmentation on the host each step and includes the transfer,
with a producer thread keeping the augmentation ahead of the device step.

``--cudnn-benchmark`` enables convolution autotuning. It is the default in the
reference harnesses and is worth about 2-3% at this geometry.

    python bench/cifar_resnet.py --data cifar10_train.bin \
        --mode compute --cudnn-benchmark --steps 20 --warmup 5

The printed line is ``CIFAR_RESULT {json}`` and is emitted by rank 0 when the
launcher runs more than one process.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import statistics
import sys
import threading
import time

import numpy as np

sys.path.insert(0, str(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import tensorplay as tp  # noqa: E402
import tensorplay.nn as nn  # noqa: E402

MEAN = np.asarray((0.4914, 0.4822, 0.4465), dtype=np.float32)
STD = np.asarray((0.2470, 0.2435, 0.2616), dtype=np.float32)


class BasicBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int) -> None:
        super().__init__()
        self.has_shortcut = stride != 1 or in_ch != out_ch
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        if self.has_shortcut:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, 0, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        if self.has_shortcut:
            x = self.shortcut(x)
        return self.relu(y + x)


class ResNet18(nn.Module):
    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU()
        channels = [64, 128, 256, 512]
        self.stages = nn.ModuleList()
        for stage in range(4):
            blocks = nn.ModuleList()
            for block in range(2):
                in_ch = (
                    (64 if stage == 0 else channels[stage - 1]) if block == 0 else channels[stage]
                )
                stride = 2 if stage > 0 and block == 0 else 1
                blocks.append(BasicBlock(in_ch, channels[stage], stride))
            self.stages.append(blocks)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        for blocks in self.stages:
            for block in blocks:
                x = block(x)
        return self.fc(self.flatten(self.gap(x)))


def load_cifar(path: str) -> tuple[np.ndarray, np.ndarray]:
    with open(path, "rb") as handle:
        count = int(np.frombuffer(handle.read(8), dtype=np.int64)[0])
        images = np.frombuffer(handle.read(count * 3072), dtype=np.uint8)
        images = images.reshape(count, 3, 32, 32)
        labels = np.frombuffer(handle.read(count), dtype=np.uint8).astype(np.int64)
    return images, labels


def normalize(images: np.ndarray) -> np.ndarray:
    x = images.astype(np.float32) / 255.0
    x = (x - MEAN[:, None, None]) / STD[:, None, None]
    return np.ascontiguousarray(x)


def pad_dataset(images: np.ndarray) -> np.ndarray:
    """Pad every image by 4 pixels once, so augmentation only crops."""
    padded = np.zeros((images.shape[0], 3, 40, 40), dtype=np.uint8)
    padded[:, :, 4:36, 4:36] = images
    return padded


def augment(padded: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Pad-4 random crop plus horizontal flip, per image."""
    out = np.empty((padded.shape[0], 3, 32, 32), dtype=np.uint8)
    tops = rng.integers(0, 9, size=padded.shape[0])
    lefts = rng.integers(0, 9, size=padded.shape[0])
    flips = rng.random(padded.shape[0]) < 0.5
    for index in range(padded.shape[0]):
        image = padded[index, :, tops[index] : tops[index] + 32, lefts[index] : lefts[index] + 32]
        out[index] = image[:, :, ::-1] if flips[index] else image
    return out


def build_batch(images: np.ndarray, labels: np.ndarray, start: int, stop: int, device: str):
    x = tp.tensor(normalize(images[start:stop]), device=device, dtype=tp.float32)
    y = tp.tensor(labels[start:stop], device=device, dtype=tp.long)
    return x, y


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--mode", choices=["compute", "data"], default="compute")
    parser.add_argument(
        "--channels-last",
        action="store_true",
        help="keep activations and weights in channels-last layout",
    )
    parser.add_argument(
        "--cudnn-benchmark",
        action="store_true",
        help="let cuDNN autotune the convolution algorithms",
    )
    parser.add_argument(
        "--no-prefetch",
        action="store_true",
        help="augment on the main thread instead of a producer thread",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_cuda = tp.cuda.is_available()
    device = f"cuda:{local_rank}" if use_cuda else "cpu"
    if use_cuda:
        tp.cuda.set_device(local_rank)
    if args.cudnn_benchmark:
        tp.backends.cudnn.benchmark = True
    tp.manual_seed(args.seed)

    images, labels = load_cifar(args.data)
    padded_images = pad_dataset(images) if args.mode == "data" else None
    if images.shape[0] < args.batch:
        raise SystemExit("the dataset needs at least one full batch")
    tp.manual_seed(args.seed)
    model = ResNet18().to(device)
    if args.channels_last:
        model = model.to(memory_format=tp.channels_last)
    optimizer = tp.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    loss_fn = tp.nn.functional.cross_entropy
    model.train()

    fixed_x, fixed_y = build_batch(images, labels, 0, args.batch, device)
    if args.channels_last:
        fixed_x = fixed_x.contiguous(memory_format=tp.channels_last)
    rng = np.random.default_rng(args.seed)
    order = np.arange(images.shape[0])
    rng.shuffle(order)
    cursor = 0

    def cpu_batch():
        nonlocal cursor
        if cursor + args.batch > order.shape[0]:
            cursor = 0
            rng.shuffle(order)
        index = order[cursor : cursor + args.batch]
        cursor += args.batch
        raw = augment(padded_images[index], rng)
        return normalize(raw), labels[index]

    def place(x, y):
        if args.channels_last:
            x = x.contiguous(memory_format=tp.channels_last)
        return x, y

    def next_batch():
        if args.mode == "compute":
            return fixed_x, fixed_y
        x, y = cpu_batch()
        return place(
            tp.tensor(x, device=device, dtype=tp.float32),
            tp.tensor(y, device=device, dtype=tp.long),
        )

    # A producer thread keeps the host augmentation ahead of the device step;
    # the main thread only does the small host-to-device copy. Without it the
    # pad/crop/flip work serialises with the training step.
    pending: queue.Queue = queue.Queue(maxsize=8)
    stop = threading.Event()

    def producer() -> None:
        while not stop.is_set():
            item = cpu_batch()
            while not stop.is_set():
                try:
                    pending.put(item, timeout=0.1)
                    break
                except queue.Full:
                    continue

    worker = None
    if args.mode == "data" and not args.no_prefetch:
        worker = threading.Thread(target=producer, daemon=True)
        worker.start()

    def data_next_batch():
        if worker is None:
            return next_batch()
        x, y = pending.get()
        return place(
            tp.tensor(x, device=device, dtype=tp.float32),
            tp.tensor(y, device=device, dtype=tp.long),
        )

    def fetch():
        return next_batch() if args.mode == "compute" else data_next_batch()

    def step():
        x, y = fetch()
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()
        return loss

    if use_cuda:
        tp.cuda.reset_peak_memory_stats()

    for _ in range(args.warmup):
        step()
    if use_cuda:
        tp.cuda.synchronize()

    times: list[float] = []
    total = 0.0
    for _ in range(args.steps):
        started = time.perf_counter()
        step()
        if use_cuda:
            tp.cuda.synchronize()
        elapsed = time.perf_counter() - started
        times.append(elapsed * 1000.0)
        total += elapsed

    payload = {
        "tag": args.tag,
        "mode": args.mode,
        "batch": args.batch,
        "steps": args.steps,
        "step_ms_mean": round(statistics.mean(times), 4),
        "step_ms_median": round(statistics.median(times), 4),
        "step_ms_min": round(min(times), 4),
        "images_per_second": round(args.batch * args.steps / total, 1),
        "peak_memory_mib": (
            round(int(tp.cuda.max_memory_allocated()) / (1024 * 1024), 1) if use_cuda else None
        ),
    }
    stop.set()
    if rank == 0:
        print("CIFAR_RESULT " + json.dumps(payload), flush=True)


if __name__ == "__main__":
    main()
