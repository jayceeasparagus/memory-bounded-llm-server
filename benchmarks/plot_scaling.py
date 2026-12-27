import csv

from datetime import datetime
from pathlib import Path

from collections import defaultdict
from statistics import median

import matplotlib.pyplot as plt


groups = defaultdict(list)


with open("results/scaling_pilot.csv", newline="") as file:

    for row in csv.DictReader(file):

        key = (
            int(row["input_tokens"]),
            int(row["output_tokens"]),
        )

        groups[key].append(
            (
                float(row["uncached_s"]),
                float(row["cached_s"]),
            )
        )


labels = []
speeds = []


for (inputs, outputs), pairs in sorted(groups.items()):

    uncached, cached = zip(*pairs)

    speedup = median(uncached) / median(cached)

    labels.append(f"{inputs} in / {outputs} out")

    speeds.append(speedup)


fig, ax = plt.subplots(figsize=(8, 3.7))


colors = [
    "#06766e" if speed >= 1 else "#bc501f"
    for speed in speeds
]


bars = ax.barh(
    labels,
    speeds,
    color=colors,
    height=0.56,
)

ax.invert_yaxis()

ax.axvline(
    1,
    color="#39475a",
    linestyle="--",
    linewidth=1,
    zorder=0,
)

ax.bar_label(
    bars,
    labels=[f"{speed:.2f}×" for speed in speeds],
    padding=12,
)

ax.set_xlim(0, max(speeds) * 1.19)

ax.set_xlabel(
    "Median uncached time / median cached time    (1× = equal)"
)

ax.set_title(
    "KV cache speedup by token count",
    loc="left",
    weight="bold",
    pad=12,
)

ax.spines[["top", "right", "left"]].set_visible(False)

ax.tick_params(axis="y", length=0, pad=9)

fig.text(
    0.03,
    0.03,
    "Qwen2.5-0.5B-Instruct   /   CPU FP32   /   "
    "4 threads   /   4 trials per method and workload",
    fontsize=9,
)

fig.tight_layout(rect=(0, 0.08, 1, 1))

fig.savefig("results/scaling_pilot.png", dpi=160)