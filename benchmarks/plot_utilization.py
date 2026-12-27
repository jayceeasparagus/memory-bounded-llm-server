"""Render the saved pilot without loading the model."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    path = Path("results/kv_utilization.csv")
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 5),
                                      gridspec_kw={"width_ratios": [1.35, 1]})
    fig.suptitle("How much KV capacity went unused?", x=.03, ha="left",
                 fontsize=17, weight="bold")
    labels = [f"{r['workload']} / {r['max_new_tokens']}" for r in rows]
    unused = [int(r["unused_bytes"]) // int(r["bytes_per_position"]) for r in rows]
    left.bar_label(left.barh(labels, unused, height=.6, color="#166b70"), padding=5)
    left.set_title("Measured static cache", loc="left", weight="bold")
    left.set_xlabel("Unused positions by prompt / output limit")
    blocks = [4, 8, 16, 32]
    sums = [sum(int(r[f"estimated_b{b}_unused_positions"]) for r in rows) for b in blocks]
    right.bar_label(right.barh(["Static"] + [f"{b} per block" for b in blocks],
                               [sum(unused)] + sums, height=.6,
                               color=["#166b70"] + ["#bc5929"] * len(blocks)), padding=5)
    right.set_title("Static vs. estimated blocks", loc="left", weight="bold")
    right.set_xlabel("Unused positions summed across runs")
    for ax in (left, right):
        ax.invert_yaxis()
        ax.margins(x=.16)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=6)
    fig.text(.03, .045, "Qwen2.5-0.5B-Instruct   /   FP32   /   24 KiB per position   /   Final token snapshots, nine serial runs",
             fontsize=9)
    fig.tight_layout(rect=(.015, .09, 1, .95), w_pad=3)
    fig.savefig(path.with_suffix(".png"), dpi=145)


if __name__ == "__main__":
    main()
