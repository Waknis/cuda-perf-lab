"""Render the README figure from the RTX 5060 Ti CSVs. Requires Matplotlib 3.6+."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "rtx_5060_ti"
OUTPUT = ROOT / "docs" / "figures" / "kernel-latency.png"

INK = "#17283b"
MUTED = "#4b5b6b"
GRID = "#dce3e9"
TEAL = "#006c66"
PURPLE = "#694099"


def median_latencies(filename, dimensions):
    timings = {}
    with (RESULTS / filename).open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            shape = tuple(int(row[key]) for key in dimensions)
            timings.setdefault(shape, {})[row["variant"]] = float(row["latency_median_us"])
    return timings


def style_axes(ax, labels):
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_ylim(len(labels) - 0.45, -0.55)
    ax.tick_params(axis="both", colors=MUTED, length=0, pad=7, labelsize=12)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)


def value_label(ax, x, y, label, side):
    ax.annotate(
        label, (x, y), xytext=(8 * side, 0), textcoords="offset points",
        ha="left" if side > 0 else "right", va="center", color=INK, fontsize=11.5,
    )


def main():
    reductions = median_latencies("reduction_results.csv", ["n"])
    softmax = median_latencies("softmax_results.csv", ["rows", "cols"])

    fig = plt.figure(figsize=(7.1, 7), facecolor="white")
    fig.text(0.05, 0.958, "RTX 5060 Ti  /  FP32", color=MUTED, size=12, weight="bold")
    fig.text(0.05, 0.889, "Vectorized reduction vs. CUB", color=INK, size=19, weight="bold")
    fig.text(0.05, 0.843, "float4 median ÷ CUB median  ·  1× is equal latency", color=MUTED, size=12.5)

    ax = fig.add_axes([0.245, 0.591, 0.69, 0.218])
    style_axes(ax, [f"{n:,}" for (n,) in reductions])
    ratios = [r["vectorized_float4"] / r["cub_baseline"] for r in reductions.values()]
    span = max(max(ratios) - min(1, min(ratios)), 0.1)
    ax.set_xlim(min(1, min(ratios)) - span * 0.08, max(1, max(ratios)) + span * 0.25)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}×"))
    ax.axvline(1, color=MUTED, linestyle="--", linewidth=1.4)
    for y, ratio in enumerate(ratios):
        ax.plot([1, ratio], [y, y], color=TEAL, linewidth=2)
        ax.plot(ratio, y, "D", color=TEAL, markersize=7)
        value_label(ax, ratio, y, f"{ratio:.3f}×", 1)
    ax.set_ylabel("Elements", color=MUTED, fontsize=11)

    fig.text(0.05, 0.440, "Row-wise softmax", color=INK, size=19, weight="bold")
    fig.text(0.05, 0.394, "Median latency in µs  ·  lower is faster", color=MUTED, size=12.5)
    ax = fig.add_axes([0.265, 0.072, 0.67, 0.230])
    style_axes(ax, [f"{r:,} × {c:,}" for r, c in softmax])
    warp = [s["warp_small_row"] for s in softmax.values()]
    block = [s["block_reduce"] for s in softmax.values()]
    ax.set_xlim(0, max(warp + block) * 1.17)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.plot(warp, range(len(warp)), "D", color=TEAL, markersize=7, label="Warp per row")
    ax.plot(block, range(len(block)), "o", color=PURPLE, markersize=8, label="Block per row")
    for y, (w, b) in enumerate(zip(warp, block)):
        ax.plot([w, b], [y, y], color="#a1afb9", linewidth=2, zorder=1)
        left, right = sorted((w, b))
        value_label(ax, left, y, f"{left:.1f}", -1)
        value_label(ax, right, y, f"{right:.1f}", 1)
    ax.legend(
        loc="lower left", bbox_to_anchor=(-0.32, 1.02), ncol=2,
        frameon=False, handletextpad=0.2, columnspacing=1.2, fontsize=12, labelcolor=INK,
    )
    ax.set_ylabel("Rows × columns", color=MUTED, fontsize=11)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
