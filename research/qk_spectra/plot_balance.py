"""Recreate the paired Slope MP comparison from the stored tables."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
INK, MUTED, TEAL, AMBER = "#163447", "#4a6274", "#04776F", "#b34c14"


def gaps(size, arch):
    with (HERE / f"layers_{size}.csv").open() as f:
        rows = {
            (r["layer"], r["role"], r["opt"]): r for r in csv.DictReader(f) if r["arch"] == arch
        }
    points = []
    for i in range(24):
        for role in ("Q", "K"):
            a, m = [rows[str(i), role, opt] for opt in ("adamw", "muon")]
            if all(r[p + "_eligible"] == "True" for r in (a, m) for p in ("raw", "balanced")):
                points.append(
                    [float(m[p + "_slope"]) - float(a[p + "_slope"]) for p in ("raw", "balanced")]
                )
    return np.array(points)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK})
    fig = plt.figure(figsize=(12, 7.75))
    fig.text(
        0.07,
        0.926,
        "OPENTOME    /    QUERY AND KEY PROJECTIONS",
        fontsize=11,
        weight="bold",
        color=TEAL,
    )
    fig.text(
        0.07,
        0.855,
        "How much does balancing change the optimizer gap?",
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.07,
        0.805,
        "Each point compares Muon with AdamW at the same layer and projection. Points on the diagonal keep the same gap.",
        fontsize=11.4,
        color=MUTED,
    )
    fig.text(
        0.07, 0.745, "Slope MP exponent difference  ·  Muon − AdamW", fontsize=12, weight="bold"
    )
    for j, (arch, title, limits, ticks) in enumerate(
        [
            ("transformer", "Transformer++", (-1.42, 0.72), [-1.2, -0.8, -0.4, 0, 0.4]),
            ("gla", "Gated linear attention", (-0.45, 4.15), [0, 1, 2, 3, 4]),
        ]
    ):
        ax = fig.add_axes([0.07 + 0.472 * j, 0.173, 0.385, 0.498])
        ax.set_xlim(*limits)
        ax.set_ylim(*limits)
        ax.set_aspect("equal")
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0, pad=5, colors=MUTED, labelsize=10)
        ax.set_axisbelow(True)
        ax.grid(color="#e2e9ed", lw=0.7)
        ax.axvline(0, color="#96a9b3", lw=1)
        ax.axhline(0, color="#96a9b3", lw=1)
        ax.plot(limits, limits, color="#667887", ls="--", lw=1.1, zorder=1)
        ax.set_title(title, loc="left", weight="bold", color=INK, pad=10, fontsize=14)
        for size, label, color, marker in [("340m", "340M", AMBER, "^"), ("1b", "1B", TEAL, "o")]:
            x, y = gaps(size, arch).T
            ax.scatter(
                x,
                y,
                color=color,
                s=40,
                alpha=0.78,
                edgecolor="white",
                lw=0.6,
                marker=marker,
                label=f"{label}   ({len(x)})",
                zorder=3,
            )
        ax.set_xlabel("Before balancing", labelpad=6, color=INK)
        ax.set_ylabel("After balancing", labelpad=6, color=INK)
        ax.legend(loc="upper left", fontsize=10, frameon=False, handletextpad=0.25, labelcolor=INK)
    fig.text(
        0.07,
        0.06,
        "Only projections eligible under both optimizers before and after balancing enter the plot. Axis ranges differ by architecture.",
        fontsize=10.5,
        color=MUTED,
    )
    fig.savefig(HERE / "balance.png", dpi=145)


if __name__ == "__main__":
    main()
