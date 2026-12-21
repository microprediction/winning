"""Plot the six-setting repeat from the CSV in this directory."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import csv

with open("qk_zoom.csv") as h:
    rows = list(csv.DictReader(h))
xs = sorted({float(r["logvar_sd"]) for r in rows})


def values(field, x):
    return np.array([float(r[field]) for r in rows if float(r["logvar_sd"]) == x])


assert all(r["converged"] == "True" for r in rows)
ink = "#102F40"
muted = "#475F70"
teal = "#007868"
blue = "#405ABC"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ink, "font.size": 12})
fig = plt.figure(figsize=(11.8, 7.6), facecolor="white")
fig.text(0.075, 0.932, "ATTENTION   /   SYNTHETIC CONTROL", fontsize=11, weight="bold", color=teal)
fig.text(
    0.075, 0.86, "Same attention scores, different fitted exponents", fontsize=24, weight="bold"
)
fig.text(
    0.075,
    0.803,
    "32 untrained query–key pairs  ·  512 × 512 matrices  ·  medians and middle 50% of 64 fits",
    fontsize=13,
    color=muted,
)
ax = fig.add_axes([0.102, 0.248, 0.675, 0.447])
ax.set_xlim(0.992, 1.51)
ax.set_ylim(1.55, 3.98)
ax.set_xticks(xs)
ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
ax.set_yticks([1.6, 2, 2.4, 2.8, 3.2, 3.6])
ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
ax.tick_params(length=0, pad=9, colors=muted, labelsize=11.5)
for s in ax.spines.values():
    s.set_visible(False)
ax.grid(axis="y", color="#dce5eb", lw=0.85)
ax.set_axisbelow(True)
ax.text(0, 1.035, "Fitted density exponent α", transform=ax.transAxes, fontsize=12, weight="bold")
ax.axhline(2, color="#465863", ls=(0, (5, 4)), lw=1.4)
for key, color, name in [("mle", blue, "MLE"), ("alpha", teal, "Sharp MP")]:
    lo, mid, hi = np.array([np.quantile(values(key, x), [0.25, 0.50, 0.75]) for x in xs]).T
    ax.fill_between(xs, lo, hi, color=color, alpha=0.13, lw=0)
    ax.plot(xs, mid, lw=2.8, color=color, marker="o", markersize=8, mec="white", mew=1.2)
    ax.text(
        1.519, mid[-1], name, color=color, fontsize=13.5, weight="bold", va="center", clip_on=False
    )
    ax.annotate(
        f"{mid[-2]:.2f}",
        (xs[-2], mid[-2]),
        xytext=(0, 19 if key == "mle" else -26),
        textcoords="offset points",
        weight="bold",
        ha="center",
        color=color,
        fontsize=12.5,
    )
ax.set_xlabel(
    "Standard deviation of log variance across rotary pairs (s)",
    fontsize=12,
    labelpad=14,
    color=ink,
)
fig.add_artist(
    plt.Line2D([0.075, 0.929], [0.126, 0.126], transform=fig.transFigure, color="#c7d6dc", lw=1)
)
fig.text(
    0.075,
    0.079,
    "Each rotary pair gets a lognormal multiplier on Q and its reciprocal on K. The dashed line marks α = 2.",
    fontsize=11.35,
    color=muted,
)
fig.text(
    0.075,
    0.04,
    "Largest absolute change in any tested logit < 7 × 10⁻¹⁵. The sweep range follows an exploratory run.",
    fontsize=11.35,
    color=muted,
)
fig.savefig("QK_rescaling.png", dpi=160)
