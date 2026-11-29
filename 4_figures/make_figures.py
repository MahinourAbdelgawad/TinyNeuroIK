"""Draws the paper's three figures from the ESP32-S3 results.

Usage (from this folder):
    python make_figures.py                                  # uses ../3_results/board_run_used_in_paper
    python make_figures.py ../3_results/board_run_latest_firmware

Writes:
    fig1_latency.png   single-call latency of the three solvers (median, p99, p99.9, max)
    fig2_error.png     tip position error of the float32 and int8 networks
    fig3_size.png      model size in flash, with the one-quarter line expected under H1
Needs: numpy, pandas, matplotlib
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "3_results", "board_run_used_in_paper")
TEST_SET = os.path.join(HERE, "..", "3_results", "test_set.csv")

D1, L2, L3, L4 = 100.0, 120.0, 120.0, 80.0          # arm dimensions (mm), same as arm.h
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
GRID = "#e6e5e0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8a8983", "axes.labelcolor": "#52514e",
                     "xtick.color": "#52514e", "ytick.color": "#52514e"})


def tip_errors(pred_file):
    """Run the chip's predicted angles through forward kinematics; distance to the target in mm."""
    targets = pd.read_csv(TEST_SET, dtype={"id": str}).set_index("id")
    p = pd.read_csv(os.path.join(RES, pred_file), dtype={"id": str}).set_index("id")
    p = p[~p.index.str.startswith("S")]                  # the 200 random targets only
    q = p[["t1", "t2", "t3", "t4"]].values.astype(float)
    a2, a3 = q[:, 1], q[:, 1] + q[:, 2]
    ph = a3 + q[:, 3]
    r = L2 * np.cos(a2) + L3 * np.cos(a3) + L4 * np.cos(ph)
    xyz = np.stack([r * np.cos(q[:, 0]), r * np.sin(q[:, 0]),
                    D1 + L2 * np.sin(a2) + L3 * np.sin(a3) + L4 * np.sin(ph)], 1)
    return np.linalg.norm(xyz - targets.loc[p.index, ["x", "y", "z"]].values, axis=1)


# ---- Figure 1: latency percentiles, one line per solver (log scale) ----
lat = pd.read_csv(os.path.join(RES, "latency.csv"))
lat = lat[lat.condition == "baseline"]
cols = ["median_us", "p99_us", "p99_9_us", "max_us"]
fig, ax = plt.subplots(figsize=(7, 3.6))
for solver, name, color, marker in [("nn_f32", "NN float32", BLUE, "o"),
                                    ("nn_int8", "NN int8", ORANGE, "s"),
                                    ("closed_form", "Closed-form", GREEN, "^")]:
    v = lat[lat.solver == solver][cols].values[0]
    ax.plot(range(4), v, color=color, lw=2, marker=marker, ms=8, mec="white", mew=1.5)
    ax.text(3.12, v[3], name, va="center", fontsize=9.5)
    below = solver == "nn_int8"                          # int8 labels under its line, so they don't hit float32's
    for i, val in enumerate(v):
        ax.text(i, val / 1.13 if below else val * 1.13, f"{val:.1f}", ha="center",
                va="top" if below else "bottom", fontsize=8.5, color="#52514e")
ax.set_yscale("log")
ax.set_ylim(6, 260)
ax.set_yticks([10, 20, 50, 100, 200])
ax.set_yticklabels(["10", "20", "50", "100", "200"])
ax.minorticks_off()
ax.set_xticks(range(4))
ax.set_xticklabels(["median", "p99", "p99.9", "max"])
ax.set_xlim(-0.3, 4.0)
ax.set_ylabel("latency per call (µs, log scale)")
ax.yaxis.grid(True, color=GRID, lw=0.6)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig1_latency.png"), dpi=200, facecolor="white")

# ---- Figure 2: tip position error of the networks ----
ef, ei = tip_errors("predictions_nn_f32.csv"), tip_errors("predictions_nn_int8.csv")
ec = tip_errors("predictions_closed_form.csv")
stats = lambda e: [e.mean(), np.percentile(e, 95), e.max()]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
x, w = np.arange(3), 0.36
for k, (e, color, label) in enumerate([(ef, BLUE, "float32"), (ei, ORANGE, "int8")]):
    bars = ax[0].bar(x + (k - 0.5) * (w + 0.03), stats(e), w, color=color, label=label)
    for b, v in zip(bars, stats(e)):
        ax[0].text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.2f}", ha="center", fontsize=9)
ax[0].set_xticks(x)
ax[0].set_xticklabels(["mean", "95th percentile", "maximum"])
ax[0].set_ylabel("tip position error (mm)")
ax[0].set_ylim(0, max(stats(ei)[2], stats(ef)[2]) * 1.12)
ax[0].set_title("Error statistics, 200 targets, measured on the ESP32-S3", fontsize=10, loc="left")
ax[0].legend(frameon=False, loc="upper left")
ax[0].yaxis.grid(True, color=GRID, lw=0.6)
ax[0].set_axisbelow(True)
for e, color, label in [(ef, BLUE, "float32"), (ei, ORANGE, "int8")]:
    s = np.sort(e)
    ax[1].plot(s, 1 - np.arange(len(s)) / len(s), color=color, lw=2, label=label)
ax[1].set_yscale("log")
ax[1].set_xlabel("tip position error (mm)")
ax[1].set_ylabel("fraction of targets above this error")
ax[1].set_title("Error distribution (closed-form: below 0.001 mm)", fontsize=10, loc="left")
ax[1].grid(True, color=GRID, lw=0.6)
ax[1].legend(frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig2_error.png"), dpi=200, facecolor="white")

# ---- Figure 3: model size ----
mem = pd.read_csv(os.path.join(RES, "memory.csv")).set_index("item")["bytes"]
sf, si = mem["model size in flash (nn_f32)"] / 1024, mem["model size in flash (nn_int8)"] / 1024
fig, ax = plt.subplots(figsize=(5.2, 2.6))
bars = ax.barh(["float32", "int8"], [sf, si], color=[BLUE, ORANGE], height=0.5)
for b, v in zip(bars, [sf, si]):
    ax.text(v + 0.3, b.get_y() + b.get_height() / 2, f"{v:.2f} KiB", va="center", fontsize=9)
ax.axvline(sf / 4, color="#52514e", ls="--", lw=1)
ax.text(sf / 4 + 0.3, 1.42, f"one quarter of float32 (H1): {sf / 4:.2f} KiB", fontsize=8.5, color="#52514e")
ax.set_xlim(0, 25)
ax.set_ylim(-0.6, 1.7)
ax.invert_yaxis()
ax.set_xlabel("model size in flash (KiB)")
ax.xaxis.grid(True, color=GRID, lw=0.6)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig3_size.png"), dpi=200, facecolor="white")

print(f"results from: {os.path.abspath(RES)}")
print(f"float32 error mean {ef.mean():.2f} / max {ef.max():.2f} mm; int8 mean {ei.mean():.2f} / max {ei.max():.2f} mm; "
      f"closed-form max {ec.max():.1e} mm")
print(f"model size: float32 {sf:.2f} KiB, int8 {si:.2f} KiB, ratio {sf / si:.2f}")
print("wrote fig1_latency.png, fig2_error.png, fig3_size.png")
