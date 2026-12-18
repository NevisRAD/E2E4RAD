"""plot_correlation.py

Scatter plot of Teacher MSE vs Student output for fig:correlationScatter.

Usage:
    python plot_correlation.py

Inputs:
    /workspace/RAD_FPGA/saved_models/ubOpenV2/rad_scores/scores.csv
        columns: entry, label, raw_adc_sum, norm_adc_sum, teacher_score, student_score
        label: 0=bg, 1=BNB, 2=nue

Outputs:
    /workspace/E2E4RAD/plots/methods/fig_correlationScatter.pdf
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
CSV_PATH = "/workspace/RAD_FPGA/saved_models/ubOpenV2/rad_scores/scores.csv"
OUT_PATH = "/workspace/E2E4RAD/plots/methods/fig_correlationScatter.pdf"

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

# ─────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────
df = pd.read_csv(CSV_PATH)

label_cfg = {
    0: ("Cosmic (BG)",           "#1f77b4", 0.25, 4),
    1: ("BNB $\\nu_{\\mu}$ CC", "#ff7f0e", 0.7,  8),
    2: ("$\\nu_e$ CC",           "#d62728", 0.8,  8),
}

# ─────────────────────────────────────────────
# PLOT
# ─────────────────────────────────────────────
plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 16,
    "figure.titlesize": 18,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
})

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharex=True, sharey=True)

for ax, lbl in zip(axes, [0, 1, 2]):
    name, color, alpha, size = label_cfg[lbl]
    sub = df[df["label"] == lbl]

    x = sub["teacher_score"].values
    y = sub["student_score"].values
    r = np.corrcoef(x, y)[0, 1] if len(sub) > 1 else np.nan

    ax.scatter(x, y,
               s=size, alpha=alpha, color=color,
               linewidths=0, rasterized=True)

    ax.set_title(f"{name}\n(n={len(sub):,}, r={r:.3f})", fontsize=16)
    ax.set_xlabel("Teacher MSE (nonzero-pixel)", fontsize=14)
    ax.set_xlim(0.0, 0.25)
    ax.set_ylim(0.0, 4.0)
    ax.grid(True, alpha=0.3)

axes[0].set_ylabel("Student output", fontsize=14)
fig.suptitle("Teacher-Student score correlation by class", fontsize=18, y=1.02)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
print(f"Saved → {OUT_PATH}")
plt.close()
