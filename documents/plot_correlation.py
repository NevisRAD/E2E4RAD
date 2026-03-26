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
import matplotlib.colors as mcolors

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
# COMPUTE PEARSON CORRELATION (all samples)
# ─────────────────────────────────────────────
r = np.corrcoef(df["teacher_score"], df["student_score"])[0, 1]

# ─────────────────────────────────────────────
# PLOT
# ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 5.5))

# Draw a reference diagonal (perfect correlation guide)
all_x = df["teacher_score"].values
x_line = np.linspace(all_x.min(), all_x.max(), 200)
# fit a line for reference
coeffs = np.polyfit(df["teacher_score"], df["student_score"], 1)
ax.plot(x_line, np.polyval(coeffs, x_line),
        color="gray", linewidth=1.0, linestyle="--", zorder=1, label="Linear fit")

for lbl, (name, color, alpha, size) in label_cfg.items():
    sub = df[df["label"] == lbl]
    ax.scatter(sub["teacher_score"], sub["student_score"],
               s=size, alpha=alpha, color=color, label=f"{name} (n={len(sub):,})",
               linewidths=0, rasterized=True)

ax.set_xlabel("Teacher MSE (nonzero-pixel)", fontsize=12)
ax.set_ylabel("Student output", fontsize=12)
ax.set_title(f"Teacher–Student score correlation  ($r={r:.3f}$)", fontsize=12)
ax.legend(fontsize=9, markerscale=2.5)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
print(f"Saved → {OUT_PATH}")
plt.close()
