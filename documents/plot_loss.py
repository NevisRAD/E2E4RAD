"""plot_loss.py

Plot training loss curves from training.log for fig:lossTrain.

Usage:
    python plot_loss.py

Outputs:
    /workspace/E2E4RAD/plots/methods/fig_lossTrain.pdf
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
LOG_PATH  = "/workspace/RAD_FPGA/saved_models/ubOpenV2/training.log"
OUT_PATH  = "/workspace/E2E4RAD/plots/methods/fig_lossTrain.pdf"

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

# ─────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────
df = pd.read_csv(LOG_PATH)
# columns: epoch, teacher_bg, teacher_oe, teacher_val, student_val

# ─────────────────────────────────────────────
# PLOT
# ─────────────────────────────────────────────
fig, ax1 = plt.subplots(figsize=(7, 4.5))

color_t = "#1f77b4"  # blue family for teacher
color_s = "#d62728"  # red for student

ax1.plot(df["epoch"], df["teacher_bg"],  color=color_t, linestyle="-",
         linewidth=1.6, label="Teacher train (BG)")
ax1.plot(df["epoch"], df["teacher_oe"],  color=color_t, linestyle=":",
         linewidth=1.6, label="Teacher train (OE signal)")
ax1.plot(df["epoch"], df["teacher_val"], color=color_t, linestyle="--",
         linewidth=1.6, label="Teacher val")

ax2 = ax1.twinx()
ax2.plot(df["epoch"], df["student_val"], color=color_s, linestyle="-",
         linewidth=1.6, label="Student val")

ax1.set_xlabel("Epoch", fontsize=12)
ax1.set_ylabel("Teacher loss (nonzero-pixel MSE)", fontsize=11, color=color_t)
ax2.set_ylabel("Student loss (MAE)", fontsize=11, color=color_s)

ax1.tick_params(axis="y", labelcolor=color_t)
ax2.tick_params(axis="y", labelcolor=color_s)

ax1.set_xlim(1, df["epoch"].max())
ax1.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
ax1.grid(True, alpha=0.3)

# Combined legend
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc="upper right")

plt.title("Co-learning training loss curves", fontsize=13)
plt.tight_layout()
plt.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
print(f"Saved → {OUT_PATH}")
plt.close()
