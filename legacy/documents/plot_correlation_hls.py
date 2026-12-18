"""plot_correlation_hls.py

Correlation scatter plots comparing python-Student (QKeras), HLS C-simulation,
and FPGA-deployed HLS Student outputs — for fig:correlationScatterHLS.

Loads pre-computed prediction files produced by the ubOpenV2_firefly notebook:
  rad_scores/ubOpenV2_qkeras_prediction.dat   — QKeras student scores
  rad_scores/ubOpenV2_hls_prediction.dat      — HLS4ML C-sim scores
  tb_data/hw_results.dat                      — FPGA hardware scores

All three are on the same bg test set (16,358 samples).

Usage:
    python plot_correlation_hls.py

Outputs:
    /workspace/E2E4RAD/plots/methods/fig_correlationScatterHLS.pdf
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
RAD_SCORES = "/workspace/RAD_FPGA/saved_models/ubOpenV2/rad_scores"
TB_DATA    = "/workspace/RAD_FPGA/saved_models/hls/ubOpenV2_firefly/tb_data"

QKERAS_DAT      = os.path.join(RAD_SCORES, "ubOpenV2_qkeras_prediction.dat")
HLS_DAT         = os.path.join(RAD_SCORES, "ubOpenV2_hls_prediction.dat")
# hw_results.dat (bg-only run) OR all_hw_results.dat (bg+bnb+nue, use --fpga to override)
FPGA_DAT_DEFAULT = os.path.join(TB_DATA, "hw_results.dat")
FPGA_DAT_ALL     = os.path.join(TB_DATA, "all_hw_results.dat")

OUT_PATH   = "/workspace/E2E4RAD/plots/methods/fig_correlationScatterHLS.pdf"

import argparse
parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--fpga", default=None,
                    help="Path to FPGA hw_results.dat (auto-detected if omitted). "
                         "Either the original bg-only hw_results.dat or all_hw_results.dat "
                         "from prepare_fpga_inputs.py; the script trims to the bg set length.")
parser.add_argument("--out", default=OUT_PATH)
args = parser.parse_args()

if args.fpga:
    FPGA_DAT = args.fpga
elif os.path.exists(FPGA_DAT_DEFAULT):
    FPGA_DAT = FPGA_DAT_DEFAULT
elif os.path.exists(FPGA_DAT_ALL):
    FPGA_DAT = FPGA_DAT_ALL
    print(f"Using all_hw_results.dat (will trim to bg-set length).")
else:
    raise FileNotFoundError(
        "FPGA results not found. Copy hw_results.dat or all_hw_results.dat from the "
        "FPGA machine to:\n"
        f"  {FPGA_DAT_DEFAULT}\nor pass --fpga <path>."
    )

OUT_PATH = args.out
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

# ─────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────
print("Loading prediction files...")
y_qkeras = np.loadtxt(QKERAS_DAT).reshape(-1)
y_hls    = np.loadtxt(HLS_DAT).reshape(-1)
y_fpga   = np.loadtxt(FPGA_DAT).reshape(-1)

# Trim to common length (FPGA run may include padding samples)
n = min(len(y_qkeras), len(y_hls), len(y_fpga))
y_qkeras = y_qkeras[:n]
y_hls    = y_hls[:n]
y_fpga   = y_fpga[:n]
print(f"  Samples used: {n:,}")

# ─────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────
def metrics(a, b):
    diff = np.abs(a - b)
    return diff.mean(), diff.max()

mae_hls_q,  max_hls_q  = metrics(y_hls,  y_qkeras)
mae_fpga_q, max_fpga_q = metrics(y_fpga, y_qkeras)
mae_fpga_h, max_fpga_h = metrics(y_fpga, y_hls)

print(f"  HLS C-sim vs QKeras : MAE={mae_hls_q:.5f}  max={max_hls_q:.5f}")
print(f"  FPGA      vs QKeras : MAE={mae_fpga_q:.5f}  max={max_fpga_q:.5f}")
print(f"  FPGA      vs HLS    : MAE={mae_fpga_h:.5f}  max={max_fpga_h:.5f}")

# ─────────────────────────────────────────────
# PLOT — 3 panels side by side
# ─────────────────────────────────────────────
plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 16,
    "figure.titlesize": 18,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
})

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))

scatter_kw = dict(s=1, alpha=0.25, rasterized=True, color="#1f77b4", linewidths=0)

panels = [
    (y_hls,  y_qkeras, "HLS C-sim",   "Python Student (QKeras)",
     f"MAE={mae_hls_q:.4f},  max={max_hls_q:.4f}"),
    (y_fpga, y_qkeras, "FPGA-deployed HLS Student", "Python Student (QKeras)",
     f"MAE={mae_fpga_q:.4f},  max={max_fpga_q:.4f}"),
    (y_fpga, y_hls,    "FPGA-deployed HLS Student", "HLS C-sim",
     f"MAE={mae_fpga_h:.4f},  max={max_fpga_h:.4f}"),
]

for ax, (x, y, xlabel, ylabel, note) in zip(axes, panels):
    ax.scatter(x, y, **scatter_kw)

    lo = min(x.min(), y.min())
    hi = max(x.max(), y.max())
    ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.0, label="ideal")

    ax.set_xlabel(xlabel, fontsize=14)
    ax.set_ylabel(ylabel, fontsize=14)
    ax.set_title(note, fontsize=16)
    ax.legend(fontsize=12, markerscale=0)
    ax.grid(True, alpha=0.3)

plt.suptitle(
    f"Output correlation: python Student vs HLS C-sim vs FPGA  (n={n:,} BG samples)",
    fontsize=18, y=1.03,
)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
print(f"\nSaved → {OUT_PATH}")
plt.close()
