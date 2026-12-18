"""plot_performance.py

Generate efficiency vs mis-id rate curves for fig:performanceNue and fig:performanceBNB.

Efficiency  = TP / (TP + FN) = selected_sig / all_sig        (= recall)
Mis-id rate = FP / (TP + FP) = selected_bg  / all_selected   (= 1 - precision)

Usage (with FPGA scores available):
    python plot_performance.py

Usage (without FPGA scores, skips hls_fpga_score column):
    python plot_performance.py --csv /workspace/RAD_FPGA/saved_models/ubOpenV2/rad_scores/scores.csv

Inputs:
    /workspace/E2E4RAD/data/scores_with_fpga.csv  (default, includes hls_fpga_score)

Outputs:
    /workspace/E2E4RAD/plots/performance/fig_performanceNue.pdf
    /workspace/E2E4RAD/plots/performance/fig_performanceBNB.pdf
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, auc

# ─────────────────────────────────────────────
# DEFAULTS
# ─────────────────────────────────────────────
DEFAULT_CSV = "/workspace/E2E4RAD/data/scores_with_fpga.csv"
FALLBACK_CSV = "/workspace/RAD_FPGA/saved_models/ubOpenV2/rad_scores/scores.csv"

OUT_NUE = "/workspace/E2E4RAD/plots/performance/fig_performanceNue.pdf"
OUT_BNB = "/workspace/E2E4RAD/plots/performance/fig_performanceBNB.pdf"

# Score columns and display names (in plot order).
# hls_fpga_score is added conditionally if present in the CSV.
SCORE_DEFS = [
    ("raw_adc_sum",    "Raw ADC sum"),
    ("norm_adc_sum",   "Normalized ADC sum"),
    ("teacher_score",  "Teacher MSE (OE)"),
    ("student_score",  "Python Student (OE)"),
    ("hls_fpga_score", "FPGA-deployed HLS Student"),
]


def efficiency_misid_curve(scores_bg, scores_sig):
    labels = np.concatenate([np.ones(len(scores_sig)), np.zeros(len(scores_bg))])
    scores = np.concatenate([scores_sig, scores_bg])
    precision, recall, _ = precision_recall_curve(labels, scores)
    misid = 1.0 - precision
    return recall, misid, auc(recall, misid)


def plot_signal(df, out_path, sig_label, sig_name, score_cols, legend_labels):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    df_bg  = df[df["label"] == 0]
    df_sig = df[df["label"] == sig_label]
    print(f"\n[{sig_name}]  bg: {len(df_bg):,}  sig: {len(df_sig):,}")

    fig, ax = plt.subplots(figsize=(7, 5.5))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for i, (col, lbl) in enumerate(zip(score_cols, legend_labels)):
        bg_scores  = df_bg[col].dropna().values
        sig_scores = df_sig[col].dropna().values
        if len(sig_scores) == 0 or len(bg_scores) == 0:
            print(f"  Skipping {col}: no data")
            continue
        eff, misid, area = efficiency_misid_curve(bg_scores, sig_scores)
        ax.plot(eff, misid, label=f"{lbl}  (AUC={area:.3f})",
                linewidth=1.8, color=colors[i % len(colors)])
        print(f"  {lbl}: AUC = {area:.4f}")

    ax.set_xlabel("Efficiency",   fontsize=12)
    ax.set_ylabel("Mis-id Rate",  fontsize=12)
    ax.set_title(f"Efficiency–Mis-id Rate: {sig_name}", fontsize=13)
    ax.legend(fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"  Saved → {out_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", default=None,
                        help="Path to scores CSV (default: scores_with_fpga.csv if it "
                             "exists, else fallback to scores.csv without FPGA column)")
    args = parser.parse_args()

    # Auto-select CSV
    if args.csv:
        csv_path = args.csv
    elif os.path.exists(DEFAULT_CSV):
        csv_path = DEFAULT_CSV
    else:
        print(f"  {DEFAULT_CSV} not found, falling back to {FALLBACK_CSV}")
        csv_path = FALLBACK_CSV

    print(f"Loading {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"  Rows: {len(df)}  Columns: {list(df.columns)}")

    # Build list of (col, label) pairs that actually exist in the CSV
    score_cols, legend_labels = [], []
    for col, lbl in SCORE_DEFS:
        if col in df.columns:
            score_cols.append(col)
            legend_labels.append(lbl)
        else:
            print(f"  Note: column '{col}' not found, skipping.")

    plot_signal(df, OUT_NUE, sig_label=2,
                sig_name=r"$\nu_e$ CC (NUE)",
                score_cols=score_cols, legend_labels=legend_labels)

    plot_signal(df, OUT_BNB, sig_label=1,
                sig_name=r"BNB $\nu_{\mu}$ CC",
                score_cols=score_cols, legend_labels=legend_labels)

    print("\nDone.")


if __name__ == "__main__":
    main()
