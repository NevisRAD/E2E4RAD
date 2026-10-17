"""plot_efficiency_purity_oe_numuNC.py

Plot efficiency-purity curves for the OE model trained with numuNC outliers
(train_student_qkeras_numuNC.py).

  Efficiency = TP / (TP + FN) = selected_sig / all_sig
  Purity     = TP / (TP + FP) = selected_sig / all_selected

Usage — default (numuNC OE model scores):
  python plot_efficiency_purity_oe_numuNC.py

Usage — compare numuNC OE model against baseline:
  python plot_efficiency_purity_oe_numuNC.py \\
      --csv  student_qkeras_numuNC/rad_scores/scores.csv \\
      --csv2 anomaly_model/rad_scores/scores.csv \\
      --cols teacher_score student_score \\
      --labels "numuNC OE teacher" "numuNC OE student" \\
      --title "numuNC OE model" --title2 "Baseline" \\
      --output student_qkeras_numuNC/rad_scores/eff_purity_comparison.png
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, auc


# ─────────────────────────────────────────────
# DEFAULTS
# ─────────────────────────────────────────────
BASE_DIR       = "/nevis/riverside/data/sc5303/RAD/E2E4RAD/ubOpenV2/data"
DEFAULT_CSV    = f"{BASE_DIR}/anomaly_model/student_qkeras_numuNC/rad_scores/scores.csv"
DEFAULT_OUTPUT = f"{BASE_DIR}/anomaly_model/student_qkeras_numuNC/rad_scores/efficiency_purity"

COLUMN_LABELS = {
    "raw_adc_sum":   "Raw ADC sum",
    "norm_adc_sum":  "Normalized ADC sum",
    "teacher_score": "FireflyT-tight (teacher MSE, OE numuNC)",
    "student_score": "Firefly_uBV2_64 (student, OE numuNC)",
}


# ─────────────────────────────────────────────
# CORE FUNCTIONS
# ─────────────────────────────────────────────
def efficiency_purity_curve(scores_bg, scores_sig):
    """
    Returns (efficiency, purity, auc_score) using sklearn precision_recall_curve.
    precision = purity, recall = efficiency.
    """
    labels = np.concatenate([np.ones(len(scores_sig)), np.zeros(len(scores_bg))])
    scores = np.concatenate([scores_sig, scores_bg])
    precision, recall, _ = precision_recall_curve(labels, scores)
    return recall, precision, auc(recall, precision)


def plot_curves(df, score_cols, legend_labels, output_path, title,
                sig_label=1, df2=None, title2=None):
    fig, ax = plt.subplots(figsize=(8, 6))
    colors  = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    datasets = [(df, "-", title)]
    if df2 is not None:
        datasets.append((df2, "--", title2))

    for frame, ls, frame_label in datasets:
        df_bg  = frame[frame["label"] == 0]
        df_sig = frame[frame["label"] == sig_label]
        print(f"\n[{frame_label}]  bg: {len(df_bg):,}  |  sig (label={sig_label}): {len(df_sig):,}")

        for i, (col, lbl) in enumerate(zip(score_cols, legend_labels)):
            eff, pur, area = efficiency_purity_curve(df_bg[col].values, df_sig[col].values)
            entry = (f"{lbl}  [{frame_label}]  (AUC={area:.3f})"
                     if df2 is not None else f"{lbl}  (AUC={area:.3f})")
            ax.plot(eff, pur, label=entry, linewidth=1.8,
                    linestyle=ls, color=colors[i % len(colors)])
            print(f"  {lbl}: AUC = {area:.4f}")

    ax.set_xlabel("Efficiency", fontsize=12)
    ax.set_ylabel("Purity",     fontsize=12)
    ax.set_title(title if df2 is None else f"{title}  vs  {title2}", fontsize=13)
    ax.legend(fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"\n  Saved → {output_path}")
    plt.close()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Plot efficiency-purity curves for the numuNC OE combined model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--csv",    default=DEFAULT_CSV)
    parser.add_argument("--csv2",   default=None,
                        help="Optional second CSV to overlay (e.g. baseline scores)")
    parser.add_argument("--output", default=DEFAULT_OUTPUT,
                        help="Output path prefix (_bnb.png / _nue.png appended) "
                             "or full .png path")
    parser.add_argument("--cols",   nargs="+", default=None,
                        help="Score columns to plot (default: all except entry/label)")
    parser.add_argument("--labels", nargs="+", default=None,
                        help="Legend labels (must match --cols count)")
    parser.add_argument("--title",  default="Efficiency vs Purity  [OE numuNC model]")
    parser.add_argument("--title2", default=None)
    args = parser.parse_args()

    def load_csv(path):
        print(f"Loading {path}...")
        df = pd.read_csv(path)
        if "label" not in df.columns:
            raise ValueError(f"CSV must have a 'label' column: {path}")
        return df

    df  = load_csv(args.csv)
    df2 = load_csv(args.csv2) if args.csv2 else None

    excluded   = {"entry", "label"}
    score_cols = args.cols if args.cols else [c for c in df.columns if c not in excluded]
    for c in score_cols:
        if c not in df.columns:
            raise ValueError(f"Column '{c}' not found. Available: {list(df.columns)}")

    if args.labels:
        if len(args.labels) != len(score_cols):
            raise ValueError(f"--labels ({len(args.labels)}) must match --cols ({len(score_cols)})")
        legend_labels = args.labels
    else:
        legend_labels = [COLUMN_LABELS.get(c, c) for c in score_cols]

    title2 = args.title2 or (args.title + " (2)" if df2 is not None else None)

    out = args.output
    if out.endswith(".png"):
        out_bnb = out.replace(".png", "_bnb.png")
        out_nue = out.replace(".png", "_nue.png")
    else:
        out_bnb = out + "_bnb.png"
        out_nue = out + "_nue.png"

    print(f"Curves: {list(zip(score_cols, legend_labels))}")

    print("\n=== BNB signal (label=1) ===")
    plot_curves(df, score_cols, legend_labels, out_bnb,
                f"{args.title} — BNB (νμ CC)",
                sig_label=1, df2=df2, title2=title2)

    print("\n=== NUE signal (label=2) ===")
    plot_curves(df, score_cols, legend_labels, out_nue,
                f"{args.title} — NUE (νe)",
                sig_label=2, df2=df2, title2=title2)

    print("Done!")


if __name__ == "__main__":
    main()
