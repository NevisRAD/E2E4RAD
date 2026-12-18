"""plot_efficiency_purity.py

Plot efficiency-purity curves for signal selection.

  Efficiency = TP / (TP + FN) = selected_sig / all_sig
  Purity     = TP / (TP + FP) = selected_sig / all_selected

Signal labels in scores.csv:
  0 = background
  1 = CC nu_mu  (BNB)
  2 = CC nu_e   (BNB CC nue + nue_WithWire)
  3 = NC nu_mu  (BNB)
  4 = NC nu_e   (BNB)

Usage — model comparison:
  python plot_efficiency_purity.py \\
      --csv /path/to/rad_scores/scores.csv \\
      --output /path/to/rad_scores/efficiency_purity

  Default column auto-detection skips 'entry' and 'label', so it will
  plot raw_adc_sum, norm_adc_sum, teacher_score, student_score
  (plus any HLS columns appended to the CSV).

Usage — combined two-panel plot:
  python plot_efficiency_purity.py \\
      --csv  rad_scores/scores_plane2.csv \\
      --csv2 rad_scores/scores_plane0.csv \\
      --cols teacher_score student_score \\
      --labels "Teacher (MSE)" "Student" \\
      --title  "Plane 2" --title2 "Plane 0" \\
      --output rad_scores/eff_purity_combined
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, auc


# ─────────────────────────────────────────────
# DEFAULTS (used when run without arguments)
# ─────────────────────────────────────────────
BASE_DIR       = "/nevis/riverside/data/sc5303/RAD/E2E4RAD/ubOpenV2/data"
DEFAULT_CSV    = f"{BASE_DIR}/anomaly_model/student_qkeras/rad_scores/scores.csv"
DEFAULT_OUTPUT = f"{BASE_DIR}/anomaly_model/student_qkeras/rad_scores/efficiency_purity"

# Friendly display names for the auto-detected columns in scores.csv
COLUMN_LABELS = {
    'raw_adc_sum':       'Raw ADC sum',
    'norm_adc_sum':      'Normalized ADC sum',
    'teacher_score':     'FireflyT (teacher MSE)',
    'student_score':     'Firefly_uBV2_64 (student)',
    'student_hls_score': 'Firefly_uBV2_64 HLS',
}

# Signal categories: (label_int, filename_suffix, display_title)
SIGNAL_CATEGORIES = [
    (1, "cc_numu", "CC νμ"),
    (2, "cc_nue",  "CC νe"),
    (3, "nc_numu", "NC νμ"),
    (4, "nc_nue",  "NC νe"),
]


# ─────────────────────────────────────────────
# CORE FUNCTION
# ─────────────────────────────────────────────
def efficiency_purity_curve(scores_bg, scores_sig):
    """
    Compute efficiency-purity curve using sklearn precision_recall_curve.

    precision_recall_curve treats label=1 as the positive class:
      precision = purity     = TP / (TP + FP)
      recall    = efficiency = TP / (TP + FN)

    Returns:
      efficiency (recall) — shape (N,), descending threshold order
      purity (precision)  — shape (N,)
      area under curve
    """
    labels = np.concatenate([np.ones(len(scores_sig)), np.zeros(len(scores_bg))])
    scores = np.concatenate([scores_sig, scores_bg])
    precision, recall, _ = precision_recall_curve(labels, scores)
    area = auc(recall, precision)
    return recall, precision, area   # (efficiency, purity, auc)


def plot_curves(df, score_cols, legend_labels, output_path, title,
               sig_label=1, df2=None, title2=None):
    fig, ax = plt.subplots(figsize=(8, 6))

    prop_cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']

    datasets = [(df, '-', title)]
    if df2 is not None:
        datasets.append((df2, '--', title2))

    for frame, linestyle, frame_label in datasets:
        df_bg  = frame[frame['label'] == 0]
        df_sig = frame[frame['label'] == sig_label]
        print(f"\n[{frame_label}]  background: {len(df_bg):,}  |  signal (label={sig_label}): {len(df_sig):,}")

        for i, (col, label) in enumerate(zip(score_cols, legend_labels)):
            eff, pur, area = efficiency_purity_curve(
                df_bg[col].values, df_sig[col].values
            )
            legend_entry = f"{label}  [{frame_label}]  (AUC={area:.3f})" if df2 is not None \
                           else f"{label}  (AUC={area:.3f})"
            ax.plot(eff, pur, label=legend_entry,
                    linewidth=1.8, linestyle=linestyle,
                    color=prop_cycle[i % len(prop_cycle)])
            print(f"  {label}: AUC = {area:.4f}")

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
        description="Plot efficiency-purity curves for signal selection.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('--csv',    default=DEFAULT_CSV,    help='Path to scores CSV (must have "label" column)')
    parser.add_argument('--csv2',   default=None,           help='Optional second CSV for a combined two-panel plot')
    parser.add_argument('--output', default=DEFAULT_OUTPUT,
                        help='Output path prefix (category suffix + .png appended automatically)')
    parser.add_argument('--cols',   nargs='+', default=None, help='Score columns to plot (default: all except entry/label)')
    parser.add_argument('--labels', nargs='+', default=None, help='Legend labels for each curve (default: friendly column names)')
    parser.add_argument('--title',  default='Efficiency vs Purity', help='Base plot title')
    parser.add_argument('--title2', default=None,           help='Title for panel 2 (only used with --csv2)')
    args = parser.parse_args()

    def load_and_validate(path):
        print(f"Loading {path}...")
        df = pd.read_csv(path)
        if 'label' not in df.columns:
            raise ValueError(f"CSV must contain a 'label' column: {path}")
        return df

    df  = load_and_validate(args.csv)
    df2 = load_and_validate(args.csv2) if args.csv2 else None

    # Determine which columns to plot
    excluded = {'entry', 'label'}
    if args.cols:
        score_cols = args.cols
        for c in score_cols:
            if c not in df.columns:
                raise ValueError(f"Column '{c}' not found in CSV. Available: {list(df.columns)}")
    else:
        score_cols = [c for c in df.columns if c not in excluded]

    # Determine legend labels
    if args.labels:
        if len(args.labels) != len(score_cols):
            raise ValueError(f"--labels ({len(args.labels)}) must match --cols ({len(score_cols)}).")
        legend_labels = args.labels
    else:
        legend_labels = [COLUMN_LABELS.get(c, c) for c in score_cols]

    title2 = args.title2 or (args.title + " (2)" if df2 is not None else None)

    # Output path prefix: strip trailing .png if user accidentally included it
    out_prefix = args.output
    if out_prefix.endswith('.png'):
        out_prefix = out_prefix[:-4]

    print(f"Curves ({len(score_cols)}): {list(zip(score_cols, legend_labels))}")

    for sig_label, suffix, sig_title in SIGNAL_CATEGORIES:
        present = (df['label'] == sig_label).sum()
        if present == 0:
            print(f"\n=== Skipping {sig_title} (label={sig_label}) — no entries in CSV ===")
            continue
        out_path = f"{out_prefix}_{suffix}.png"
        print(f"\n=== {sig_title} signal (label={sig_label}) ===")
        plot_curves(df, score_cols, legend_labels, out_path,
                    f"{args.title} — {sig_title}",
                    sig_label=sig_label, df2=df2, title2=title2)

    print("Done!")


if __name__ == '__main__':
    main()
