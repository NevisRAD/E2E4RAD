"""collect_fpga_scores.py

Merge FPGA hw_results.dat with the existing scores.csv to add an
`hls_fpga_score` column.

Prerequisites:
  1. Run prepare_fpga_inputs.py to generate tb_data/all_inputs.dat
  2. Run FPGA inference:
       cd /workspace/RAD_FPGA/saved_models/hls/ubOpenV2_firefly
       ./host -x ./build_hw_rel/kernel_wrapper.xclbin \\
              -i tb_data/all_inputs.dat \\
              -o tb_data/all_hw_results.dat

The /workspace/... paths in this file are those of the container on the FPGA
server, where the script runs.

Usage:
    python collect_fpga_scores.py [--hw_results PATH] [--out PATH]

Outputs:
    /workspace/E2E4RAD/data/scores_with_fpga.csv
"""

import argparse
import os
import numpy as np
import pandas as pd

# ─────────────────────────────────────────────
# DEFAULTS
# ─────────────────────────────────────────────
HLS_DIR       = "/workspace/RAD_FPGA/saved_models/hls/ubOpenV2_firefly"
DEFAULT_HW    = os.path.join(HLS_DIR, "tb_data/all_hw_results.dat")
DEFAULT_LABELS= os.path.join(HLS_DIR, "tb_data/all_labels.npy")
DEFAULT_CSV   = "/workspace/RAD_FPGA/saved_models/ubOpenV2/rad_scores/scores.csv"
DEFAULT_OUT   = "/workspace/E2E4RAD/data/scores_with_fpga.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hw_results", default=DEFAULT_HW,
                        help="Path to hw_results.dat from FPGA run")
    parser.add_argument("--labels",     default=DEFAULT_LABELS,
                        help="Path to all_labels.npy from prepare_fpga_inputs.py")
    parser.add_argument("--csv",        default=DEFAULT_CSV,
                        help="Path to the existing scores.csv")
    parser.add_argument("--out",        default=DEFAULT_OUT,
                        help="Output CSV path")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    # ── Load FPGA results ──────────────────────────────────────────────────
    print(f"Loading FPGA results: {args.hw_results}")
    fpga_scores = []
    with open(args.hw_results, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                # Each line may have one or more space-separated values.
                # The model has DATA_SIZE_OUT=1, so one value per sample.
                vals = [float(v) for v in line.split()]
                fpga_scores.append(vals[0])
    fpga_scores = np.array(fpga_scores, dtype=np.float32)
    print(f"  Loaded {len(fpga_scores)} FPGA predictions")

    # ── Load labels ────────────────────────────────────────────────────────
    print(f"Loading labels: {args.labels}")
    labels = np.load(args.labels)
    print(f"  Labels shape: {labels.shape}")

    if len(fpga_scores) != len(labels):
        raise ValueError(
            f"FPGA results ({len(fpga_scores)}) and labels ({len(labels)}) "
            f"have different lengths. Did you use all_inputs.dat?"
        )

    df_fpga = pd.DataFrame({
        "label":          labels,
        "hls_fpga_score": fpga_scores,
    })
    # row index within each label group = entry from scores.csv
    df_fpga["entry"] = df_fpga.groupby("label").cumcount()

    # ── Load existing scores ───────────────────────────────────────────────
    print(f"Loading scores: {args.csv}")
    df = pd.read_csv(args.csv)
    print(f"  Rows: {len(df)}")

    # ── Merge on (label, entry) ────────────────────────────────────────────
    df_merged = df.merge(df_fpga, on=["label", "entry"], how="left")

    n_matched = df_merged["hls_fpga_score"].notna().sum()
    print(f"  Matched {n_matched}/{len(df_merged)} rows with FPGA scores")

    df_merged.to_csv(args.out, index=False)
    print(f"\nSaved → {args.out}")
    print(f"Columns: {list(df_merged.columns)}")

    # Summary statistics
    cols = ["teacher_score", "student_score", "hls_fpga_score"]
    label_names = {0: "bg", 1: "sig_bnb", 2: "sig_nue"}
    print("\nPer-class means:")
    print(df_merged.groupby("label")[cols].mean().rename(index=label_names).to_string())


if __name__ == "__main__":
    main()
