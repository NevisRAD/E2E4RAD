#!/usr/bin/env python3
"""Compute dataset counts for methods.tex placeholders.

This script mirrors the data filtering and splitting logic used in:
  /nashome/s/sc5303/dune_data/RAD/ubOpenV2/notebook/train_student_qkeras.py

It prints:
- BG counts after low-activity filtering and train/val/test splits
- Signal counts after filtering and OE/eval split
- Suggested sentence fragments for methods.tex
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
from sklearn.model_selection import train_test_split


def load_images(h5_path: str) -> np.ndarray:
    with h5py.File(h5_path, "r") as f:
        arr = f["image"][:]
    return arr[..., np.newaxis].astype(np.float32)


def filter_low_activity(x: np.ndarray, min_hits: int) -> np.ndarray:
    hits = (x[..., 0] > 0).sum(axis=(1, 2))
    return x[hits >= min_hits]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bg-h5",
        default="/exp/dune/data/users/sc5303/RAD/ubOpenV2/data/ubOpen/neutrino_plane2_bg.h5",
        help="Path to cosmic (BG) h5 file",
    )
    parser.add_argument(
        "--sig-h5",
        default="/exp/dune/data/users/sc5303/RAD/ubOpenV2/data/ubOpen/neutrino_plane2_sig_nue.h5",
        help="Path to signal (nue) h5 file",
    )
    parser.add_argument("--min-hits", type=int, default=50)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--test-split", type=float, default=0.20)
    parser.add_argument(
        "--sig-oe-test-split",
        type=float,
        default=0.5,
        help="Split used in train_student_qkeras.py for X_sig_oe vs X_sig_eval",
    )
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    for p in (args.bg_h5, args.sig_h5):
        if not Path(p).exists():
            raise FileNotFoundError(p)

    x_bg = load_images(args.bg_h5)
    x_sig = load_images(args.sig_h5)

    x_bg_f = filter_low_activity(x_bg, args.min_hits)
    x_sig_f = filter_low_activity(x_sig, args.min_hits)

    x_train, x_test = train_test_split(
        x_bg_f, test_size=args.test_split, random_state=args.random_state
    )
    x_train, x_val = train_test_split(
        x_train, test_size=args.val_split, random_state=args.random_state
    )

    x_sig_oe, x_sig_eval = train_test_split(
        x_sig_f, test_size=args.sig_oe_test_split, random_state=args.random_state
    )

    n_bg_raw = len(x_bg)
    n_bg_f = len(x_bg_f)
    n_train = len(x_train)
    n_val = len(x_val)
    n_test = len(x_test)

    n_sig_raw = len(x_sig)
    n_sig_f = len(x_sig_f)
    n_sig_oe = len(x_sig_oe)
    n_sig_eval = len(x_sig_eval)

    # This reflects the prose currently used in methods.tex.
    n_sig_25 = int(round(0.25 * n_sig_f))

    print("=" * 72)
    print("Counts matching train_student_qkeras.py logic")
    print("=" * 72)
    print(f"BG raw:                  {n_bg_raw}")
    print(f"BG after min_hits filter:{n_bg_f}")
    print(f"BG split -> train:       {n_train}")
    print(f"BG split -> val:         {n_val}")
    print(f"BG split -> test:        {n_test}")
    print("-")
    print(f"SIG raw:                 {n_sig_raw}")
    print(f"SIG after min_hits filter:{n_sig_f}")
    print(f"SIG split -> OE set:     {n_sig_oe}")
    print(f"SIG split -> eval set:   {n_sig_eval}")
    print("-")
    print(f"25% of filtered SIG:     {n_sig_25}")
    print()

    print("Suggested methods.tex replacements:")
    print(
        f"- \"... resulting in {n_bg_f} input images.\" "
        f"(for the filtered cosmic pool before split)"
    )
    print(
        f"- \"... resulting in {n_train} (train), {n_val} (validation), and {n_test} (test) input images.\""
    )
    print(
        f"- \"... resulting in {n_sig_oe} input images.\" "
        f"(if describing the OE subset from this script)"
    )
    print(
        f"- \"... resulting in {n_sig_25} input images.\" "
        f"(if you keep the prose as exactly 25%)"
    )


if __name__ == "__main__":
    main()
