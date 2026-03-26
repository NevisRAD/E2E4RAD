"""plot_input_examples.py

Plot example preprocessed input patches and teacher autoencoder reconstructions
for cosmic (BG), BNB, and electron neutrino (NUE) interactions.

Layout (3 rows × 3 columns):
  rows : BG | BNB | NUE
  cols : normalised input | teacher reconstruction | residual |input − reco|

The residual highlights where the autoencoder fails to reconstruct — high residual
on neutrino signal patches drives the anomaly score.

Runs on the GPU machine (needs teacher model + h5 data files).

Usage:
    python plot_input_examples.py [--idx_bg N] [--idx_bnb N] [--idx_nue N]

    --idx_*  : which sample index to use from each h5 file (default 0).
               Use --list to inspect available entries first.

    python plot_input_examples.py --list   # print first entries of each file

Inputs:
    /nashome/s/sc5303/dune_data/RAD/ubOpenV2/data/ubOpen/neutrino_plane2_bg.h5
    /nashome/s/sc5303/dune_data/RAD/ubOpenV2/data/ubOpen/neutrino_plane2_sig_bnb.h5
    /nashome/s/sc5303/dune_data/RAD/ubOpenV2/data/ubOpen/neutrino_plane2_sig_nue.h5
    /exp/dune/data/users/sc5303/RAD/ubOpenV2/data/anomaly_model/student_qkeras/teacher_model.keras
    /exp/dune/data/users/sc5303/RAD/ubOpenV2/data/anomaly_model/student_qkeras/norm_params.npy

Outputs:
    /home/sc5303/dune_data/RAD/E2E4RAD/plots/methods/fig_inputExamples.pdf
"""

import os, sys, argparse, zipfile, tempfile
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import h5py
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import tensorflow as tf

sys.path.insert(0, "/exp/dune/data/users/sc5303/RAD/ubOpenV2/notebook")
from models_neutrino import FireflyT_ubV2_64_tight

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
DATA_DIR  = "/nashome/s/sc5303/dune_data/RAD/ubOpenV2/data/ubOpen"
BG_H5     = os.path.join(DATA_DIR, "neutrino_plane2_bg.h5")
BNB_H5    = os.path.join(DATA_DIR, "neutrino_plane2_sig_bnb.h5")
NUE_H5    = os.path.join(DATA_DIR, "neutrino_plane2_sig_nue.h5")

MODEL_DIR = "/exp/dune/data/users/sc5303/RAD/ubOpenV2/data/anomaly_model/student_qkeras"
TEACHER_KERAS = os.path.join(MODEL_DIR, "teacher_model.keras")
NORM_PARAMS   = os.path.join(MODEL_DIR, "norm_params.npy")

OUT_PATH  = os.path.expanduser(
    "~/dune_data/RAD/E2E4RAD/plots/methods/fig_inputExamples.pdf"
)
INPUT_SHAPE = (64, 64, 1)


# ─────────────────────────────────────────────
# PREPROCESSING
# ─────────────────────────────────────────────
def load_norm_params():
    p = np.load(NORM_PARAMS)
    return float(p[0]), float(p[1])

def normalize(X_raw, data_min, data_max):
    X = X_raw.copy()
    np.log1p(X, out=X)
    return np.clip((X - data_min) / (data_max - data_min), 0.0, 1.0).astype(np.float32)

def load_sample(h5_path, idx):
    """Load one raw ADC patch from the h5 file. Returns (H, W) float32 array."""
    with h5py.File(h5_path, "r") as f:
        n = f["image"].shape[0]
        if not (0 <= idx < n):
            raise IndexError(f"idx={idx} out of range [0, {n-1}] in {h5_path}")
        img = f["image"][idx].astype(np.float32)   # (H, W), raw ADC
    return img

def list_entries(h5_path, label, max_show=15):
    print(f"\n{label}  —  {h5_path}")
    with h5py.File(h5_path, "r") as f:
        n = f["image"].shape[0]
        print(f"  Total entries: {n}")
        print(f"  {'idx':>5}  {'shape':>12}  {'min ADC':>9}  {'max ADC':>9}  {'nonzero':>8}")
        for i in range(min(max_show, n)):
            img = f["image"][i].astype(np.float32)
            nz  = int((img > 0).sum())
            print(f"  {i:>5}  {str(img.shape):>12}  {img.min():>9.1f}  {img.max():>9.1f}  {nz:>8}")


# ─────────────────────────────────────────────
# LOAD TEACHER
# ─────────────────────────────────────────────
def load_teacher():
    def nonzero_mse(y_true, y_pred):
        mask = tf.cast(y_true > 0, tf.float32)
        nz   = tf.reduce_sum(mask, axis=[1, 2, 3]) + 1e-8
        err  = tf.reduce_sum(mask * tf.square(y_true - y_pred), axis=[1, 2, 3])
        return tf.reduce_mean(err / nz)

    print("Loading teacher (FireflyT_ubV2_64_tight)...")
    teacher = FireflyT_ubV2_64_tight(INPUT_SHAPE).get_model()
    teacher.compile(optimizer="adam", loss=nonzero_mse)
    with tempfile.TemporaryDirectory() as tmpdir:
        with zipfile.ZipFile(TEACHER_KERAS, "r") as z:
            z.extractall(tmpdir)
        teacher.load_weights(os.path.join(tmpdir, "model.weights.h5"))
    print("  Teacher loaded.")
    return teacher


# ─────────────────────────────────────────────
# PLOTTING
# ─────────────────────────────────────────────
def nonzero_mse_np(x, x_hat):
    """Per-sample nonzero-pixel MSE, same as training loss."""
    mask = (x > 0).astype(np.float32)
    nz   = mask.sum() + 1e-8
    return float(((x - x_hat) ** 2 * mask).sum() / nz)


def make_figure(samples, out_path):
    """
    samples : list of dicts with keys:
        label, raw, norm_input, reconstruction, mse
    """
    n_rows = len(samples)
    fig, axes = plt.subplots(n_rows, 3, figsize=(10, 3.5 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    col_titles = ["Normalised input", "Teacher reconstruction", "Residual |input − reco|"]

    cmap_img  = "viridis"
    cmap_res  = "hot"

    for row, s in enumerate(samples):
        inp  = s["norm_input"].squeeze()    # (64, 64)
        reco = s["reconstruction"].squeeze()
        res  = np.abs(inp - reco)
        label = s["label"]
        mse   = s["mse"]

        vmax_inp = inp.max() if inp.max() > 0 else 1.0
        vmax_res = res.max() if res.max() > 0 else 1.0

        for col, (data, vmax, cmap, col_title) in enumerate([
            (inp,  vmax_inp, cmap_img, col_titles[0]),
            (reco, vmax_inp, cmap_img, col_titles[1]),
            (res,  vmax_res, cmap_res, col_titles[2]),
        ]):
            ax = axes[row, col]
            im = ax.imshow(data, origin="lower", aspect="auto",
                           cmap=cmap, vmin=0, vmax=vmax)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

            if row == 0:
                ax.set_title(col_title, fontsize=10)
            if col == 0:
                mse_str = f"MSE={mse:.4f}"
                ax.set_ylabel(f"{label}\n{mse_str}", fontsize=10)

            ax.set_xticks([])
            ax.set_yticks([])

    plt.suptitle("Input patches and teacher autoencoder reconstruction", fontsize=11, y=1.01)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"Saved → {out_path}")
    plt.close()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--idx_bg",  type=int, default=0,
                        help="BG sample index (default 0)")
    parser.add_argument("--idx_bnb", type=int, default=0,
                        help="BNB sample index (default 0)")
    parser.add_argument("--idx_nue", type=int, default=0,
                        help="NUE sample index (default 0)")
    parser.add_argument("--list", action="store_true",
                        help="Print first entries of each h5 file and exit")
    parser.add_argument("--out", default=OUT_PATH,
                        help="Output PDF path")
    args = parser.parse_args()

    if args.list:
        list_entries(BG_H5,  "Cosmic BG")
        list_entries(BNB_H5, "BNB signal")
        list_entries(NUE_H5, "NUE signal")
        return

    data_min, data_max = load_norm_params()
    print(f"Norm params: data_min={data_min:.4f}  data_max={data_max:.4f}")

    teacher = load_teacher()

    sources = [
        ("Cosmic (BG)",          BG_H5,  args.idx_bg),
        ("BNB $\\nu_{\\mu}$ CC", BNB_H5, args.idx_bnb),
        ("$\\nu_e$ CC (NUE)",    NUE_H5, args.idx_nue),
    ]

    samples = []
    for label, h5_path, idx in sources:
        print(f"\nLoading {label} idx={idx} from {os.path.basename(h5_path)}...")
        raw = load_sample(h5_path, idx)               # (H, W) raw ADC
        norm = normalize(raw[np.newaxis, :, :, np.newaxis],
                         data_min, data_max)           # (1, 64, 64, 1)
        reco = teacher.predict(norm, verbose=0)        # (1, 64, 64, 1)
        mse  = nonzero_mse_np(norm[0, :, :, 0], reco[0, :, :, 0])
        print(f"  raw ADC max={raw.max():.1f}  norm max={norm.max():.4f}  MSE={mse:.4f}")
        samples.append({
            "label":          label,
            "raw":            raw,
            "norm_input":     norm[0],    # (64, 64, 1)
            "reconstruction": reco[0],    # (64, 64, 1)
            "mse":            mse,
        })

    make_figure(samples, os.path.expanduser(args.out))


if __name__ == "__main__":
    main()
