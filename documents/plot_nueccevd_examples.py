"""Create multi-class input/reconstruction examples for fig:nueCCEVD updates.

This script builds a figure with rows for cosmic (BG), BNB, and nue samples,
showing input-output pairs and residuals to highlight reconstruction failure.

Default input files (from request):
  /nashome/s/sc5303/dune_data/RAD/ubOpenV2/data/ubOpen/neutrino_plane2_bg.h5
  /nashome/s/sc5303/dune_data/RAD/ubOpenV2/data/ubOpen/neutrino_plane2_sig_bnb.h5
  /nashome/s/sc5303/dune_data/RAD/ubOpenV2/data/ubOpen/neutrino_plane2_sig_nue.h5

Example usage on GPU machine:
  python plot_nueccevd_examples.py \
    --teacher-keras /exp/dune/data/users/sc5303/RAD/ubOpenV2/data/anomaly_model/student_qkeras/teacher_model.keras \
    --norm-params /exp/dune/data/users/sc5303/RAD/ubOpenV2/data/anomaly_model/student_qkeras/norm_params.npy \
    --models-neutrino-path /exp/dune/data/users/sc5303/RAD/ubOpenV2/notebook \
    --out /home/sc5303/dune_data/RAD/E2E4RAD/plots/methods/fig_nueCCEVD_examples.pdf

If you want to manually pick samples:
  python plot_nueccevd_examples.py ... --idx-bg 7 --idx-bnb 12 --idx-nue 5

If you want to auto-pick difficult examples (highest nonzero-pixel MSE in a scan):
  python plot_nueccevd_examples.py ... --pick-failure --scan-size 500

If you want a contrast set (typical-good Cosmic/BNB + failing nue):
        python plot_nueccevd_examples.py ... --pick-contrast --scan-size 500 \
            --bg-percentile 50 --bnb-percentile 50 --min-nonzero 20
"""

import argparse
import os
import sys
import tempfile
import zipfile
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
import tensorflow as tf


DEFAULT_DATA_DIR = "/nashome/s/sc5303/dune_data/RAD/ubOpenV2/data/ubOpen"
DEFAULT_BG_H5 = f"{DEFAULT_DATA_DIR}/neutrino_plane2_bg.h5"
DEFAULT_BNB_H5 = f"{DEFAULT_DATA_DIR}/neutrino_plane2_sig_bnb.h5"
DEFAULT_NUE_H5 = f"{DEFAULT_DATA_DIR}/neutrino_plane2_sig_nue.h5"

DEFAULT_OUT = "/workspace/E2E4RAD/plots/methods/fig_nueCCEVD_examples.pdf"
INPUT_SHAPE = (64, 64, 1)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bg-h5", default=DEFAULT_BG_H5)
    parser.add_argument("--bnb-h5", default=DEFAULT_BNB_H5)
    parser.add_argument("--nue-h5", default=DEFAULT_NUE_H5)

    parser.add_argument("--teacher-keras", required=True,
                        help="Path to teacher_model.keras")
    parser.add_argument("--norm-params", required=True,
                        help="Path to norm_params.npy (data_min, data_max)")
    parser.add_argument("--models-neutrino-path", required=True,
                        help="Directory containing models_neutrino.py")

    parser.add_argument("--idx-bg", type=int, default=0)
    parser.add_argument("--idx-bnb", type=int, default=0)
    parser.add_argument("--idx-nue", type=int, default=0)

    parser.add_argument("--pick-failure", action="store_true",
                        help="Auto-pick highest-MSE sample per class in [0, scan-size)")
    parser.add_argument("--pick-contrast", action="store_true",
                        help="Auto-pick percentile-MSE for BG/BNB and highest-MSE for nue")
    parser.add_argument("--scan-size", type=int, default=300,
                        help="Entries to scan per class when --pick-failure is set")
    parser.add_argument("--bg-percentile", type=float, default=50.0,
                        help="Target MSE percentile for cosmic sample in --pick-contrast")
    parser.add_argument("--bnb-percentile", type=float, default=50.0,
                        help="Target MSE percentile for BNB sample in --pick-contrast")
    parser.add_argument("--min-nonzero", type=int, default=20,
                        help="Minimum nonzero pixels required when selecting BG/BNB in --pick-contrast")

    parser.add_argument("--list", action="store_true",
                        help="Print short entry summaries and exit")
    parser.add_argument("--list-max", type=int, default=12)

    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--dpi", type=int, default=200)
    return parser.parse_args()


def read_raw_image(h5_path, idx):
    with h5py.File(h5_path, "r") as f:
        n = int(f["image"].shape[0])
        if idx < 0 or idx >= n:
            raise IndexError(f"idx={idx} out of range [0, {n-1}] for {h5_path}")
        return f["image"][idx].astype(np.float32), n


def list_entries(h5_path, name, max_show=12):
    with h5py.File(h5_path, "r") as f:
        n = int(f["image"].shape[0])
        print(f"\n{name}: {h5_path}")
        print(f"Total entries: {n}")
        print(f"{'idx':>5}  {'event_id':>20}  {'nonzero':>8}  {'adc_max':>8}  {'source':>16}")
        for i in range(min(max_show, n)):
            img = f["image"][i].astype(np.float32)
            event_id = tuple(f["event_id"][i]) if "event_id" in f else "?"
            src = f["source_file"][i] if "source_file" in f else b"?"
            if isinstance(src, (bytes, bytearray)):
                src = src.decode("utf-8", errors="ignore")
            src = Path(str(src)).name
            print(f"{i:5d}  {str(event_id):>20}  {int((img > 0).sum()):8d}  {float(img.max()):8.1f}  {src:>16}")


def load_norm_params(norm_path):
    params = np.load(norm_path)
    if params.shape[0] < 2:
        raise ValueError(f"Expected at least 2 values in norm params, got shape {params.shape}")
    return float(params[0]), float(params[1])


def normalize(raw, data_min, data_max):
    x = raw.copy()
    np.log1p(x, out=x)
    x = (x - data_min) / (data_max - data_min)
    return np.clip(x, 0.0, 1.0).astype(np.float32)


def nonzero_mse_np(inp, out):
    mask = (inp > 0).astype(np.float32)
    denom = float(mask.sum() + 1e-8)
    return float((((inp - out) ** 2) * mask).sum() / denom)


def load_teacher_model(teacher_keras, models_neutrino_path):
    if models_neutrino_path not in sys.path:
        sys.path.insert(0, models_neutrino_path)

    try:
        from models_neutrino import FireflyT_ubV2_64_tight
    except Exception as exc:
        raise RuntimeError(
            "Could not import FireflyT_ubV2_64_tight from models_neutrino.py. "
            "Check --models-neutrino-path."
        ) from exc

    def nonzero_mse_tf(y_true, y_pred):
        mask = tf.cast(y_true > 0, tf.float32)
        nz = tf.reduce_sum(mask, axis=[1, 2, 3]) + 1e-8
        err = tf.reduce_sum(mask * tf.square(y_true - y_pred), axis=[1, 2, 3])
        return tf.reduce_mean(err / nz)

    teacher = FireflyT_ubV2_64_tight(INPUT_SHAPE).get_model()
    teacher.compile(optimizer="adam", loss=nonzero_mse_tf)

    # The .keras in this workflow is used as a zip that contains model.weights.h5.
    with tempfile.TemporaryDirectory() as tmpdir:
        with zipfile.ZipFile(teacher_keras, "r") as archive:
            archive.extractall(tmpdir)
        weights_path = os.path.join(tmpdir, "model.weights.h5")
        teacher.load_weights(weights_path)

    return teacher


def get_prediction(teacher, raw_img, data_min, data_max):
    inp = normalize(raw_img[np.newaxis, :, :, np.newaxis], data_min, data_max)
    out = teacher.predict(inp, verbose=0)
    inp2d = inp[0, :, :, 0]
    out2d = out[0, :, :, 0]
    mse = nonzero_mse_np(inp2d, out2d)
    return inp2d, out2d, mse


def pick_max_mse_index(h5_path, teacher, data_min, data_max, scan_size):
    with h5py.File(h5_path, "r") as f:
        n = int(f["image"].shape[0])
        end = min(scan_size, n)

    best_idx = 0
    best_mse = -1.0

    for idx in range(end):
        raw, _ = read_raw_image(h5_path, idx)
        inp, out, mse = get_prediction(teacher, raw, data_min, data_max)
        if mse > best_mse:
            best_idx = idx
            best_mse = mse

    return best_idx, best_mse


def pick_min_mse_index(h5_path, teacher, data_min, data_max, scan_size):
    with h5py.File(h5_path, "r") as f:
        n = int(f["image"].shape[0])
        end = min(scan_size, n)

    best_idx = 0
    best_mse = float("inf")

    for idx in range(end):
        raw, _ = read_raw_image(h5_path, idx)
        _, _, mse = get_prediction(teacher, raw, data_min, data_max)
        if mse < best_mse:
            best_idx = idx
            best_mse = mse

    return best_idx, best_mse


def collect_scan_stats(h5_path, teacher, data_min, data_max, scan_size):
    with h5py.File(h5_path, "r") as f:
        n = int(f["image"].shape[0])
        end = min(scan_size, n)

    stats = []
    for idx in range(end):
        raw, _ = read_raw_image(h5_path, idx)
        inp, out, mse = get_prediction(teacher, raw, data_min, data_max)
        nonzero = int((inp > 0).sum())
        stats.append((idx, mse, nonzero))
    return stats


def pick_percentile_mse_index(h5_path, teacher, data_min, data_max, scan_size, percentile, min_nonzero=0):
    stats = collect_scan_stats(h5_path, teacher, data_min, data_max, scan_size)
    filtered = [x for x in stats if x[2] >= min_nonzero]
    if not filtered:
        filtered = stats

    mses = np.array([x[1] for x in filtered], dtype=np.float32)
    target = float(np.percentile(mses, percentile))
    best_idx, best_mse, _ = min(filtered, key=lambda x: abs(x[1] - target))
    return best_idx, best_mse, target, len(filtered), len(stats)


def render_figure(samples, out_path, dpi):
    # rows: class; cols: input, reconstruction, residual, failure overlay
    fig, axes = plt.subplots(3, 4, figsize=(14, 9))
    col_titles = [
        "Normalized input",
        "Teacher reconstruction",
        "Residual |input - output|",
        "Failure overlay (residual > 90th pct)",
    ]

    for c, title in enumerate(col_titles):
        axes[0, c].set_title(title, fontsize=10)

    for row, sample in enumerate(samples):
        label = sample["label"]
        idx = sample["idx"]
        inp = sample["inp"]
        out = sample["out"]
        mse = sample["mse"]
        residual = np.abs(inp - out)

        vmax_io = max(float(inp.max()), float(out.max()), 1e-6)
        vmax_res = max(float(residual.max()), 1e-6)

        im0 = axes[row, 0].imshow(inp, origin="lower", cmap="viridis", vmin=0, vmax=vmax_io)
        im1 = axes[row, 1].imshow(out, origin="lower", cmap="viridis", vmin=0, vmax=vmax_io)
        im2 = axes[row, 2].imshow(residual, origin="lower", cmap="inferno", vmin=0, vmax=vmax_res)

        thresh = float(np.percentile(residual, 90.0))
        fail_mask = residual >= thresh
        axes[row, 3].imshow(inp, origin="lower", cmap="gray", vmin=0, vmax=vmax_io)
        ys, xs = np.where(fail_mask)
        if ys.size:
            axes[row, 3].scatter(xs, ys, s=4, c="cyan", marker=".", linewidths=0, alpha=0.8)

        axes[row, 0].set_ylabel(f"{label}\nidx={idx}, MSE={mse:.4f}", fontsize=9)

        for col in range(4):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])

        plt.colorbar(im0, ax=axes[row, 0], fraction=0.046, pad=0.02)
        plt.colorbar(im1, ax=axes[row, 1], fraction=0.046, pad=0.02)
        plt.colorbar(im2, ax=axes[row, 2], fraction=0.046, pad=0.02)

    fig.suptitle(
        "Input-autoencoder output pairs for cosmic, BNB, and nue samples",
        fontsize=12,
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.98])

    out_path = os.path.expanduser(out_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {out_path}")


def main():
    args = parse_args()

    if args.list:
        list_entries(args.bg_h5, "Cosmic (BG)", args.list_max)
        list_entries(args.bnb_h5, "BNB", args.list_max)
        list_entries(args.nue_h5, "nue", args.list_max)
        return

    for path in [args.bg_h5, args.bnb_h5, args.nue_h5, args.teacher_keras, args.norm_params]:
        if not os.path.exists(path):
            raise FileNotFoundError(path)

    data_min, data_max = load_norm_params(args.norm_params)
    print(f"Normalization params: data_min={data_min:.6f}, data_max={data_max:.6f}")

    teacher = load_teacher_model(args.teacher_keras, args.models_neutrino_path)
    print("Teacher model loaded.")

    idx_bg = args.idx_bg
    idx_bnb = args.idx_bnb
    idx_nue = args.idx_nue

    if args.pick_failure and args.pick_contrast:
        raise ValueError("Use only one of --pick-failure or --pick-contrast")

    if not (0.0 <= args.bg_percentile <= 100.0):
        raise ValueError("--bg-percentile must be in [0, 100]")
    if not (0.0 <= args.bnb_percentile <= 100.0):
        raise ValueError("--bnb-percentile must be in [0, 100]")

    if args.pick_failure:
        print(f"Auto-selecting high-MSE examples using scan-size={args.scan_size}...")
        idx_bg, mse_bg = pick_max_mse_index(args.bg_h5, teacher, data_min, data_max, args.scan_size)
        idx_bnb, mse_bnb = pick_max_mse_index(args.bnb_h5, teacher, data_min, data_max, args.scan_size)
        idx_nue, mse_nue = pick_max_mse_index(args.nue_h5, teacher, data_min, data_max, args.scan_size)
        print(f"  Cosmic idx={idx_bg}, MSE={mse_bg:.5f}")
        print(f"  BNB    idx={idx_bnb}, MSE={mse_bnb:.5f}")
        print(f"  nue    idx={idx_nue}, MSE={mse_nue:.5f}")

    if args.pick_contrast:
        print(f"Auto-selecting contrast examples using scan-size={args.scan_size}...")
        idx_bg, mse_bg, target_bg, kept_bg, total_bg = pick_percentile_mse_index(
            args.bg_h5,
            teacher,
            data_min,
            data_max,
            args.scan_size,
            percentile=args.bg_percentile,
            min_nonzero=args.min_nonzero,
        )
        idx_bnb, mse_bnb, target_bnb, kept_bnb, total_bnb = pick_percentile_mse_index(
            args.bnb_h5,
            teacher,
            data_min,
            data_max,
            args.scan_size,
            percentile=args.bnb_percentile,
            min_nonzero=args.min_nonzero,
        )
        idx_nue, mse_nue = pick_max_mse_index(args.nue_h5, teacher, data_min, data_max, args.scan_size)
        print(
            f"  Cosmic idx={idx_bg}, MSE={mse_bg:.5f} "
            f"(target p{args.bg_percentile:.1f}={target_bg:.5f}, kept {kept_bg}/{total_bg} after nonzero filter)"
        )
        print(
            f"  BNB    idx={idx_bnb}, MSE={mse_bnb:.5f} "
            f"(target p{args.bnb_percentile:.1f}={target_bnb:.5f}, kept {kept_bnb}/{total_bnb} after nonzero filter)"
        )
        print(f"  nue    idx={idx_nue}, MSE={mse_nue:.5f} (failure example)")

    configs = [
        ("Cosmic (BG)", args.bg_h5, idx_bg),
        ("BNB", args.bnb_h5, idx_bnb),
        ("nue", args.nue_h5, idx_nue),
    ]

    samples = []
    for label, h5_path, idx in configs:
        raw, n = read_raw_image(h5_path, idx)
        inp, out, mse = get_prediction(teacher, raw, data_min, data_max)
        print(f"{label}: idx={idx}/{n-1}, MSE={mse:.5f}, input_max={inp.max():.4f}, output_max={out.max():.4f}")
        samples.append({
            "label": label,
            "idx": idx,
            "inp": inp,
            "out": out,
            "mse": mse,
        })

    render_figure(samples, args.out, args.dpi)


if __name__ == "__main__":
    main()
