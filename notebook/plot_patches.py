"""
Visualize entries from the merged neutrino HDF5 patch files.

Usage:
    python plot_patches.py --file <path_to_h5> --idx <int> [--save <out.png>]

Examples:
    python plot_patches.py --file /path/to/neutrino_plane2_bg.h5 --idx 0
    python plot_patches.py --file /path/to/neutrino_plane2_sig.h5 --idx 5 --save sig_5.png
    python plot_patches.py --file /path/to/neutrino_plane2_bg.h5 --idx 0 --list
"""

import argparse
import numpy as np
import h5py
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path


def list_entries(h5_path, max_show=20):
    with h5py.File(h5_path, "r") as f:
        n = f["image"].shape[0]
        print(f"File: {h5_path}")
        print(f"Total entries: {n}")
        print(f"\nFirst {min(max_show, n)} entries:")
        print(f"{'idx':>5}  {'event_id':>20}  {'sigpix':>8}  {'capture_frac':>13}  source")
        for i in range(min(max_show, n)):
            eid = tuple(f["event_id"][i]) if "event_id" in f else "?"
            spx = int(f["sigpix_in_win"][i]) if "sigpix_in_win" in f else -1
            cfr = float(f["capture_fraction"][i]) if "capture_fraction" in f else float("nan")
            src = f["source_file"][i] if "source_file" in f else b"?"
            if isinstance(src, (bytes, bytearray)):
                src = src.decode("utf-8", errors="ignore")
            src = Path(src).name
            print(f"{i:>5}  {str(eid):>20}  {spx:>8}  {cfr:>13.4f}  {src}")


def plot_entry(h5_path, idx, save_path=None):
    with h5py.File(h5_path, "r") as f:
        n = f["image"].shape[0]
        if not (0 <= idx < n):
            raise IndexError(f"idx={idx} out of range [0, {n-1}]")

        img   = f["image"][idx]                      # (H, W)
        sigm  = f["sigmask"][idx]                    # (H, W)
        bkgm  = f["bkgmask"][idx]                    # (H, W)

        # metadata
        eid   = tuple(f["event_id"][idx])            if "event_id"        in f else "?"
        orig  = tuple(f["win_origin"][idx])          if "win_origin"       in f else "?"
        spx   = int(f["sigpix_in_win"][idx])         if "sigpix_in_win"    in f else -1
        tot   = int(f["total_sigpix_evt"][idx])      if "total_sigpix_evt" in f else -1
        cfr   = float(f["capture_fraction"][idx])    if "capture_fraction" in f else float("nan")
        src   = f["source_file"][idx]                if "source_file"      in f else b"?"
        if isinstance(src, (bytes, bytearray)):
            src = src.decode("utf-8", errors="ignore")

        plane   = int(f.attrs.get("plane", -1))
        time_ds = int(f.attrs.get("time_downsample", 1))
        pool_t  = int(f.attrs.get("pool_t", 1))
        pool_w  = int(f.attrs.get("pool_w", 1))

    H, W = img.shape
    nhits_img  = int((img  > 0).sum())
    nhits_sigm = int((sigm > 0).sum())
    nhits_bkgm = int((bkgm > 0).sum())

    title_main = (
        f"plane={plane}  idx={idx}  eid={eid}\n"
        f"src: {Path(src).name}   win_origin={orig}\n"
        f"sigpix_in_win={spx}  total_sigpix={tot}  capture={cfr:.3f}\n"
        f"pool=({pool_t}t,{pool_w}w)  img_size={H}x{W}"
    )

    # ── figure layout: raw | raw+sigmask | raw+bkgmask | masks only ──
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(title_main, fontsize=9, y=1.01)

    vmax = np.percentile(img[img > 0], 99) if (img > 0).any() else 1.0

    # 1. raw image
    ax = axes[0]
    im = ax.imshow(img, origin="lower", aspect="auto", cmap="gist_ncar", vmin=0, vmax=vmax)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    ax.set_title(f"raw  (nhits={nhits_img})")
    ax.set_xlabel("wire (pooled)")
    ax.set_ylabel("time (pooled)")

    # 2. raw + signal mask overlay
    ax = axes[1]
    ax.imshow(img, origin="lower", aspect="auto", cmap="gist_ncar", vmin=0, vmax=vmax)
    if nhits_sigm:
        ys, xs = np.where(sigm > 0)
        ax.scatter(xs, ys, s=4, c="red", marker=".", linewidths=0, alpha=0.7, label=f"sigmask ({nhits_sigm})")
        ax.legend(loc="upper right", fontsize=7)
    ax.set_title("raw + sigmask")
    ax.set_xlabel("wire (pooled)")

    # 3. raw + background mask overlay
    ax = axes[2]
    ax.imshow(img, origin="lower", aspect="auto", cmap="gist_ncar", vmin=0, vmax=vmax)
    if nhits_bkgm:
        ys, xs = np.where(bkgm > 0)
        ax.scatter(xs, ys, s=4, c="cyan", marker=".", linewidths=0, alpha=0.7, label=f"bkgmask ({nhits_bkgm})")
        ax.legend(loc="upper right", fontsize=7)
    ax.set_title("raw + bkgmask")
    ax.set_xlabel("wire (pooled)")

    # 4. masks only (sig=red, bkg=blue, overlap=purple)
    ax = axes[3]
    rgb = np.zeros((*img.shape, 3), dtype=np.float32)
    rgb[sigm > 0, 0] = 1.0   # red channel
    rgb[bkgm > 0, 2] = 1.0   # blue channel
    ax.imshow(rgb, origin="lower", aspect="auto")
    ax.set_title("sigmask(red) / bkgmask(blue)")
    ax.set_xlabel("wire (pooled)")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved to {save_path}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="Plot neutrino patch entries from HDF5 file")
    parser.add_argument("--file", required=True, help="Path to HDF5 patch file")
    parser.add_argument("--idx",  type=int, default=0, help="Entry index to plot (default: 0)")
    parser.add_argument("--save", default=None, help="Save figure to this path instead of displaying")
    parser.add_argument("--list", action="store_true", help="List first entries and exit")
    args = parser.parse_args()

    if args.list:
        list_entries(args.file)
        return

    plot_entry(args.file, args.idx, save_path=args.save)


if __name__ == "__main__":
    main()
