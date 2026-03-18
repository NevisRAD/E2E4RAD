"""
Preprocessing pipeline for neutrino data — plane 2 only, threshold=0.

Steps:
  1. utils.run_batch() — extract plane-2 images from raw HDF5 files
  2. write_slim_plane_ge_threshold(..., threshold=0) — keep all events
  3. write_patches_from_slim_file() — extract sig / bkg patch windows
  4. Merge inclusive + nue patches into final files, pooling images to 64x64:
       neutrino_plane2_sig.h5   (image: 64x64 float32, masks: 64x64 uint8)
       neutrino_plane2_bg.h5

Pooling: sum-pool image (pool_t=4, pool_w=8) → 256/4 x 512/8 = 64x64
         max-pool sigmask / bkgmask to same size
         zero ADC bins below THR_POOL (=0) after pooling
         (MicroBooNE data is already zero-suppressed; no pedestal cut needed)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import h5py
from pathlib import Path

import utils
from utils import write_slim_plane_ge_threshold, write_patches_from_slim_file

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BASE_DIR  = "/exp/dune/data/users/sc5303/RAD/ubOpenV2/data"
THRESHOLD = 0          # keep all events
WIN_T     = 256
WIN_W     = 512
NUM_BKG   = 5

INCL_RAW   = f"{BASE_DIR}/data_inclusive_plane2.h5"
NUE_RAW    = f"{BASE_DIR}/data_nue_plane2.h5"

INCL_SLIM  = f"{BASE_DIR}/data_inclusive_plane2_slim_{THRESHOLD}.h5"
NUE_SLIM   = f"{BASE_DIR}/data_nue_plane2_slim_{THRESHOLD}.h5"

INCL_SIG   = f"{BASE_DIR}/data_inclusive_plane2_slim_{THRESHOLD}_patches_sig_t{WIN_T}w{WIN_W}.h5"
INCL_BKG   = f"{BASE_DIR}/data_inclusive_plane2_slim_{THRESHOLD}_patches_bkg_t{WIN_T}w{WIN_W}.h5"
NUE_SIG    = f"{BASE_DIR}/data_nue_plane2_slim_{THRESHOLD}_patches_sig_t{WIN_T}w{WIN_W}.h5"
NUE_BKG    = f"{BASE_DIR}/data_nue_plane2_slim_{THRESHOLD}_patches_bkg_t{WIN_T}w{WIN_W}.h5"

OUT_SIG    = f"{BASE_DIR}/neutrino_plane2_sig.h5"
OUT_BG     = f"{BASE_DIR}/neutrino_plane2_bg.h5"

# Pooling to 64x64 (student / FPGA target)
POOL_T    = 4    # 256 / 4 = 64
POOL_W    = 8    # 512 / 8 = 64
THR_POOL  = 0    # MicroBooNE data is already zero-suppressed; no pedestal cut needed

# Pooling to 128x128 (Option-B teacher — 4x finer resolution)
POOL_T_128  = 2  # 256 / 2 = 128
POOL_W_128  = 4  # 512 / 4 = 128
OUT_SIG_128 = f"{BASE_DIR}/neutrino_plane2_sig_128.h5"
OUT_BG_128  = f"{BASE_DIR}/neutrino_plane2_bg_128.h5"


META_DATASETS = ["event_id", "event_idx_in_file", "source_file",
                 "win_origin", "sigpix_in_win", "total_sigpix_evt", "capture_fraction"]


def pool_images(imgs, pool_t=POOL_T, pool_w=POOL_W, thr=THR_POOL):
    """Sum-pool (N, T, W) → (N, T//pool_t, W//pool_w), then zero bins < thr."""
    N, T, W = imgs.shape
    new_T, new_W = T // pool_t, W // pool_w
    out = imgs.reshape(N, new_T, pool_t, new_W, pool_w).sum(axis=(2, 4)).astype(np.float32)
    if thr is not None:
        out[out < thr] = 0.0
    return out


def pool_masks(masks, pool_t=POOL_T, pool_w=POOL_W):
    """Max-pool (N, T, W) uint8 → (N, T//pool_t, W//pool_w)."""
    N, T, W = masks.shape
    new_T, new_W = T // pool_t, W // pool_w
    return masks.reshape(N, new_T, pool_t, new_W, pool_w).max(axis=(2, 4)).astype(np.uint8)


def merge_patch_files(source_paths, out_path, pool_t=POOL_T, pool_w=POOL_W):
    """Concatenate patch HDF5 files into one, pooling images/masks to (win_t//pool_t, win_w//pool_w)."""
    out_p = Path(out_path)
    if out_p.exists():
        out_p.unlink()

    with h5py.File(source_paths[0], "r") as ref:
        plane   = ref.attrs["plane"]
        time_ds = ref.attrs["time_downsample"]
        win_t   = ref.attrs["win_t"]
        win_w   = ref.attrs["win_w"]

    out_t = win_t // pool_t
    out_w = win_w // pool_w

    with h5py.File(out_path, "w") as fout:
        fout.attrs["plane"]          = plane
        fout.attrs["time_downsample"] = time_ds
        fout.attrs["win_t"]          = win_t
        fout.attrs["win_w"]          = win_w
        fout.attrs["pool_t"]         = pool_t
        fout.attrs["pool_w"]         = pool_w
        fout.attrs["pool_thr"]       = THR_POOL
        fout.attrs["img_h"]          = out_t
        fout.attrs["img_w"]          = out_w

        # image / mask datasets at pooled size
        for ds, dtype, shape in [
            ("image",   np.float32, (out_t, out_w)),
            ("sigmask", np.uint8,   (out_t, out_w)),
            ("bkgmask", np.uint8,   (out_t, out_w)),
        ]:
            fout.create_dataset(ds, shape=(0, *shape), maxshape=(None, *shape),
                                dtype=dtype, compression="gzip", chunks=(256, *shape))

        # metadata datasets: infer shape/dtype from first source
        with h5py.File(source_paths[0], "r") as f0:
            for ds in META_DATASETS:
                if ds not in f0:
                    continue
                src = f0[ds]
                shape0 = (0,) + src.shape[1:]
                maxshape = (None,) + src.shape[1:]
                chunks = (min(1024, max(1, src.chunks[0])),) + src.shape[1:] if src.chunks else None
                fout.create_dataset(ds, shape=shape0, maxshape=maxshape,
                                    dtype=src.dtype, compression="gzip", chunks=chunks)

        CHUNK = 512   # patches per read — keeps peak RAM under ~1 GB

        total = 0
        for path in source_paths:
            with h5py.File(path, "r") as fin:
                n = fin["image"].shape[0]
                if n == 0:
                    print(f"  skipping empty {path}")
                    continue

                for start in range(0, n, CHUNK):
                    sl = slice(start, min(start + CHUNK, n))
                    chunk_n = sl.stop - sl.start

                    imgs = pool_images(fin["image"][sl], pool_t=pool_t, pool_w=pool_w)
                    sigm = pool_masks(fin["sigmask"][sl], pool_t=pool_t, pool_w=pool_w)
                    bkgm = pool_masks(fin["bkgmask"][sl], pool_t=pool_t, pool_w=pool_w)

                    cur = fout["image"].shape[0]
                    for ds, data in [("image", imgs), ("sigmask", sigm), ("bkgmask", bkgm)]:
                        fout[ds].resize((cur + chunk_n, *data.shape[1:]))
                        fout[ds][cur:cur + chunk_n] = data

                    for ds in META_DATASETS:
                        if ds not in fin:
                            continue
                        cur_m = fout[ds].shape[0]
                        fout[ds].resize((cur_m + chunk_n,) + fout[ds].shape[1:])
                        fout[ds][cur_m:cur_m + chunk_n] = fin[ds][sl]

                total += n
                print(f"  +{n} from {Path(path).name}  (running total: {total})")

    print(f"  -> wrote {total} patches ({out_t}x{out_w}) to {out_path}")
    return total


if __name__ == "__main__":
    # ─────────────────────────────────────────────
    # STEP 1 — extract raw images (plane 2 only)
    # ─────────────────────────────────────────────
    print("="*60)
    print("STEP 1: Extracting raw images (plane 2)")
    print("="*60)
    utils.run_batch(which="both", overwrite_outputs=True, store_all=True)

    # ─────────────────────────────────────────────
    # STEP 2 — slim (threshold=0 keeps all events)
    # ─────────────────────────────────────────────
    print("\n" + "="*60)
    print(f"STEP 2: Slimming with threshold={THRESHOLD}")
    print("="*60)
    write_slim_plane_ge_threshold(INCL_RAW, INCL_SLIM, threshold=THRESHOLD, overwrite=True, verbose=True)
    write_slim_plane_ge_threshold(NUE_RAW,  NUE_SLIM,  threshold=THRESHOLD, overwrite=True, verbose=True)

    # ─────────────────────────────────────────────
    # STEP 3 — extract sig / bkg patch windows
    # ─────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 3: Extracting patches")
    print("="*60)
    write_patches_from_slim_file(INCL_SLIM, out_sig_file=INCL_SIG, out_bkg_file=INCL_BKG,
                                 win_t=WIN_T, win_w=WIN_W, num_bkg=NUM_BKG, overwrite=True, verbose=True)
    write_patches_from_slim_file(NUE_SLIM,  out_sig_file=NUE_SIG,  out_bkg_file=NUE_BKG,
                                 win_t=WIN_T, win_w=WIN_W, num_bkg=NUM_BKG, overwrite=True, verbose=True)

    # ─────────────────────────────────────────────
    # STEP 4 — merge into final sig / bg files
    # ─────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 4: Merging into final sig / bg files")
    print("="*60)

    print("\nBuilding sig file:")
    n_sig = merge_patch_files([INCL_SIG, NUE_SIG], OUT_SIG)

    print("\nBuilding bg file:")
    n_bg  = merge_patch_files([INCL_BKG, NUE_BKG], OUT_BG)

    print("\n" + "="*60)
    print("Done! (64x64)")
    print(f"  sig: {OUT_SIG}  ({n_sig} patches)")
    print(f"  bg:  {OUT_BG}  ({n_bg} patches)")
    print("="*60)

    # ─────────────────────────────────────────────
    # STEP 5 — 128x128 files for Option-B teacher
    # ─────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 5: Building 128x128 files (Option-B teacher)")
    print("="*60)

    print("\nBuilding sig file (128x128):")
    n_sig_128 = merge_patch_files([INCL_SIG, NUE_SIG], OUT_SIG_128,
                                  pool_t=POOL_T_128, pool_w=POOL_W_128)

    print("\nBuilding bg file (128x128):")
    n_bg_128  = merge_patch_files([INCL_BKG, NUE_BKG], OUT_BG_128,
                                  pool_t=POOL_T_128, pool_w=POOL_W_128)

    print("\n" + "="*60)
    print("Done! (128x128)")
    print(f"  sig: {OUT_SIG_128}  ({n_sig_128} patches)")
    print(f"  bg:  {OUT_BG_128}  ({n_bg_128} patches)")
    print("="*60)
