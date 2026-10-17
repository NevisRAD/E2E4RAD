"""
Preprocessing pipeline for neutrino data — plane 2 only, threshold=0, THR_POOL=50.

Steps:
  1. utils.run_batch("both") — extract plane-2 images from BNB + NUE files in parallel
  2. write_slim_plane_ge_threshold(..., threshold=0) — keep all events
  3. write_patches_from_slim_file() — extract sig / bkg patch windows
  4. Build final 64x64 files:
       neutrino_plane2_bg.h5            — INCL_BKG + NUE_BKG merged        (training)
       neutrino_plane2_sig_cc_numu.h5   — INCL_SIG CC |nu_pdg|=14          (eval)
       neutrino_plane2_sig_cc_nue.h5    — INCL_SIG CC |nu_pdg|=12 + NUE_SIG (eval)
       neutrino_plane2_sig_nc_numu.h5   — INCL_SIG NC |nu_pdg|=14          (eval)
       neutrino_plane2_sig_nc_nue.h5    — INCL_SIG NC |nu_pdg|=12          (eval)

Event type lookup: /event_table/is_cc and /event_table/nu_pdg from bnb_WithWire_*.h5.
Anti-neutrinos (nu_pdg < 0) are grouped with their flavor via |nu_pdg|.

Pooling: sum-pool image (pool_t=4, pool_w=8) → 256/4 x 512/8 = 64x64
         max-pool sigmask / bkgmask to same size
         zero ADC bins below THR_POOL (=50) after pooling
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import h5py
from pathlib import Path
from glob import glob

import utils
from utils import write_slim_plane_ge_threshold, write_patches_from_slim_file

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BASE_DIR  = "/nevis/riverside/data/sc5303/RAD/E2E4RAD/ubOpenV2/data/ubOpen"
THRESHOLD = 0          # keep all events
WIN_T     = 256
WIN_W     = 512
NUM_BKG   = 5

BNB_RAW_PAT = f"{BASE_DIR}/bnb_WithWire_*.h5"

INCL_RAW   = f"{BASE_DIR}/data_inclusive_plane2.h5"
NUE_RAW    = f"{BASE_DIR}/data_nue_plane2.h5"

INCL_SLIM  = f"{BASE_DIR}/data_inclusive_plane2_slim_{THRESHOLD}.h5"
NUE_SLIM   = f"{BASE_DIR}/data_nue_plane2_slim_{THRESHOLD}.h5"

INCL_SIG   = f"{BASE_DIR}/data_inclusive_plane2_slim_{THRESHOLD}_patches_sig_t{WIN_T}w{WIN_W}.h5"
INCL_BKG   = f"{BASE_DIR}/data_inclusive_plane2_slim_{THRESHOLD}_patches_bkg_t{WIN_T}w{WIN_W}.h5"
NUE_SIG    = f"{BASE_DIR}/data_nue_plane2_slim_{THRESHOLD}_patches_sig_t{WIN_T}w{WIN_W}.h5"
NUE_BKG    = f"{BASE_DIR}/data_nue_plane2_slim_{THRESHOLD}_patches_bkg_t{WIN_T}w{WIN_W}.h5"

# Final output files
OUT_BG        = f"{BASE_DIR}/neutrino_plane2_bg.h5"
OUT_SIG_CC_NUMU = f"{BASE_DIR}/neutrino_plane2_sig_cc_numu.h5"
OUT_SIG_CC_NUE  = f"{BASE_DIR}/neutrino_plane2_sig_cc_nue.h5"   # BNB CC nue + NUE_SIG
OUT_SIG_NC_NUMU = f"{BASE_DIR}/neutrino_plane2_sig_nc_numu.h5"
OUT_SIG_NC_NUE  = f"{BASE_DIR}/neutrino_plane2_sig_nc_nue.h5"

# Pooling to 64x64
POOL_T   = 4   # 256 / 4 = 64
POOL_W   = 8   # 512 / 8 = 64
THR_POOL = 50  # zero pooled bins < 50 ADC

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


def build_bnb_event_type_map(bnb_pattern):
    """Read event_table from all BNB raw files and return four sets of event_id tuples.

    Returns: (cc_numu, cc_nue, nc_numu, nc_nue) — sets of (run, subrun, event) tuples.
    Anti-neutrinos are grouped with their flavor via |nu_pdg|.
    """
    cc_numu, cc_nue, nc_numu, nc_nue = set(), set(), set(), set()
    files = sorted(glob(bnb_pattern))
    if not files:
        raise FileNotFoundError(f"No BNB files found matching: {bnb_pattern}")
    for path in files:
        with h5py.File(path, "r") as f:
            eids   = f["event_table/event_id"][:]
            is_cc  = f["event_table/is_cc"][:, 0]
            nu_pdg = np.abs(f["event_table/nu_pdg"][:, 0])
            for i in range(len(eids)):
                key = tuple(eids[i])
                cc, pdg = int(is_cc[i]), int(nu_pdg[i])
                if   cc == 1 and pdg == 14: cc_numu.add(key)
                elif cc == 1 and pdg == 12: cc_nue.add(key)
                elif cc == 0 and pdg == 14: nc_numu.add(key)
                elif cc == 0 and pdg == 12: nc_nue.add(key)
    print(f"  BNB event type map ({len(files)} files): "
          f"CC numu={len(cc_numu)}, CC nue={len(cc_nue)}, "
          f"NC numu={len(nc_numu)}, NC nue={len(nc_nue)}")
    return cc_numu, cc_nue, nc_numu, nc_nue


def merge_patch_files(source_specs, out_path):
    """Concatenate patch HDF5 files into one, pooling images/masks to 64x64.

    source_specs: list of path strings or (path, keep_eids) tuples.
                  keep_eids is a set of (run, subrun, event) tuples; None = keep all.
    """
    # Normalize to list of (path_str, keep_eids_or_None)
    specs = []
    for s in source_specs:
        if isinstance(s, (str, Path)):
            specs.append((str(s), None))
        else:
            specs.append((str(s[0]), s[1]))

    out_p = Path(out_path)
    if out_p.exists():
        out_p.unlink()

    with h5py.File(specs[0][0], "r") as ref:
        plane   = ref.attrs["plane"]
        time_ds = ref.attrs["time_downsample"]
        win_t   = ref.attrs["win_t"]
        win_w   = ref.attrs["win_w"]

    out_t = win_t // POOL_T
    out_w = win_w // POOL_W

    with h5py.File(out_path, "w") as fout:
        fout.attrs.update(dict(plane=plane, time_downsample=time_ds,
                               win_t=win_t, win_w=win_w,
                               pool_t=POOL_T, pool_w=POOL_W,
                               pool_thr=THR_POOL, img_h=out_t, img_w=out_w))
        for ds, dtype, shape in [
            ("image",   np.float32, (out_t, out_w)),
            ("sigmask", np.uint8,   (out_t, out_w)),
            ("bkgmask", np.uint8,   (out_t, out_w)),
        ]:
            fout.create_dataset(ds, shape=(0, *shape), maxshape=(None, *shape),
                                dtype=dtype, compression="gzip", chunks=(256, *shape))

        with h5py.File(specs[0][0], "r") as f0:
            for ds in META_DATASETS:
                if ds not in f0:
                    continue
                src = f0[ds]
                shape0   = (0,) + src.shape[1:]
                maxshape = (None,) + src.shape[1:]
                chunks   = (min(1024, max(1, src.chunks[0])),) + src.shape[1:] if src.chunks else None
                fout.create_dataset(ds, shape=shape0, maxshape=maxshape,
                                    dtype=src.dtype, compression="gzip", chunks=chunks)

        CHUNK = 4096
        total = 0
        for path, keep_eids in specs:
            kept_from_file = 0
            with h5py.File(path, "r") as fin:
                n = fin["image"].shape[0]
                if n == 0:
                    print(f"  skipping empty {path}")
                    continue

                for start in range(0, n, CHUNK):
                    sl = slice(start, min(start + CHUNK, n))

                    # Build selection mask if event-type filtering is requested
                    if keep_eids is not None:
                        eids_raw = fin["event_id"][sl]
                        mask = np.array([tuple(e) in keep_eids for e in eids_raw])
                        if not mask.any():
                            continue
                    else:
                        mask = None

                    imgs = pool_images(fin["image"][sl])
                    sigm = pool_masks(fin["sigmask"][sl])
                    bkgm = pool_masks(fin["bkgmask"][sl])

                    if mask is not None:
                        imgs, sigm, bkgm = imgs[mask], sigm[mask], bkgm[mask]

                    chunk_n = imgs.shape[0]
                    cur = fout["image"].shape[0]
                    for ds, data in [("image", imgs), ("sigmask", sigm), ("bkgmask", bkgm)]:
                        fout[ds].resize((cur + chunk_n, *data.shape[1:]))
                        fout[ds][cur:cur + chunk_n] = data

                    for ds in META_DATASETS:
                        if ds not in fin:
                            continue
                        data = fin[ds][sl]
                        if mask is not None:
                            data = data[mask]
                        cur_m = fout[ds].shape[0]
                        fout[ds].resize((cur_m + chunk_n,) + fout[ds].shape[1:])
                        fout[ds][cur_m:cur_m + chunk_n] = data

                    kept_from_file += chunk_n

            total += kept_from_file
            label = "(all)" if keep_eids is None else f"(kept {kept_from_file}/{n})"
            print(f"  +{kept_from_file} from {Path(path).name} {label}  (running total: {total})")

    print(f"  -> wrote {total} patches ({out_t}x{out_w}) to {out_path}")
    return total


if __name__ == "__main__":
    import multiprocessing as _mp
    N_WORKERS = min(8, _mp.cpu_count())

    # ─────────────────────────────────────────────
    # STEP 1 — extract raw images from BNB + NUE in parallel
    # ─────────────────────────────────────────────
    print("="*60)
    print(f"STEP 1: Extracting raw images (both, {N_WORKERS} workers)")
    print("="*60)
    utils.run_batch(which="both", store_all=True,
                    overwrite_outputs=True, num_workers=N_WORKERS)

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
                                 win_t=WIN_T, win_w=WIN_W, num_bkg=NUM_BKG,
                                 read_batch=256, overwrite=True, verbose=True)
    write_patches_from_slim_file(NUE_SLIM,  out_sig_file=NUE_SIG,  out_bkg_file=NUE_BKG,
                                 win_t=WIN_T, win_w=WIN_W, num_bkg=NUM_BKG,
                                 read_batch=256, overwrite=True, verbose=True)

    # ─────────────────────────────────────────────
    # STEP 4 — build final 64x64 files
    #   bg:       INCL_BKG + NUE_BKG                    (training)
    #   cc_numu:  INCL_SIG filtered CC |nu_pdg|=14       (eval)
    #   cc_nue:   INCL_SIG filtered CC |nu_pdg|=12
    #             + NUE_SIG (all nue_WithWire = CC nue)  (eval)
    #   nc_numu:  INCL_SIG filtered NC |nu_pdg|=14       (eval)
    #   nc_nue:   INCL_SIG filtered NC |nu_pdg|=12       (eval)
    # ─────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 4: Building final 64x64 output files")
    print("="*60)

    print("\nBuilding BNB event type map from raw files...")
    cc_numu_eids, cc_nue_eids, nc_numu_eids, nc_nue_eids = build_bnb_event_type_map(BNB_RAW_PAT)

    print("\nBackground (INCL_BKG + NUE_BKG) → training:")
    n_bg = merge_patch_files([INCL_BKG, NUE_BKG], OUT_BG)

    print("\nSignal CC numu (INCL_SIG, CC |nu_pdg|=14) → evaluation:")
    n_cc_numu = merge_patch_files([(INCL_SIG, cc_numu_eids)], OUT_SIG_CC_NUMU)

    print("\nSignal CC nue (INCL_SIG CC |nu_pdg|=12 + NUE_SIG) → evaluation:")
    n_cc_nue = merge_patch_files([(INCL_SIG, cc_nue_eids), (NUE_SIG, None)], OUT_SIG_CC_NUE)

    print("\nSignal NC numu (INCL_SIG, NC |nu_pdg|=14) → evaluation:")
    n_nc_numu = merge_patch_files([(INCL_SIG, nc_numu_eids)], OUT_SIG_NC_NUMU)

    print("\nSignal NC nue (INCL_SIG, NC |nu_pdg|=12) → evaluation:")
    n_nc_nue = merge_patch_files([(INCL_SIG, nc_nue_eids)], OUT_SIG_NC_NUE)

    print("\n" + "="*60)
    print("Done!")
    print(f"  bg:      {OUT_BG}  ({n_bg} patches)  [training]")
    print(f"  cc_numu: {OUT_SIG_CC_NUMU}  ({n_cc_numu} patches)  [eval]")
    print(f"  cc_nue:  {OUT_SIG_CC_NUE}  ({n_cc_nue} patches)  [eval]")
    print(f"  nc_numu: {OUT_SIG_NC_NUMU}  ({n_nc_numu} patches)  [eval]")
    print(f"  nc_nue:  {OUT_SIG_NC_NUE}  ({n_nc_nue} patches)  [eval]")
    print("="*60)
