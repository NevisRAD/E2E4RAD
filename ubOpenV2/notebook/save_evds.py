"""save_evds.py

For the student_qkeras model, select events from three score regimes and
save their normalised 64x64 patch images as PNGs:

  evds/bg_mean/   — background events near the bg score peak
  evds/sig_low/   — signal events in the lower bump (overlaps with bg)
  evds/sig_high/  — signal events in the upper bump

Score windows are derived automatically from the data:
  bg   : [mean - 0.5*std, mean + 0.5*std]
  sig_low  : signal events with student_score < valley between the two peaks
  sig_high : signal events with student_score > valley
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.signal import find_peaks

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BASE_DATA   = "/nevis/riverside/data/sc5303/RAD/E2E4RAD/ubOpenV2/data"
SCORES_CSV  = f"{BASE_DATA}/anomaly_model/student_qkeras/rad_scores/scores.csv"
NPY_DIR     = f"{BASE_DATA}/anomaly_model/student_qkeras/rad_scores"
EVDS_DIR    = "/nevis/riverside/data/sc5303/RAD/E2E4RAD/ubOpenV2/evds"

NPY_FILES = {
    0: "test_inputs_bg.npy",
    1: "test_inputs_cc_numu.npy",
    2: "test_inputs_cc_nue.npy",
    3: "test_inputs_nc_numu.npy",
    4: "test_inputs_nc_nue.npy",
}

LABEL_NAMES = {0: "bg", 1: "cc_numu", 2: "cc_nue", 3: "nc_numu", 4: "nc_nue"}

N_MAX    = 200   # max events saved per category
N_BINS   = 80    # histogram bins for peak detection
SEED     = 42
DPI      = 100
CMAP     = "hot"

# ─────────────────────────────────────────────
# LOAD SCORES
# ─────────────────────────────────────────────
print("Loading scores.csv...")
df = pd.read_csv(SCORES_CSV)
print(f"  {len(df)} total events  |  labels: {df['label'].value_counts().sort_index().to_dict()}")

df_bg  = df[df["label"] == 0].reset_index(drop=True)
df_sig = df[df["label"] >  0].reset_index(drop=True)

# ─────────────────────────────────────────────
# DETECT SCORE WINDOWS
# ─────────────────────────────────────────────
bg_mean = df_bg["student_score"].mean()
bg_std  = df_bg["student_score"].std()
bg_lo   = bg_mean - 0.5 * bg_std
bg_hi   = bg_mean + 0.5 * bg_std
print(f"\nBG  mean={bg_mean:.3f}  std={bg_std:.3f}  → window [{bg_lo:.3f}, {bg_hi:.3f}]")

sig_scores = df_sig["student_score"].values
score_min  = sig_scores.min()
score_max  = sig_scores.max()
counts, edges = np.histogram(sig_scores, bins=N_BINS, range=(score_min, score_max))
centers = 0.5 * (edges[:-1] + edges[1:])

peaks, _ = find_peaks(counts, prominence=100, distance=4)
if len(peaks) < 2:
    # fallback: use mean as divider
    print("  Warning: fewer than 2 peaks found; using sig median as valley.")
    valley_score = float(np.median(sig_scores))
    low_peak_score  = centers[np.argmax(counts[centers < valley_score]
                                        if any(centers < valley_score) else [0])]
    high_peak_score = centers[np.argmax(counts[centers > valley_score]
                                         if any(centers > valley_score) else [0])]
else:
    # find deepest valley between the first and last prominent peak
    p_lo, p_hi = peaks[0], peaks[-1]
    valley_idx  = p_lo + int(np.argmin(counts[p_lo:p_hi + 1]))
    valley_score    = float(centers[valley_idx])
    low_peak_score  = float(centers[p_lo])
    high_peak_score = float(centers[p_hi])

print(f"SIG lower peak: {low_peak_score:.3f}")
print(f"SIG upper peak: {high_peak_score:.3f}")
print(f"Valley (divider): {valley_score:.3f}")

# ─────────────────────────────────────────────
# SELECT EVENTS
# ─────────────────────────────────────────────
rng = np.random.default_rng(SEED)

def sample(frame, n=N_MAX):
    if len(frame) > n:
        return frame.sample(n=n, random_state=SEED).reset_index(drop=True)
    return frame.reset_index(drop=True)

sel_bg       = sample(df_bg[(df_bg["student_score"] >= bg_lo) &
                             (df_bg["student_score"] <= bg_hi)])
sel_sig_low  = sample(df_sig[df_sig["student_score"] <= valley_score])
sel_sig_high = sample(df_sig[df_sig["student_score"] >  valley_score])

print(f"\nSelected:  bg_mean={len(sel_bg)}  sig_low={len(sel_sig_low)}  sig_high={len(sel_sig_high)}")

# ─────────────────────────────────────────────
# PATCH LOADING CACHE
# ─────────────────────────────────────────────
_npy_cache = {}

def load_npy(label):
    if label not in _npy_cache:
        path = os.path.join(NPY_DIR, NPY_FILES[label])
        print(f"  Loading {path} ...")
        _npy_cache[label] = np.load(path)
    return _npy_cache[label]

def get_patch(label, entry):
    arr = load_npy(label)
    return arr[int(entry), ..., 0]   # (64, 64), drop channel dim

# ─────────────────────────────────────────────
# SAVE HELPER
# ─────────────────────────────────────────────
def save_patches(frame, out_dir, category):
    os.makedirs(out_dir, exist_ok=True)
    print(f"\nSaving {len(frame)} events → {out_dir}")
    for i, row in frame.iterrows():
        patch = get_patch(int(row["label"]), int(row["entry"]))
        score = row["student_score"]
        lname = LABEL_NAMES.get(int(row["label"]), str(int(row["label"])))

        fname = f"{category}_{lname}_s{score:.3f}_e{int(row['entry']):05d}.png"

        fig, ax = plt.subplots(figsize=(4, 4))
        im = ax.imshow(patch, cmap=CMAP, aspect="equal",
                       norm=mcolors.PowerNorm(gamma=0.4, vmin=0, vmax=patch.max() or 1))
        ax.set_title(f"{lname}  score={score:.3f}", fontsize=9)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, fname), dpi=DPI, bbox_inches="tight")
        plt.close()

    print(f"  Done — {len(frame)} PNGs written.")

# ─────────────────────────────────────────────
# OVERVIEW PLOT
# ─────────────────────────────────────────────
def plot_overview():
    out_path = os.path.join(EVDS_DIR, "score_windows.png")
    os.makedirs(EVDS_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))

    bg_scores = df_bg["student_score"].values
    ax.hist(bg_scores,  bins=80, alpha=0.55, density=True, color="steelblue", label="bg")
    ax.hist(sig_scores, bins=80, alpha=0.55, density=True, color="darkorange", label="signal")

    ax.axvspan(bg_lo, bg_hi, alpha=0.15, color="steelblue",  label=f"bg window [{bg_lo:.2f},{bg_hi:.2f}]")
    ax.axvline(valley_score, color="black", linestyle="--", linewidth=1.2,
               label=f"valley {valley_score:.2f}")
    ax.axvline(low_peak_score,  color="red",  linestyle=":", linewidth=1.2,
               label=f"sig low peak {low_peak_score:.2f}")
    ax.axvline(high_peak_score, color="green", linestyle=":", linewidth=1.2,
               label=f"sig high peak {high_peak_score:.2f}")

    ax.set_xlabel("Student score", fontsize=12)
    ax.set_ylabel("Density",       fontsize=12)
    ax.set_title("Score windows for event display selection", fontsize=12)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"\nOverview plot saved → {out_path}")

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
plot_overview()
save_patches(sel_bg,       os.path.join(EVDS_DIR, "bg_mean"),  "bg_mean")
save_patches(sel_sig_low,  os.path.join(EVDS_DIR, "sig_low"),  "sig_low")
save_patches(sel_sig_high, os.path.join(EVDS_DIR, "sig_high"), "sig_high")

print("\nAll done!")
print(f"  {EVDS_DIR}/bg_mean/   — {len(sel_bg)} events")
print(f"  {EVDS_DIR}/sig_low/   — {len(sel_sig_low)} events")
print(f"  {EVDS_DIR}/sig_high/  — {len(sel_sig_high)} events")
