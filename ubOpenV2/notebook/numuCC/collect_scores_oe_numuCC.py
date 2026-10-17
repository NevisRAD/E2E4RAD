"""collect_scores_oe_numuCC.py

Collect anomaly scores from the combined OE model trained with numuCC outliers
(train_student_qkeras_numuCC.py).

Outputs (in SCORES_DIR):
  scores.csv              — combined table:
                              0 = background (held-out test set)
                              1 = CC nu_mu  (BNB, is_cc=1, |nu_pdg|=14)
                              2 = CC nu_e   (BNB CC nue + nue_WithWire)
                              3 = NC nu_mu  (BNB, is_cc=0, |nu_pdg|=14)
                              4 = NC nu_e   (BNB, is_cc=0, |nu_pdg|=12)
                            columns: label | raw_adc_sum | norm_adc_sum |
                                     teacher_score | student_score
  test_inputs_bg.npy      — normalised bg test inputs
  test_inputs_cc_numu.npy — normalised CC numu inputs
  test_inputs_cc_nue.npy  — normalised CC nue inputs
  test_inputs_nc_numu.npy — normalised NC numu inputs
  test_inputs_nc_nue.npy  — normalised NC nue inputs

Teacher and student were trained simultaneously in train_student_qkeras_numuCC.py.
Norm params and model weights are loaded from student_qkeras_numuCC/.
bg uses the same train/val/test split (random_state=42, TEST_SPLIT=0.20)
as training so the test set is strictly held-out.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import gc
import zipfile
import tempfile
import numpy as np
import h5py
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

from models_neutrino import FireflyT_ubV2_64_tight, Firefly_uBV2_64

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BASE_DIR         = "/nevis/riverside/data/sc5303/RAD/E2E4RAD/ubOpenV2/data"
BG_FILE          = f"{BASE_DIR}/ubOpen/neutrino_plane2_bg.h5"
SIG_CC_NUMU_FILE = f"{BASE_DIR}/ubOpen/neutrino_plane2_sig_cc_numu.h5"
SIG_CC_NUE_FILE  = f"{BASE_DIR}/ubOpen/neutrino_plane2_sig_cc_nue.h5"
SIG_NC_NUMU_FILE = f"{BASE_DIR}/ubOpen/neutrino_plane2_sig_nc_numu.h5"
SIG_NC_NUE_FILE  = f"{BASE_DIR}/ubOpen/neutrino_plane2_sig_nc_nue.h5"
MODEL_DIR        = f"{BASE_DIR}/anomaly_model/student_qkeras_numuCC"
SCORES_DIR       = f"{MODEL_DIR}/rad_scores"

TEST_SPLIT    = 0.20   # must match train_student_qkeras_numuCC.py
MIN_HITS      = 50
Y_SCALE       = 100    # must match train_student_qkeras_numuCC.py
BATCH_SIZE    = 512
INPUT_SHAPE   = (64, 64, 1)

os.makedirs(SCORES_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# NORMALISATION (reuse params saved by training)
# ─────────────────────────────────────────────
norm_params        = np.load(f"{MODEL_DIR}/norm_params.npy")
data_min, data_max = float(norm_params[0]), float(norm_params[1])
print(f"Norm params: data_min={data_min:.6f}  data_max={data_max:.6f}  Y_SCALE={Y_SCALE}")

def normalize(X_raw):
    X = X_raw.copy()
    np.log1p(X, out=X)
    return np.clip((X - data_min) / (data_max - data_min), 0.0, 1.0).astype(np.float32)

def filter_low_activity(X, min_hits=MIN_HITS):
    hits = (X[..., 0] > 0).sum(axis=(1, 2))
    mask = hits >= min_hits
    print(f"  activity filter: kept {mask.sum()}/{len(X)} patches (min_hits={min_hits})")
    return X[mask]


# ─────────────────────────────────────────────
# LOAD MODELS
# ─────────────────────────────────────────────
def nonzero_mse(y_true, y_pred):
    mask = tf.cast(y_true > 0, tf.float32)
    nz   = tf.reduce_sum(mask, axis=[1, 2, 3]) + 1e-8
    err  = tf.reduce_sum(mask * tf.square(y_true - y_pred), axis=[1, 2, 3])
    return tf.reduce_mean(err / nz)

print("\nLoading teacher (FireflyT_ubV2_64_tight)...")
teacher = FireflyT_ubV2_64_tight(INPUT_SHAPE).get_model()
teacher.compile(optimizer="adam", loss=nonzero_mse)
with tempfile.TemporaryDirectory() as tmpdir:
    with zipfile.ZipFile(f"{MODEL_DIR}/teacher_model.keras", "r") as z:
        z.extractall(tmpdir)
    teacher.load_weights(os.path.join(tmpdir, "model.weights.h5"))
print("  Teacher loaded.")

print("Loading student (Firefly_uBV2_64, OE numuCC)...")
student = Firefly_uBV2_64(INPUT_SHAPE).get_model()
student.compile(optimizer="adam", loss="mae")
with tempfile.TemporaryDirectory() as tmpdir:
    with zipfile.ZipFile(f"{MODEL_DIR}/student_model.keras", "r") as z:
        z.extractall(tmpdir)
    student.load_weights(os.path.join(tmpdir, "model.weights.h5"))
print("  Student loaded.\n")


# ─────────────────────────────────────────────
# SCORE HELPERS
# ─────────────────────────────────────────────
def score_teacher(X_norm):
    """Per-hit nonzero-pixel reconstruction MSE."""
    X_hat = teacher.predict(X_norm, batch_size=BATCH_SIZE, verbose=1)
    mask  = (X_norm > 0).astype(np.float32)
    nz    = mask.sum(axis=(1, 2, 3))
    err   = ((X_norm - X_hat) ** 2 * mask).sum(axis=(1, 2, 3))
    return np.where(nz > 0, err / nz, 0.0).astype(np.float32)

def score_student(X_norm):
    """Student prediction: log1p(teacher_MSE × Y_SCALE)."""
    return student.predict(X_norm, batch_size=BATCH_SIZE, verbose=1).flatten().astype(np.float32)

def load_patches(h5_path):
    with h5py.File(h5_path, "r") as f:
        imgs = f["image"][:]
    return imgs[..., np.newaxis].astype(np.float32)

def score_dataset(h5_path, label, hls_npy_name):
    """Load, filter, normalise, score one dataset. Returns DataFrame."""
    print("=" * 55)
    print(f"label={label}  {h5_path}")
    print("=" * 55)
    X_raw  = load_patches(h5_path)
    X_raw  = filter_low_activity(X_raw)
    X_norm = normalize(X_raw)
    t      = score_teacher(X_norm)
    s      = score_student(X_norm)
    adc_raw  = X_raw.sum(axis=(1, 2, 3)).astype(np.float32)
    adc_norm = X_norm.sum(axis=(1, 2, 3)).astype(np.float32)
    np.save(f"{SCORES_DIR}/{hls_npy_name}", X_norm)
    print(f"  Saved → {SCORES_DIR}/{hls_npy_name}  shape={X_norm.shape}")
    del X_raw, X_norm
    gc.collect()
    return pd.DataFrame({
        "entry":         np.arange(len(t)),
        "label":         label,
        "raw_adc_sum":   adc_raw,
        "norm_adc_sum":  adc_norm,
        "teacher_score": t,
        "student_score": s,
    })


# ─────────────────────────────────────────────
# BACKGROUND — held-out test set
# ─────────────────────────────────────────────
print("=" * 55)
print("BACKGROUND TEST SET")
print("=" * 55)

X_bg_raw = load_patches(BG_FILE)
X_bg_raw = filter_low_activity(X_bg_raw)
_, X_bg_test_raw = train_test_split(X_bg_raw, test_size=TEST_SPLIT, random_state=42)
del X_bg_raw
gc.collect()

print(f"bg test: {X_bg_test_raw.shape[0]} samples")
X_bg_test_norm = normalize(X_bg_test_raw)

t_bg = score_teacher(X_bg_test_norm)
s_bg = score_student(X_bg_test_norm)
adc_raw_bg  = X_bg_test_raw.sum(axis=(1, 2, 3)).astype(np.float32)
adc_norm_bg = X_bg_test_norm.sum(axis=(1, 2, 3)).astype(np.float32)

np.save(f"{SCORES_DIR}/test_inputs_bg.npy", X_bg_test_norm)
print(f"Saved → {SCORES_DIR}/test_inputs_bg.npy  shape={X_bg_test_norm.shape}")

df_bg = pd.DataFrame({
    "entry":         np.arange(len(t_bg)),
    "label":         0,
    "raw_adc_sum":   adc_raw_bg,
    "norm_adc_sum":  adc_norm_bg,
    "teacher_score": t_bg,
    "student_score": s_bg,
})
del X_bg_test_raw, X_bg_test_norm
gc.collect()


# ─────────────────────────────────────────────
# SIGNAL — four categories
#   1 = CC nu_mu   (BNB)
#   2 = CC nu_e    (BNB CC nue + nue_WithWire)
#   3 = NC nu_mu   (BNB)
#   4 = NC nu_e    (BNB)
# ─────────────────────────────────────────────
df_cc_numu = score_dataset(SIG_CC_NUMU_FILE, label=1, hls_npy_name="test_inputs_cc_numu.npy")
df_cc_nue  = score_dataset(SIG_CC_NUE_FILE,  label=2, hls_npy_name="test_inputs_cc_nue.npy")
df_nc_numu = score_dataset(SIG_NC_NUMU_FILE, label=3, hls_npy_name="test_inputs_nc_numu.npy")
df_nc_nue  = score_dataset(SIG_NC_NUE_FILE,  label=4, hls_npy_name="test_inputs_nc_nue.npy")


# ─────────────────────────────────────────────
# BUILD SCORES TABLE
# ─────────────────────────────────────────────
print("\nBuilding scores table...")
df = pd.concat([df_bg, df_cc_numu, df_cc_nue, df_nc_numu, df_nc_nue], ignore_index=True)

out_csv = f"{SCORES_DIR}/scores.csv"
df.to_csv(out_csv, index=False)

cols        = ["raw_adc_sum", "norm_adc_sum", "teacher_score", "student_score"]
label_names = {0: "bg", 1: "cc_numu", 2: "cc_nue", 3: "nc_numu", 4: "nc_nue"}

print(f"\nScores saved → {out_csv}")
print(f"  Rows: {len(df_bg)} bg + {len(df_cc_numu)} cc_numu + {len(df_cc_nue)} cc_nue "
      f"+ {len(df_nc_numu)} nc_numu + {len(df_nc_nue)} nc_nue = {len(df)} total")
print("\nPer-class means:")
print(df.groupby("label")[cols].mean().rename(index=label_names).to_string())

means = df.groupby("label").mean(numeric_only=True)
print("\nSig/BG mean ratio:")
for lbl, name in [(1, "cc_numu"), (2, "cc_nue"), (3, "nc_numu"), (4, "nc_nue")]:
    print(f"  {name}:")
    for col in cols:
        ratio = means.loc[lbl, col] / max(means.loc[0, col], 1e-9)
        print(f"    {col}: {ratio:.2f}x")

print("\nDone!")
