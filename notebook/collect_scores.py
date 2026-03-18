"""collect_scores.py

Collect all anomaly scores needed for efficiency-purity plots.

Outputs (in SCORES_DIR):
  scores.csv            — combined bg+sig table:
                          label | raw_adc_sum | norm_adc_sum |
                          teacher_score | student_score
                          (HLS columns can be appended later)
  test_inputs_bg.npy   — normalised bg test inputs (for HLS)
  test_inputs_sig.npy  — normalised sig inputs     (for HLS)

bg uses the same train/val/test split (random_state=42, test_size=0.10)
as training, so the test set is strictly held-out.  sig data is used in
full (no split) since it was never used for training.
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import gc
import numpy as np
import h5py
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

from qkeras import QActivation, QConv2D, QDense, quantized_bits
from QDenseBatchnorm import QDenseBatchnorm
from models_neutrino import Firefly_uBV2_64

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BASE_DIR     = "/exp/dune/data/users/sc5303/RAD/ubOpenV2/data"
BG_FILE      = f"{BASE_DIR}/neutrino_plane2_bg.h5"
SIG_FILE     = f"{BASE_DIR}/neutrino_plane2_sig.h5"
TEACHER_PATH = f"{BASE_DIR}/anomaly_model/teacher_model"
STUDENT_BEST = f"{BASE_DIR}/anomaly_model/student/best_model.keras"
SCORES_DIR   = f"{BASE_DIR}/anomaly_model/rad_scores"

# Must match train_student.py
TEST_RATIO = 0.10
Y_SCALE    = 1e4
BATCH_SIZE = 512

os.makedirs(SCORES_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# NORMALIZATION (same params as training)
# ─────────────────────────────────────────────
norm_params = np.load(f"{BASE_DIR}/anomaly_model/norm_params.npy")
data_min, data_max = float(norm_params[0]), float(norm_params[1])
print(f"Norm params: data_min={data_min:.6f}  data_max={data_max:.6f}  Y_SCALE={Y_SCALE:.0e}")

def normalize(X_raw):
    return ((X_raw - data_min) / (data_max - data_min)).astype(np.float32)

# ─────────────────────────────────────────────
# LOAD MODELS
# ─────────────────────────────────────────────
print("\nLoading teacher...")
teacher = tf.keras.models.load_model(TEACHER_PATH)

# Instantiate architecture then load weights from best checkpoint.
# (mirrors the evaluation pattern in train_student_v3.py from ICEBERG)
print("Loading student (Firefly_uBV2_64)...")
student = Firefly_uBV2_64((64, 64, 1)).get_model()
student.compile(optimizer='adam', loss='mse')
student.load_weights(STUDENT_BEST)

print("Models loaded.\n")

# ─────────────────────────────────────────────
# SCORE HELPERS
# ─────────────────────────────────────────────
def score_teacher(X_norm):
    """Per-sample MSE between input and teacher reconstruction (raw MSE space)."""
    X_hat = teacher.predict(X_norm, batch_size=BATCH_SIZE, verbose=1)
    return np.mean((X_norm - X_hat) ** 2, axis=(1, 2, 3)).astype(np.float32)

def score_student(X_norm):
    """Student output: log1p(teacher_MSE × Y_SCALE)."""
    return student.predict(X_norm, batch_size=BATCH_SIZE, verbose=1).flatten().astype(np.float32)

def load_patches(h5_path):
    with h5py.File(h5_path, "r") as f:
        imgs = f["image"][:]
    return imgs[..., np.newaxis].astype(np.float32)

# ─────────────────────────────────────────────
# BACKGROUND — held-out test set
# Reproduces the split from train_student.py (random_state=42, test_size=TEST_RATIO)
# ─────────────────────────────────────────────
print("=" * 55)
print("BACKGROUND TEST SET")
print("=" * 55)

X_bg_raw = load_patches(BG_FILE)
_, X_bg_test_raw = train_test_split(X_bg_raw, test_size=TEST_RATIO, random_state=42)
del X_bg_raw
gc.collect()

print(f"bg test: {X_bg_test_raw.shape[0]} samples")

X_bg_test_norm = normalize(X_bg_test_raw)

t_bg   = score_teacher(X_bg_test_norm)
s_bg   = score_student(X_bg_test_norm)
adc_raw_bg  = X_bg_test_raw.sum(axis=(1, 2, 3)).astype(np.float32)
adc_norm_bg = X_bg_test_norm.sum(axis=(1, 2, 3)).astype(np.float32)

np.save(f"{SCORES_DIR}/test_inputs_bg.npy", X_bg_test_norm)
print(f"Saved HLS input → {SCORES_DIR}/test_inputs_bg.npy  shape={X_bg_test_norm.shape}")

del X_bg_test_raw, X_bg_test_norm
gc.collect()

# ─────────────────────────────────────────────
# SIGNAL — all samples
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("SIGNAL")
print("=" * 55)

X_sig_raw = load_patches(SIG_FILE)
print(f"sig: {X_sig_raw.shape[0]} samples")

X_sig_norm = normalize(X_sig_raw)

t_sig   = score_teacher(X_sig_norm)
s_sig   = score_student(X_sig_norm)
adc_raw_sig  = X_sig_raw.sum(axis=(1, 2, 3)).astype(np.float32)
adc_norm_sig = X_sig_norm.sum(axis=(1, 2, 3)).astype(np.float32)

np.save(f"{SCORES_DIR}/test_inputs_sig.npy", X_sig_norm)
print(f"Saved HLS input → {SCORES_DIR}/test_inputs_sig.npy  shape={X_sig_norm.shape}")

del X_sig_raw, X_sig_norm
gc.collect()

# ─────────────────────────────────────────────
# BUILD SCORES TABLE
# ─────────────────────────────────────────────
print("\nBuilding scores table...")

df_bg = pd.DataFrame({
    'entry':         np.arange(len(t_bg)),
    'label':         0,          # 0 = background
    'raw_adc_sum':   adc_raw_bg,
    'norm_adc_sum':  adc_norm_bg,
    'teacher_score': t_bg,
    'student_score': s_bg,
})

df_sig = pd.DataFrame({
    'entry':         np.arange(len(t_sig)),
    'label':         1,          # 1 = signal
    'raw_adc_sum':   adc_raw_sig,
    'norm_adc_sum':  adc_norm_sig,
    'teacher_score': t_sig,
    'student_score': s_sig,
})

df = pd.concat([df_bg, df_sig], ignore_index=True)

# HLS columns can be appended here later:
# df['student_hls_score'] = <hls_values_bg + hls_values_sig>
out_csv = f"{SCORES_DIR}/scores.csv"
df.to_csv(out_csv, index=False)

print(f"\nScores saved → {out_csv}")
print(f"  Rows: {len(df_bg)} bg + {len(df_sig)} sig = {len(df)} total")
print("\nPer-class means:")
print(df.groupby('label')[['raw_adc_sum', 'norm_adc_sum', 'teacher_score', 'student_score']].mean().to_string())
print("\nSig/BG mean ratio:")
means = df.groupby('label').mean(numeric_only=True)
for col in ['raw_adc_sum', 'norm_adc_sum', 'teacher_score', 'student_score']:
    ratio = means.loc[1, col] / means.loc[0, col]
    print(f"  {col}: {ratio:.2f}x")

print("\nDone!")
