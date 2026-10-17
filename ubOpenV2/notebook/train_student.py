"""
Knowledge distillation: train FireflyNeutrino64 student to predict teacher anomaly scores.

Mirrors train_864X64.py from LArTPC_RAD:
  1. Load saved teacher autoencoder (from train_anomaly.py)
  2. Compute log1p(MSE) teacher scores on bg patches
  3. Train lightweight quantised student (FireflyNeutrino64) to predict those scores
  4. Evaluate on bg test set (correlation) and sig set (anomaly separation)
  5. Save final student model + results plot

Input files (produced by preprocess_plane2.py):
  neutrino_plane2_bg.h5       — background (INCL_BKG + NUE_BKG), 64x64
  neutrino_plane2_sig_nue.h5  — signal, pure νe, 64x64

Teacher (produced by train_anomaly.py):
  anomaly_model/teacher_model/
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
import gc
import numpy as np
import h5py
import matplotlib.pyplot as plt
import pandas as pd
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (ModelCheckpoint, CSVLogger,
                                        ReduceLROnPlateau, EarlyStopping)
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc

from models_neutrino import Firefly_uBV2_64, FireflyT_ubV2_64_tight

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BASE_DIR     = "/nevis/riverside/data/sc5303/RAD/E2E4RAD/ubOpenV2/data"
BG_FILE      = f"{BASE_DIR}/neutrino_plane2_bg.h5"
SIG_FILE     = f"{BASE_DIR}/neutrino_plane2_sig_nue.h5"
TEACHER_PATH = f"{BASE_DIR}/anomaly_model/teacher_model.keras"
OUTPUT_DIR   = f"{BASE_DIR}/anomaly_model/student"

BATCH_SIZE_TEACHER = 512
BATCH_SIZE_PER_GPU = 1024
TRAIN_RATIO        = 0.80
VAL_RATIO          = 0.10
TEST_RATIO         = 1.0 - TRAIN_RATIO - VAL_RATIO
EPOCHS             = 100
LR                 = 1e-3

# Scale MSE before log1p to avoid quantisation underflow.
# Raw teacher MSE in normalised [0,1] space is O(1e-4); log1p(1e-4) ≈ 1e-4 ≈ 0
# → all targets collapse to 0, student predicts 0, correlation = 0.
# Y_SCALE=1e4 maps [1e-5, 5e-4] → [0.1, 5]; log1p → [0.095, 1.79].
# Matches ICEBERG_RAD/notebooks/train_student_v3.py.
Y_SCALE = 100   # recalibrated for tight-bottleneck teacher (bg MSE ~0.01 vs ~1e-4 in ICEBERG)
                # maps bg [0.005, 0.05] → log1p [0.5, 1.8]; sig [0.1+] → log1p [2.4+]
                # keeps targets in [0, ~4] so output relu is active and gradients flow

INPUT_SHAPE = (64, 64, 1)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# LOAD NORMALIZATION PARAMS FROM TEACHER RUN
# ─────────────────────────────────────────────
_anomaly_dir = os.path.dirname(TEACHER_PATH)
norm_params = np.load(f"{_anomaly_dir}/norm_params.npy")
data_min, data_max = float(norm_params[0]), float(norm_params[1])
use_log1p = (len(norm_params) > 2 and float(norm_params[2]) == 1.0)
print(f"Loaded norm params: data_min={data_min:.6f}, data_max={data_max:.6f}, log1p={use_log1p}")

def normalize(X_raw):
    X = X_raw.copy()
    if use_log1p:
        np.log1p(X, out=X)
    return np.clip((X - data_min) / (data_max - data_min), 0.0, 1.0).astype(np.float32)


MIN_HITS = 50   # must match train_anomaly.py

def filter_low_activity(X, min_hits=MIN_HITS):
    hits = (X[..., 0] > 0).sum(axis=(1, 2))
    mask = hits >= min_hits
    print(f"  activity filter: kept {mask.sum()}/{len(X)} patches (min_hits={min_hits})")
    return X[mask]

# ─────────────────────────────────────────────
# GPU / STRATEGY
# ─────────────────────────────────────────────
gpus = tf.config.list_physical_devices('GPU')
print(f"GPUs available: {len(gpus)}")
strategy = tf.distribute.MirroredStrategy() if len(gpus) > 1 else tf.distribute.get_strategy()
n_gpus = len(gpus) if len(gpus) > 1 else 1
BATCH_SIZE = BATCH_SIZE_PER_GPU * n_gpus
print(f"Number of devices: {n_gpus}")
print(f"Effective batch size: {BATCH_SIZE}")

# ─────────────────────────────────────────────
# CUSTOM OBJECTS for teacher reload
# ─────────────────────────────────────────────
def nonzero_mse(y_true, y_pred):
    mask = tf.cast(y_true > 0, tf.float32)
    nz   = tf.reduce_sum(mask, axis=[1, 2, 3]) + 1e-8
    err  = tf.reduce_sum(mask * tf.square(y_true - y_pred), axis=[1, 2, 3])
    return tf.reduce_mean(err / nz)

custom_objects = {'nonzero_mse': nonzero_mse}

# ─────────────────────────────────────────────
# LOAD TEACHER + BUILD STUDENT
# ─────────────────────────────────────────────
print("\nLoading teacher and building student...")
import zipfile, tempfile

with strategy.scope():
    # Teacher was saved with Keras 3; rebuild architecture and load weights only.
    teacher = FireflyT_ubV2_64_tight(INPUT_SHAPE).get_model()
    teacher.compile(optimizer='adam', loss=nonzero_mse)
    with tempfile.TemporaryDirectory() as _tmpdir:
        with zipfile.ZipFile(TEACHER_PATH, 'r') as _z:
            _z.extractall(_tmpdir)
        teacher.load_weights(os.path.join(_tmpdir, 'model.weights.h5'))
    print("Teacher weights loaded.")

    student = Firefly_uBV2_64(INPUT_SHAPE).get_model()
    student.compile(optimizer=Adam(LR, clipnorm=1.0), loss="mse")

student.summary()
print(f"Total parameters: {student.count_params():,}")

# ─────────────────────────────────────────────
# CALLBACKS
# ─────────────────────────────────────────────
callbacks = [
    ModelCheckpoint(
        f"{OUTPUT_DIR}/best_model.keras",
        save_best_only=True,
        verbose=1,
    ),
    CSVLogger(f"{OUTPUT_DIR}/training.log"),
    ReduceLROnPlateau(patience=5, factor=0.5, min_lr=1e-6, verbose=1),
    EarlyStopping(
        monitor="val_loss",
        patience=15,
        start_from_epoch=10,
        restore_best_weights=True,
        verbose=1,
    ),
]


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def load_patches(h5_path):
    """Load 64x64 patches (already pooled), raw ADC values."""
    with h5py.File(h5_path, "r") as f:
        imgs = f["image"][:]   # (N, 64, 64) float32
    return imgs[..., np.newaxis].astype(np.float32)  # (N, 64, 64, 1)


def teacher_scores(model, X, batch_size=BATCH_SIZE_TEACHER):
    """Per-hit reconstruction MSE (non-zero pixels only), log1p-scaled."""
    X_hat = model.predict(X, batch_size=batch_size, verbose=0)
    mask  = (X > 0).astype(np.float32)
    nz    = mask.sum(axis=(1, 2, 3))
    err   = ((X - X_hat) ** 2 * mask).sum(axis=(1, 2, 3))
    mse   = np.where(nz > 0, err / nz, 0.0).astype(np.float32)
    print(f"  Per-hit MSE range: [{mse.min():.2e}, {mse.max():.2e}]  mean={mse.mean():.2e}")
    scores = np.log1p(mse * Y_SCALE).astype(np.float32)
    print(f"  Log-score range: [{scores.min():.4f}, {scores.max():.4f}]  zero_frac={(scores==0).mean():.4f}")
    return scores


# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
print("\nLoading bg patches...")
X_bg = load_patches(BG_FILE)
print(f"  bg  shape: {X_bg.shape}")
X_bg = filter_low_activity(X_bg)

print("Loading sig patches (training + evaluation)...")
X_sig = load_patches(SIG_FILE)
print(f"  sig shape: {X_sig.shape}")
X_sig = filter_low_activity(X_sig)

# ─────────────────────────────────────────────
# FIXED TEST SET
# ─────────────────────────────────────────────
print("\nCreating fixed test set from bg data...")
X_trainval, X_test = train_test_split(X_bg, test_size=TEST_RATIO, random_state=42)
del X_bg

# Split sig: half for distillation training, half held-out for evaluation
X_sig_train, X_sig_eval = train_test_split(X_sig, test_size=0.5, random_state=42)
del X_sig
print(f"Sig train: {X_sig_train.shape[0]}  Sig eval (held-out): {X_sig_eval.shape[0]}")

# MIN-MAX NORMALISE with params from teacher run
X_trainval  = normalize(X_trainval)
X_test      = normalize(X_test)
X_sig_train = normalize(X_sig_train)
X_sig_eval  = normalize(X_sig_eval)

print(f"Computing teacher scores on test set ({X_test.shape[0]} samples)...")
y_test = teacher_scores(teacher, X_test)
np.save(f"{OUTPUT_DIR}/X_test.npy", X_test)
np.save(f"{OUTPUT_DIR}/y_test.npy", y_test)
print(f"Test score range: [{y_test.min():.4f}, {y_test.max():.4f}]")

print(f"\nComputing teacher scores on sig train ({X_sig_train.shape[0]} samples)...")
y_sig_train = teacher_scores(teacher, X_sig_train)
print(f"Sig train score range: [{y_sig_train.min():.4f}, {y_sig_train.max():.4f}]")

print(f"Computing teacher scores on sig eval ({X_sig_eval.shape[0]} samples)...")
y_sig_eval = teacher_scores(teacher, X_sig_eval)
np.save(f"{OUTPUT_DIR}/y_sig.npy", y_sig_eval)
print(f"Sig eval  score range: [{y_sig_eval.min():.4f}, {y_sig_eval.max():.4f}]")

gc.collect()

# ─────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────
print("\n" + "="*50)
print("TRAINING STUDENT (knowledge distillation)")
print("="*50)

X_train, X_val = train_test_split(
    X_trainval,
    test_size=VAL_RATIO / (VAL_RATIO + TRAIN_RATIO),
    random_state=42,
)

print(f"Computing teacher scores on train set ({X_train.shape[0]} samples)...")
y_train = teacher_scores(teacher, X_train)
print(f"Computing teacher scores on val set ({X_val.shape[0]} samples)...")
y_val   = teacher_scores(teacher, X_val)

del X_sig_train, y_sig_train   # sig not mixed in — bg-only training avoids bimodal collapse

print(f"\nTrain: {X_train.shape[0]} (bg only)  Val: {X_val.shape[0]}  Test: {X_test.shape[0]}")
print(f"Train score range: [{y_train.min():.4f}, {y_train.max():.4f}]")

# Up-weight high-anomaly samples (same scheme as train_864X64.py)
sw_train = (1.0 + y_train)
sw_train = sw_train / sw_train.mean()

student.fit(
    X_train, y_train,
    sample_weight=sw_train,
    validation_data=(X_val, y_val),
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1,
)

del X_trainval, X_train, X_val, y_train, y_val, sw_train
gc.collect()

# ─────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────
print("\n" + "="*50)
print("EVALUATION")
print("="*50)

test_loss = student.evaluate(X_test, y_test, verbose=0)
print(f"Student test MSE (log-space): {test_loss:.6f}")

y_pred_test = student.predict(X_test,     verbose=0).flatten()
y_pred_sig  = student.predict(X_sig_eval, verbose=0).flatten()

# Pearson R (log-space)
corr_log = np.corrcoef(y_test, y_pred_test)[0, 1]
print(f"Pearson R (log-space):  {corr_log:.4f}")

# MSE-space (undo log1p and Y_SCALE to recover raw MSE)
y_test_mse = np.expm1(y_test)      / Y_SCALE
y_pred_mse = np.expm1(y_pred_test) / Y_SCALE
corr_mse   = np.corrcoef(y_test_mse, y_pred_mse)[0, 1]
print(f"Pearson R (MSE-space):  {corr_mse:.4f}")

# ROC: bg test vs held-out sig eval (using student scores)
labels_roc = np.concatenate([np.zeros(len(y_pred_test)), np.ones(len(y_pred_sig))])
scores_roc = np.concatenate([y_pred_test,                y_pred_sig])
fpr, tpr, _ = roc_curve(labels_roc, scores_roc)
roc_auc = auc(fpr, tpr)
print(f"ROC AUC (student scores):  {roc_auc:.4f}")

np.save(f"{OUTPUT_DIR}/y_pred_test.npy", y_pred_test)
np.save(f"{OUTPUT_DIR}/y_pred_sig.npy",  y_pred_sig)

# ─────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────
log = pd.read_csv(f"{OUTPUT_DIR}/training.log")

fig, axes = plt.subplots(1, 4, figsize=(22, 5))

# 1. Log-space scatter (training objective)
ax = axes[0]
ax.scatter(y_test, y_pred_test, alpha=0.3, s=5)
lims = [min(y_test.min(), y_pred_test.min()), max(y_test.max(), y_pred_test.max())]
ax.plot(lims, lims, "r--", label="y=x")
ax.set_xlabel("log1p(teacher MSE × Y_SCALE)")
ax.set_ylabel("student prediction")
ax.set_title(f"Log-space  R={corr_log:.3f}")
ax.legend()

# 2. MSE-space scatter
ax = axes[1]
ax.scatter(y_test_mse, y_pred_mse, alpha=0.3, s=5)
lims2 = [min(y_test_mse.min(), y_pred_mse.min()), max(y_test_mse.max(), y_pred_mse.max())]
ax.plot(lims2, lims2, "r--", label="y=x")
ax.set_xlabel("teacher MSE (expm1 / Y_SCALE)")
ax.set_ylabel("student prediction (expm1 / Y_SCALE)")
ax.set_title(f"MSE-space  R={corr_mse:.3f}")
ax.legend()

# 3. Anomaly score distributions
ax = axes[2]
bins = np.linspace(0, max(y_pred_test.max(), y_pred_sig.max()) * 1.05, 80)
ax.hist(y_pred_test, bins=bins, alpha=0.6, density=True,
        label=f"bg test (n={len(y_pred_test)})")
ax.hist(y_pred_sig,  bins=bins, alpha=0.6, density=True,
        label=f"sig eval (n={len(y_pred_sig)})")
ax.set_xlabel("Student anomaly score")
ax.set_ylabel("Density")
ax.set_title(f"Score distributions  AUC={roc_auc:.3f}")
ax.legend()

# 4. Training loss
ax = axes[3]
ax.plot(log["loss"],     label="train")
ax.plot(log["val_loss"], label="val")
ax.set_xlabel("Epoch")
ax.set_title("Student training loss")
ax.legend()

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/results.png", dpi=150)
print(f"\nPlot saved to {OUTPUT_DIR}/results.png")

student.save(f"{OUTPUT_DIR}/final_model.keras")
print(f"Student model saved to {OUTPUT_DIR}/final_model")
print("\nAll done!")
