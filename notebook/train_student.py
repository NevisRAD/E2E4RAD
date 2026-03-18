"""
Knowledge distillation: train FireflyNeutrino64 student to predict teacher anomaly scores.

Mirrors train_864X64.py from LArTPC_RAD:
  1. Load saved teacher autoencoder (from train_anomaly.py)
  2. Compute log1p(MSE) teacher scores on bg patches
  3. Train lightweight quantised student (FireflyNeutrino64) to predict those scores
  4. Evaluate on bg test set (correlation) and sig set (anomaly separation)
  5. Save final student model + results plot

Input files (produced by preprocess_plane2.py):
  neutrino_plane2_bg.h5   — background, 64x64 pooled images
  neutrino_plane2_sig.h5  — signal,     64x64 pooled images

Teacher (produced by train_anomaly.py):
  anomaly_model/teacher_model/
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import gc
import numpy as np
import h5py
import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (ModelCheckpoint, CSVLogger,
                                        ReduceLROnPlateau, EarlyStopping)
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc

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
OUTPUT_DIR   = f"{BASE_DIR}/anomaly_model/student"

BATCH_SIZE_TEACHER = 512
BATCH_SIZE_PER_GPU = 256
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
Y_SCALE = 1e4

INPUT_SHAPE = (64, 64, 1)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# LOAD NORMALIZATION PARAMS FROM TEACHER RUN
# ─────────────────────────────────────────────
_anomaly_dir = os.path.dirname(TEACHER_PATH)
norm_params = np.load(f"{_anomaly_dir}/norm_params.npy")
data_min, data_max = float(norm_params[0]), float(norm_params[1])
print(f"Loaded norm params: data_min={data_min:.6f}, data_max={data_max:.6f}")

def normalize(X_raw):
    return ((X_raw - data_min) / (data_max - data_min)).astype(np.float32)

# ─────────────────────────────────────────────
# GPU / STRATEGY
# ─────────────────────────────────────────────
gpus = tf.config.list_physical_devices('GPU')
print(f"GPUs available: {len(gpus)}")
strategy = tf.distribute.MirroredStrategy()
BATCH_SIZE = BATCH_SIZE_PER_GPU * strategy.num_replicas_in_sync
print(f"Number of devices: {strategy.num_replicas_in_sync}")
print(f"Effective batch size: {BATCH_SIZE}")

# ─────────────────────────────────────────────
# CUSTOM OBJECTS for teacher reload
# ─────────────────────────────────────────────
custom_objects = {
    'QActivation':     QActivation,
    'QConv2D':         QConv2D,
    'QDense':          QDense,
    'QDenseBatchnorm': QDenseBatchnorm,
    'quantized_bits':  quantized_bits,
}

# ─────────────────────────────────────────────
# LOAD TEACHER + BUILD STUDENT
# ─────────────────────────────────────────────
print("\nLoading teacher and building student...")
with strategy.scope():
    teacher = tf.keras.models.load_model(TEACHER_PATH, custom_objects=custom_objects)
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
    """Compute log1p(per-sample MSE × Y_SCALE) — the distillation target."""
    X_hat = model.predict(X, batch_size=batch_size, verbose=0)
    mse = np.mean((X - X_hat) ** 2, axis=(1, 2, 3)).astype(np.float32)
    print(f"  Raw MSE range: [{mse.min():.2e}, {mse.max():.2e}]  mean={mse.mean():.2e}")
    scores = np.log1p(mse * Y_SCALE).astype(np.float32)
    print(f"  Log-score range: [{scores.min():.4f}, {scores.max():.4f}]  zero_frac={( scores==0).mean():.4f}")
    return scores


# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
print("\nLoading bg patches...")
X_bg = load_patches(BG_FILE)
print(f"  bg  shape: {X_bg.shape}")

print("Loading sig patches (for evaluation only)...")
X_sig = load_patches(SIG_FILE)
print(f"  sig shape: {X_sig.shape}")

# ─────────────────────────────────────────────
# FIXED TEST SET
# ─────────────────────────────────────────────
print("\nCreating fixed test set from bg data...")
X_trainval, X_test = train_test_split(X_bg, test_size=TEST_RATIO, random_state=42)
del X_bg

# MIN-MAX NORMALISE with params from teacher run (mirrors ICEBERG train_student_v3.py)
X_trainval = normalize(X_trainval)
X_test     = normalize(X_test)
X_sig      = normalize(X_sig)

print(f"Computing teacher scores on test set ({X_test.shape[0]} samples)...")
y_test = teacher_scores(teacher, X_test)
np.save(f"{OUTPUT_DIR}/X_test.npy", X_test)
np.save(f"{OUTPUT_DIR}/y_test.npy", y_test)
print(f"Test score range: [{y_test.min():.4f}, {y_test.max():.4f}]")

print(f"\nComputing teacher scores on sig ({X_sig.shape[0]} samples)...")
y_sig = teacher_scores(teacher, X_sig)
np.save(f"{OUTPUT_DIR}/y_sig.npy", y_sig)
print(f"Sig  score range: [{y_sig.min():.4f}, {y_sig.max():.4f}]")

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

print(f"\nTrain: {X_train.shape[0]}  Val: {X_val.shape[0]}  Test: {X_test.shape[0]}")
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

y_pred_test = student.predict(X_test, verbose=0).flatten()
y_pred_sig  = student.predict(X_sig,  verbose=0).flatten()

# Pearson R (log-space)
corr_log = np.corrcoef(y_test, y_pred_test)[0, 1]
print(f"Pearson R (log-space):  {corr_log:.4f}")

# MSE-space (undo log1p and Y_SCALE to recover raw MSE)
y_test_mse = np.expm1(y_test)   / Y_SCALE
y_pred_mse = np.expm1(y_pred_test) / Y_SCALE
corr_mse   = np.corrcoef(y_test_mse, y_pred_mse)[0, 1]
print(f"Pearson R (MSE-space):  {corr_mse:.4f}")

# ROC: bg test vs sig (using student scores)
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
        label=f"sig     (n={len(y_pred_sig)})")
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

student.save(f"{OUTPUT_DIR}/final_model")
print(f"Student model saved to {OUTPUT_DIR}/final_model")
print("\nAll done!")
