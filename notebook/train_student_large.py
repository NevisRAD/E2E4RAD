"""
Knowledge distillation: student trained on 128x128 teacher scores — Option B.

Identical to train_student.py except:
  - Teacher loaded from anomaly_model_large/teacher_model  (FireflyT_ubV2_128)
  - Teacher scores computed from 128x128 patches  (neutrino_plane2_{bg,sig}_128.h5)
  - Student (Firefly_uBV2_64) still takes 64x64 input  — FPGA target unchanged
  - Normalization params loaded from anomaly_model_large/norm_params.npy
  - Outputs saved to anomaly_model_large/student/

The decoupling is intentional: the teacher scores richer 128x128 reconstructions,
giving higher-quality distillation targets; the student runs on coarser 64x64 input
at inference time.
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
BASE_DIR        = "/exp/dune/data/users/sc5303/RAD/ubOpenV2/data"
BG_FILE_128     = f"{BASE_DIR}/neutrino_plane2_bg_128.h5"
SIG_FILE_128    = f"{BASE_DIR}/neutrino_plane2_sig_128.h5"
BG_FILE_64      = f"{BASE_DIR}/neutrino_plane2_bg.h5"
SIG_FILE_64     = f"{BASE_DIR}/neutrino_plane2_sig.h5"
TEACHER_PATH    = f"{BASE_DIR}/anomaly_model_large/teacher_model"
OUTPUT_DIR      = f"{BASE_DIR}/anomaly_model_large/student"

BATCH_SIZE_TEACHER = 256
BATCH_SIZE_PER_GPU = 256
TRAIN_RATIO        = 0.80
VAL_RATIO          = 0.10
TEST_RATIO         = 1.0 - TRAIN_RATIO - VAL_RATIO
EPOCHS             = 100
LR                 = 1e-3

# Y_SCALE: same as train_student.py — 128x128 teacher MSE is in a similar range to
# 64x64 because both operate on [0,1]-normalised inputs; the MSE magnitude is set
# by signal-vs-background contrast, not pixel count.
Y_SCALE = 1e4

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# LOAD NORMALIZATION PARAMS
# ─────────────────────────────────────────────
norm_params  = np.load(f"{BASE_DIR}/anomaly_model_large/norm_params.npy")
data_min_128, data_max_128 = float(norm_params[0]), float(norm_params[1])
print(f"128x128 norm params: data_min={data_min_128:.6f}, data_max={data_max_128:.6f}")

# 64x64 student inputs use their own normalization from the original teacher run
norm_params_64  = np.load(f"{BASE_DIR}/anomaly_model/norm_params.npy")
data_min_64, data_max_64 = float(norm_params_64[0]), float(norm_params_64[1])
print(f"64x64  norm params: data_min={data_min_64:.6f}, data_max={data_max_64:.6f}")

def normalize_128(X):
    return ((X - data_min_128) / (data_max_128 - data_min_128)).astype(np.float32)

def normalize_64(X):
    return ((X - data_min_64) / (data_max_64 - data_min_64)).astype(np.float32)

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
print("\nLoading 128x128 teacher and building 64x64 student...")
with strategy.scope():
    teacher = tf.keras.models.load_model(TEACHER_PATH, custom_objects=custom_objects)
    student = Firefly_uBV2_64((64, 64, 1)).get_model()
    student.compile(optimizer=Adam(LR, clipnorm=1.0), loss="mse")

student.summary()
print(f"Total student parameters: {student.count_params():,}")

# ─────────────────────────────────────────────
# CALLBACKS
# ─────────────────────────────────────────────
callbacks = [
    ModelCheckpoint(f"{OUTPUT_DIR}/best_model.keras", save_best_only=True, verbose=1),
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
    with h5py.File(h5_path, "r") as f:
        imgs = f["image"][:]
    return imgs[..., np.newaxis].astype(np.float32)


def teacher_scores(model, X_128, batch_size=BATCH_SIZE_TEACHER):
    """Compute log1p(per-sample MSE × Y_SCALE) from 128x128 teacher."""
    X_hat = model.predict(X_128, batch_size=batch_size, verbose=0)
    mse   = np.mean((X_128 - X_hat) ** 2, axis=(1, 2, 3)).astype(np.float32)
    print(f"  Raw MSE range: [{mse.min():.2e}, {mse.max():.2e}]  mean={mse.mean():.2e}")
    scores = np.log1p(mse * Y_SCALE).astype(np.float32)
    print(f"  Log-score range: [{scores.min():.4f}, {scores.max():.4f}]  zero_frac={( scores==0).mean():.4f}")
    return scores


# ─────────────────────────────────────────────
# LOAD DATA
# Teacher inputs: 128x128 (score computation only, not kept in memory during training)
# Student inputs: 64x64  (training and inference)
# Both are split with the same random_state so indices align.
# ─────────────────────────────────────────────
print("\nLoading bg patches...")
X_bg_128 = normalize_128(load_patches(BG_FILE_128))
X_bg_64  = normalize_64 (load_patches(BG_FILE_64))
print(f"  bg 128x128: {X_bg_128.shape}   bg 64x64: {X_bg_64.shape}")

print("Loading sig patches (evaluation only)...")
X_sig_128 = normalize_128(load_patches(SIG_FILE_128))
X_sig_64  = normalize_64 (load_patches(SIG_FILE_64))
print(f"  sig 128x128: {X_sig_128.shape}  sig 64x64: {X_sig_64.shape}")

# ─────────────────────────────────────────────
# FIXED TEST SET  — same split on both resolutions
# ─────────────────────────────────────────────
idx = np.arange(len(X_bg_128))
idx_trainval, idx_test = train_test_split(idx, test_size=TEST_RATIO, random_state=42)

X_test_128 = X_bg_128[idx_test]
X_test_64  = X_bg_64 [idx_test]
del X_bg_128, X_bg_64

print(f"\nComputing teacher scores on test set ({len(X_test_128)} samples)...")
y_test = teacher_scores(teacher, X_test_128)
np.save(f"{OUTPUT_DIR}/X_test_64.npy", X_test_64)
np.save(f"{OUTPUT_DIR}/y_test.npy",    y_test)
print(f"Test score range: [{y_test.min():.4f}, {y_test.max():.4f}]")

print(f"\nComputing teacher scores on sig ({len(X_sig_128)} samples)...")
y_sig = teacher_scores(teacher, X_sig_128)
np.save(f"{OUTPUT_DIR}/y_sig.npy", y_sig)
print(f"Sig  score range: [{y_sig.min():.4f}, {y_sig.max():.4f}]")

del X_test_128, X_sig_128
gc.collect()

# ─────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────
print("\n" + "="*50)
print("TRAINING STUDENT (64x64 input, 128x128 teacher targets)")
print("="*50)

# Reload full 128x128 bg for score computation on train/val
print("Reloading bg 128x128 for train/val score computation...")
X_bg_128_full = normalize_128(load_patches(BG_FILE_128))
X_trainval_128 = X_bg_128_full[idx_trainval]
del X_bg_128_full
gc.collect()

X_bg_64_full  = normalize_64(load_patches(BG_FILE_64))
X_trainval_64 = X_bg_64_full[idx_trainval]
del X_bg_64_full
gc.collect()

idx_tr, idx_val = train_test_split(
    np.arange(len(X_trainval_128)),
    test_size=VAL_RATIO / (VAL_RATIO + TRAIN_RATIO),
    random_state=42,
)

print(f"Computing teacher scores on train ({len(idx_tr)} samples)...")
y_train = teacher_scores(teacher, X_trainval_128[idx_tr])
print(f"Computing teacher scores on val ({len(idx_val)} samples)...")
y_val   = teacher_scores(teacher, X_trainval_128[idx_val])

X_train_64 = X_trainval_64[idx_tr]
X_val_64   = X_trainval_64[idx_val]
del X_trainval_128, X_trainval_64
gc.collect()

print(f"\nTrain: {len(X_train_64)}  Val: {len(X_val_64)}  Test: {len(X_test_64)}")
print(f"Train score range: [{y_train.min():.4f}, {y_train.max():.4f}]")

sw_train = (1.0 + y_train)
sw_train = sw_train / sw_train.mean()

student.fit(
    X_train_64, y_train,
    sample_weight=sw_train,
    validation_data=(X_val_64, y_val),
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1,
)

del X_train_64, X_val_64, y_train, y_val, sw_train
gc.collect()

# ─────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────
print("\n" + "="*50)
print("EVALUATION")
print("="*50)

test_loss = student.evaluate(X_test_64, y_test, verbose=0)
print(f"Student test MSE (log-space): {test_loss:.6f}")

y_pred_test = student.predict(X_test_64,  verbose=0).flatten()
y_pred_sig  = student.predict(X_sig_64,   verbose=0).flatten()

corr_log = np.corrcoef(y_test, y_pred_test)[0, 1]
print(f"Pearson R (log-space):  {corr_log:.4f}")

y_test_mse = np.expm1(y_test)    / Y_SCALE
y_pred_mse = np.expm1(y_pred_test) / Y_SCALE
corr_mse   = np.corrcoef(y_test_mse, y_pred_mse)[0, 1]
print(f"Pearson R (MSE-space):  {corr_mse:.4f}")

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

ax = axes[0]
ax.scatter(y_test, y_pred_test, alpha=0.3, s=5)
lims = [min(y_test.min(), y_pred_test.min()), max(y_test.max(), y_pred_test.max())]
ax.plot(lims, lims, "r--", label="y=x")
ax.set_xlabel("log1p(teacher MSE × Y_SCALE)  [128x128]")
ax.set_ylabel("student prediction  [64x64]")
ax.set_title(f"Log-space  R={corr_log:.3f}")
ax.legend()

ax = axes[1]
ax.scatter(y_test_mse, y_pred_mse, alpha=0.3, s=5)
lims2 = [min(y_test_mse.min(), y_pred_mse.min()), max(y_test_mse.max(), y_pred_mse.max())]
ax.plot(lims2, lims2, "r--", label="y=x")
ax.set_xlabel("teacher MSE (expm1 / Y_SCALE)  [128x128]")
ax.set_ylabel("student prediction (expm1 / Y_SCALE)  [64x64]")
ax.set_title(f"MSE-space  R={corr_mse:.3f}")
ax.legend()

ax = axes[2]
bins = np.linspace(0, max(y_pred_test.max(), y_pred_sig.max()) * 1.05, 80)
ax.hist(y_pred_test, bins=bins, alpha=0.6, density=True, label=f"bg test (n={len(y_pred_test)})")
ax.hist(y_pred_sig,  bins=bins, alpha=0.6, density=True, label=f"sig     (n={len(y_pred_sig)})")
ax.set_xlabel("Student anomaly score  [64x64 input]")
ax.set_ylabel("Density")
ax.set_title(f"Score distributions  AUC={roc_auc:.3f}")
ax.legend()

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
