"""
train_student_kd.py

Knowledge distillation with Outlier Exposure (OE) for the student.
Follows the kd4ad recipe (AdrianAlan/kd4ad, ESANN 2023) adapted for LArTPC.

Key design:
  - kd4ad-style architecture: Flatten→Dense(1) instead of GAP+GMP, preserving
    spatial topology; LeakyReLU(0.3); unbounded output (no relu).
  - Simultaneous OE from epoch 1 (plain L1 on both bg and sig batches).
    Prior two-phase / ranking-loss experiments showed the architecture was the
    bottleneck, not the training strategy.
  - Teacher scores computed LIVE per batch (no pre-computation cache).
  - Val loss (bg L1) used for early stopping with ReduceLROnPlateau.

Inputs:
  neutrino_plane2_bg.h5       — background
  neutrino_plane2_sig_nue.h5  — signal, pure νe (outliers during training)
  anomaly_model/teacher_model.keras + norm_params.npy

Output (in anomaly_model/student_kd_kd4ad/):
  best_model.keras, training.log, results.png
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import gc
import zipfile
import tempfile
import numpy as np
import h5py
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc

from models_neutrino import Firefly_uBV2_64_kd, FireflyT_ubV2_64_tight

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BASE_DIR     = "/exp/dune/data/users/sc5303/RAD/ubOpenV2/data"
BG_FILE      = f"{BASE_DIR}/neutrino_plane2_bg.h5"
SIG_FILE     = f"{BASE_DIR}/neutrino_plane2_sig_nue.h5"
TEACHER_PATH = f"{BASE_DIR}/anomaly_model/teacher_model.keras"
OUTPUT_DIR   = f"{BASE_DIR}/anomaly_model/student_kd_kd4ad"

TRAIN_RATIO = 0.80
VAL_RATIO   = 0.10
TEST_RATIO  = 1.0 - TRAIN_RATIO - VAL_RATIO
EPOCHS      = 200
BATCH_SIZE  = 1024
LR          = 1e-3
PATIENCE    = 20

# Calibrated for tight-bottleneck teacher: bg MSE ~0.01, sig MSE ~0.1+
# log1p(0.01 * 100) = 0.69,  log1p(0.5 * 100) = 3.93
# Keeps targets in [0, ~4] so the student's relu output is active from epoch 1.
Y_SCALE = 100

MIN_HITS    = 50
INPUT_SHAPE = (64, 64, 1)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# NORMALISATION (from teacher run)
# ─────────────────────────────────────────────
_anomaly_dir = os.path.dirname(TEACHER_PATH)
norm_params  = np.load(f"{_anomaly_dir}/norm_params.npy")
data_min, data_max = float(norm_params[0]), float(norm_params[1])
use_log1p = (len(norm_params) > 2 and float(norm_params[2]) == 1.0)
print(f"Norm params: data_min={data_min:.6f}  data_max={data_max:.6f}  log1p={use_log1p}")

def normalize(X_raw):
    X = X_raw.copy()
    if use_log1p:
        np.log1p(X, out=X)
    return np.clip((X - data_min) / (data_max - data_min), 0.0, 1.0).astype(np.float32)

def filter_low_activity(X, min_hits=MIN_HITS):
    hits = (X[..., 0] > 0).sum(axis=(1, 2))
    mask = hits >= min_hits
    print(f"  activity filter: kept {mask.sum()}/{len(X)} (min_hits={min_hits})")
    return X[mask]

def load_patches(h5_path):
    with h5py.File(h5_path, "r") as f:
        imgs = f["image"][:]
    return imgs[..., np.newaxis].astype(np.float32)

# ─────────────────────────────────────────────
# GPU
# ─────────────────────────────────────────────
gpus = tf.config.list_physical_devices('GPU')
print(f"GPUs available: {len(gpus)}")

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
print("\nLoading bg patches...")
X_bg = load_patches(BG_FILE)
X_bg = filter_low_activity(X_bg)

print("Loading sig patches (outlier exposure + eval)...")
X_sig = load_patches(SIG_FILE)
X_sig = filter_low_activity(X_sig)

# bg split
X_trainval, X_test = train_test_split(X_bg,       test_size=TEST_RATIO, random_state=42)
X_train,    X_val  = train_test_split(X_trainval,
                                      test_size=VAL_RATIO / (VAL_RATIO + TRAIN_RATIO),
                                      random_state=42)
del X_bg, X_trainval

# sig split: half for outlier exposure, half held-out for evaluation
X_sig_oe, X_sig_eval = train_test_split(X_sig, test_size=0.5, random_state=42)
del X_sig

# normalise
X_train    = normalize(X_train)
X_val      = normalize(X_val)
X_test     = normalize(X_test)
X_sig_oe   = normalize(X_sig_oe)
X_sig_eval = normalize(X_sig_eval)

print(f"Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")
print(f"Sig OE: {len(X_sig_oe)}  Sig eval: {len(X_sig_eval)}")
gc.collect()

# ─────────────────────────────────────────────
# LOAD TEACHER (Keras-3-saved weights into Keras-2 architecture)
# ─────────────────────────────────────────────
def nonzero_mse(y_true, y_pred):
    mask = tf.cast(y_true > 0, tf.float32)
    nz   = tf.reduce_sum(mask, axis=[1, 2, 3]) + 1e-8
    err  = tf.reduce_sum(mask * tf.square(y_true - y_pred), axis=[1, 2, 3])
    return tf.reduce_mean(err / nz)

print("\nLoading teacher...")
teacher = FireflyT_ubV2_64_tight(INPUT_SHAPE).get_model()
teacher.compile(optimizer='adam', loss=nonzero_mse)
with tempfile.TemporaryDirectory() as _tmpdir:
    with zipfile.ZipFile(TEACHER_PATH, 'r') as _z:
        _z.extractall(_tmpdir)
    teacher.load_weights(os.path.join(_tmpdir, 'model.weights.h5'))
print("Teacher loaded.")

# ─────────────────────────────────────────────
# BUILD STUDENT
# ─────────────────────────────────────────────
student   = Firefly_uBV2_64_kd(INPUT_SHAPE).get_model()
optimizer = Adam(LR, clipnorm=1.0)
student.summary()
print(f"Student parameters: {student.count_params():,}")

# ─────────────────────────────────────────────
# LOSS / STEP FUNCTIONS
# ─────────────────────────────────────────────
@tf.function
def teacher_score_live(x_batch):
    """Per-hit MSE per sample from the frozen teacher, log1p-scaled."""
    decoded = teacher(x_batch, training=False)
    mask    = tf.cast(x_batch > 0, tf.float32)
    nz      = tf.reduce_sum(mask, axis=[1, 2, 3]) + 1e-8
    err     = tf.reduce_sum(mask * tf.square(x_batch - decoded), axis=[1, 2, 3])
    mse     = err / nz
    return tf.math.log1p(mse * Y_SCALE)   # (batch,)

@tf.function
def student_step(x_batch):
    """Plain L1: student regresses to live teacher log-score."""
    target = teacher_score_live(x_batch)
    with tf.GradientTape() as tape:
        pred = tf.squeeze(student(x_batch, training=True), axis=-1)  # (batch,)
        loss = tf.reduce_mean(tf.abs(target - pred))
    grads = tape.gradient(loss, student.trainable_variables)
    optimizer.apply_gradients(zip(grads, student.trainable_variables))
    return loss

def eval_loss(X, batch_size=512):
    losses = []
    for i in range(0, len(X), batch_size):
        xb     = tf.constant(X[i:i + batch_size])
        target = teacher_score_live(xb)
        pred   = tf.squeeze(student(xb, training=False), axis=-1)
        losses.append(float(tf.reduce_mean(tf.abs(target - pred))))
    return float(np.mean(losses))

# ─────────────────────────────────────────────
# TRAINING LOOP — kd4ad style
#
# Simultaneous OE from epoch 1: each epoch processes all bg batches then
# all OE (signal) batches with the same plain L1 loss.  Val loss (bg only)
# drives early stopping and ReduceLROnPlateau, exactly as in kd4ad.
#
# The kd4ad-style Flatten→Dense architecture preserves spatial topology so
# simultaneous OE does not cause the mean-collapse seen with GAP/GMP models.
# ─────────────────────────────────────────────
LR_PATIENCE = 5
LR_FACTOR   = 0.5
LR_MIN      = 1e-6

n_bg     = len(X_train)
n_oe     = len(X_sig_oe)
steps_bg = n_bg // BATCH_SIZE
steps_oe = n_oe // BATCH_SIZE

best_val   = np.inf
wait       = 0
lr_wait    = 0
log_rows   = []
current_lr = LR

print(f"\nBatch size: {BATCH_SIZE}  bg steps/epoch: {steps_bg}  OE steps/epoch: {steps_oe}")
print("=" * 60)

for epoch in range(1, EPOCHS + 1):
    idx_bg = np.random.permutation(n_bg)
    idx_oe = np.random.permutation(n_oe)

    ep_losses = []
    for step in range(steps_bg):
        bi = idx_bg[step * BATCH_SIZE:(step + 1) * BATCH_SIZE]
        ep_losses.append(float(student_step(tf.constant(X_train[bi]))))
    for step in range(steps_oe):
        bi = idx_oe[step * BATCH_SIZE:(step + 1) * BATCH_SIZE]
        ep_losses.append(float(student_step(tf.constant(X_sig_oe[bi]))))

    val_loss   = eval_loss(X_val)
    mean_train = float(np.mean(ep_losses))

    log_rows.append({'epoch': epoch, 'loss_train': mean_train,
                     'val_loss': val_loss, 'lr': current_lr})

    improved = val_loss < best_val
    if improved:
        best_val = val_loss
        student.save(f"{OUTPUT_DIR}/best_model.keras")
        wait    = 0
        lr_wait = 0
    else:
        wait    += 1
        lr_wait += 1
        if lr_wait >= LR_PATIENCE:
            new_lr = max(current_lr * LR_FACTOR, LR_MIN)
            if new_lr < current_lr:
                current_lr = new_lr
                optimizer.learning_rate.assign(current_lr)
                print(f"  → LR reduced to {current_lr:.2e}")
            lr_wait = 0

    print(f"Epoch {epoch:3d}/{EPOCHS}  train={mean_train:.4f}  val={val_loss:.4f}"
          + ("  *" if improved else f"  ({wait}/{PATIENCE})"))

    if wait >= PATIENCE:
        print("Early stopping.")
        break

pd.DataFrame(log_rows).to_csv(f"{OUTPUT_DIR}/training.log", index=False)

# Reload best
student.load_weights(f"{OUTPUT_DIR}/best_model.keras")

# ─────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────
print("\n" + "=" * 50)
print("EVALUATION")
print("=" * 50)

def predict_scores(X, batch_size=512):
    preds = []
    for i in range(0, len(X), batch_size):
        xb = tf.constant(X[i:i + batch_size])
        preds.append(student(xb, training=False).numpy().flatten())
    return np.concatenate(preds)

def teacher_scores_np(X, batch_size=512):
    scores = []
    for i in range(0, len(X), batch_size):
        xb = tf.constant(X[i:i + batch_size])
        scores.append(teacher_score_live(xb).numpy())
    return np.concatenate(scores)

y_teacher_test = teacher_scores_np(X_test)
y_pred_test    = predict_scores(X_test)
y_pred_sig     = predict_scores(X_sig_eval)

corr_log = float(np.corrcoef(y_teacher_test, y_pred_test)[0, 1])
print(f"Pearson R (bg test, log-space): {corr_log:.4f}")

labels_roc = np.concatenate([np.zeros(len(y_pred_test)), np.ones(len(y_pred_sig))])
scores_roc = np.concatenate([y_pred_test, y_pred_sig])
fpr, tpr, _ = roc_curve(labels_roc, scores_roc)
roc_auc = auc(fpr, tpr)
print(f"ROC AUC (student):  {roc_auc:.4f}")

np.save(f"{OUTPUT_DIR}/y_pred_test.npy",    y_pred_test)
np.save(f"{OUTPUT_DIR}/y_pred_sig.npy",     y_pred_sig)
np.save(f"{OUTPUT_DIR}/y_teacher_test.npy", y_teacher_test)

# ─────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────
log = pd.read_csv(f"{OUTPUT_DIR}/training.log")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 1. Correlation: teacher vs student on bg test
ax = axes[0]
ax.scatter(y_teacher_test, y_pred_test, alpha=0.3, s=4)
lims = [min(y_teacher_test.min(), y_pred_test.min()),
        max(y_teacher_test.max(), y_pred_test.max())]
ax.plot(lims, lims, "r--", label="y=x")
ax.set_xlabel("Teacher score (log1p MSE)")
ax.set_ylabel("Student prediction")
ax.set_title(f"Correlation  R={corr_log:.3f}")
ax.legend()

# 2. Score distributions
ax = axes[1]
bins = np.linspace(0, max(y_pred_test.max(), y_pred_sig.max()) * 1.05, 80)
ax.hist(y_pred_test, bins=bins, alpha=0.6, density=True,
        label=f"bg test (n={len(y_pred_test)})")
ax.hist(y_pred_sig,  bins=bins, alpha=0.6, density=True,
        label=f"sig eval (n={len(y_pred_sig)})")
ax.set_xlabel("Student score")
ax.set_ylabel("Density")
ax.set_title(f"Score distributions  AUC={roc_auc:.3f}")
ax.legend()

# 3. Training loss
ax = axes[2]
ax.plot(log["loss_train"], label="train (bg + OE)")
ax.plot(log["val_loss"],   label="val (bg)", linewidth=2)
ax.set_xlabel("Epoch")
ax.set_title("Student L1 loss")
ax.legend()

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/results.png", dpi=150)
print(f"\nPlot saved → {OUTPUT_DIR}/results.png")
print("All done!")
