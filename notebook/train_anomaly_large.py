"""
Anomaly detection for neutrino plane-2 data — Option B: 128x128 teacher.

Identical to train_anomaly.py except:
  - Uses neutrino_plane2_{sig,bg}_128.h5  (pool 2x4 → 128x128)
  - Uses FireflyT_ubV2_128 (4-pool, 8x8 bottleneck, 32x compression)
  - Saves to anomaly_model_large/  so both runs coexist

Input files (produced by preprocess_plane2.py step 5):
  neutrino_plane2_sig_128.h5
  neutrino_plane2_bg_128.h5
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import h5py
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (ModelCheckpoint, CSVLogger,
                                        EarlyStopping, ReduceLROnPlateau)
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc

from models_neutrino import FireflyT_ubV2_128

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BASE_DIR   = "/exp/dune/data/users/sc5303/RAD/ubOpenV2/data"
BG_FILE    = f"{BASE_DIR}/neutrino_plane2_bg_128.h5"
SIG_FILE   = f"{BASE_DIR}/neutrino_plane2_sig_128.h5"
OUTPUT_DIR = f"{BASE_DIR}/anomaly_model_large"

VAL_SPLIT  = 0.15
TEST_SPLIT = 0.20
EPOCHS     = 50
BATCH_SIZE = 64       # 128x128 patches are 4x larger; halve batch to keep GPU memory stable
LR         = 1e-3

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# GPU check
# ─────────────────────────────────────────────
gpus = tf.config.list_physical_devices('GPU')
print(f"GPUs available: {len(gpus)}")
strategy = tf.distribute.MirroredStrategy()
BATCH_SIZE = BATCH_SIZE * strategy.num_replicas_in_sync
print(f"Effective batch size: {BATCH_SIZE}")


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def load_patches(h5_path):
    """Load 128x128 image patches (pooled 2x4 by preprocess_plane2.py step 5)."""
    with h5py.File(h5_path, "r") as f:
        imgs = f["image"][:]
    return imgs[..., np.newaxis].astype(np.float32)   # (N, 128, 128, 1)


# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
print("\nLoading bg patches (128x128)...")
X_bg  = load_patches(BG_FILE)
print(f"  bg  shape: {X_bg.shape}")

print("Loading sig patches (128x128)...")
X_sig = load_patches(SIG_FILE)
print(f"  sig shape: {X_sig.shape}")

INPUT_SHAPE = X_bg.shape[1:]   # (128, 128, 1)

# ─────────────────────────────────────────────
# TRAIN / VAL / TEST SPLIT  (bg only for training)
# ─────────────────────────────────────────────
X_train, X_test = train_test_split(X_bg, test_size=TEST_SPLIT,  random_state=42)
X_train, X_val  = train_test_split(X_train, test_size=VAL_SPLIT, random_state=42)
del X_bg

# MIN-MAX NORMALISE using training stats only
data_min = float(X_train.min())
data_max = float(X_train.max())
X_train = ((X_train - data_min) / (data_max - data_min)).astype(np.float32)
X_val   = ((X_val   - data_min) / (data_max - data_min)).astype(np.float32)
X_test  = ((X_test  - data_min) / (data_max - data_min)).astype(np.float32)
X_sig   = ((X_sig   - data_min) / (data_max - data_min)).astype(np.float32)

np.save(f"{OUTPUT_DIR}/norm_params.npy", np.array([data_min, data_max]))
print(f"Normalization params saved (data_min={data_min:.6f}, data_max={data_max:.6f})")
print(f"Normalized range: [{X_train.min():.4f}, {X_train.max():.4f}]")
print(f"\nTrain: {X_train.shape[0]}  Val: {X_val.shape[0]}  Test(bg): {X_test.shape[0]}  Sig: {X_sig.shape[0]}")

# ─────────────────────────────────────────────
# BUILD & TRAIN AUTOENCODER
# ─────────────────────────────────────────────
print("\n" + "="*50)
print("TRAINING AUTOENCODER ON BACKGROUND (128x128)")
print("="*50)

with strategy.scope():
    ae = FireflyT_ubV2_128(INPUT_SHAPE).get_model()
    ae.compile(optimizer=Adam(LR), loss="mse")

ae.summary()

callbacks = [
    ModelCheckpoint(f"{OUTPUT_DIR}/best_model.keras", save_best_only=True, verbose=1),
    CSVLogger(f"{OUTPUT_DIR}/training.log"),
    EarlyStopping(patience=10, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(patience=3, factor=0.5, verbose=1),
]

history = ae.fit(
    X_train, X_train,
    validation_data=(X_val, X_val),
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1,
)

# ─────────────────────────────────────────────
# ANOMALY SCORES
# ─────────────────────────────────────────────
print("\n" + "="*50)
print("COMPUTING ANOMALY SCORES")
print("="*50)

def anomaly_score(model, X, batch_size=128):
    X_hat = model.predict(X, batch_size=batch_size, verbose=1)
    return np.mean((X - X_hat) ** 2, axis=(1, 2, 3)).astype(np.float32)

scores_bg_test = anomaly_score(ae, X_test)
scores_sig     = anomaly_score(ae, X_sig)

np.save(f"{OUTPUT_DIR}/scores_bg_test.npy", scores_bg_test)
np.save(f"{OUTPUT_DIR}/scores_sig.npy",     scores_sig)
ae.save(f"{OUTPUT_DIR}/teacher_model")

print(f"BG  score — mean: {scores_bg_test.mean():.6f}  std: {scores_bg_test.std():.6f}  "
      f"range [{scores_bg_test.min():.6f}, {scores_bg_test.max():.6f}]")
print(f"SIG score — mean: {scores_sig.mean():.6f}  std: {scores_sig.std():.6f}  "
      f"range [{scores_sig.min():.6f}, {scores_sig.max():.6f}]")

# ─────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

ax = axes[0]
bins = np.linspace(0, max(scores_bg_test.max(), scores_sig.max()) * 1.05, 80)
ax.hist(scores_bg_test, bins=bins, alpha=0.6, label=f"bg test (n={len(scores_bg_test)})", density=True)
ax.hist(scores_sig,     bins=bins, alpha=0.6, label=f"sig      (n={len(scores_sig)})",     density=True)
ax.set_xlabel("Reconstruction MSE")
ax.set_ylabel("Density")
ax.set_title("Anomaly score distributions (128x128 teacher)")
ax.legend()

labels = np.concatenate([np.zeros(len(scores_bg_test)), np.ones(len(scores_sig))])
scores = np.concatenate([scores_bg_test, scores_sig])
fpr, tpr, _ = roc_curve(labels, scores)
roc_auc = auc(fpr, tpr)

ax = axes[1]
ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
ax.plot([0, 1], [0, 1], "k--")
ax.set_xlabel("False Positive Rate (bg mis-tagged)")
ax.set_ylabel("True Positive Rate (sig efficiency)")
ax.set_title("ROC curve")
ax.legend()

ax = axes[2]
ax.plot(history.history["loss"],     label="train")
ax.plot(history.history["val_loss"], label="val")
ax.set_xlabel("Epoch")
ax.set_title("Training loss (MSE)")
ax.legend()

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/anomaly_results.png", dpi=150)
print(f"\nPlots saved to {OUTPUT_DIR}/anomaly_results.png")
print(f"ROC AUC: {roc_auc:.4f}")
print("\nAll done!")
