"""
Anomaly detection for neutrino plane-2 data.

Strategy:
  - Tighter autoencoder (FireflyT_ubV2_64_tight): 64-value bottleneck (vs 512)
    forces genuine topology compression — background averages out, neutrino
    tracks/vertices do not → higher MSE on signal without relying on energy.
  - Outlier Exposure (OE): during training, show nu_e signal patches and
    penalise good reconstruction (push per-hit MSE above OE_MARGIN).
    The model learns that neutrino-like patterns should NOT be reconstructed well.

Input files (produced by preprocess_plane2.py):
  neutrino_plane2_bg.h5       — background (INCL_BKG + NUE_BKG)
  neutrino_plane2_sig_nue.h5  — signal, pure νe
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import h5py
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc

from models_neutrino import FireflyT_ubV2_64_tight

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BASE_DIR   = "/nevis/riverside/data/sc5303/RAD/E2E4RAD/ubOpenV2/data"
BG_FILE    = f"{BASE_DIR}/neutrino_plane2_bg.h5"
SIG_FILE   = f"{BASE_DIR}/neutrino_plane2_sig_nue.h5"
OUTPUT_DIR = f"{BASE_DIR}/anomaly_model"

VAL_SPLIT  = 0.15
TEST_SPLIT = 0.20
EPOCHS     = 100
BATCH_SIZE = 1024
LR         = 1e-3
PATIENCE   = 10

# Outlier Exposure
OE_LAMBDA = 0.5    # weight of OE loss relative to bg reconstruction loss
OE_MARGIN = 0.05   # target minimum per-hit MSE for signal in normalised [0,1] space
                   # bg MSE settles at ~0.01; margin of 0.05 actively pushes sig 5× above bg
OE_FRAC   = 0.25   # signal patches per step as fraction of bg batch size

MIN_HITS  = 50

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# GPU
# ─────────────────────────────────────────────
gpus = tf.config.list_physical_devices('GPU')
print(f"GPUs available: {len(gpus)}")
strategy = tf.distribute.MirroredStrategy() if len(gpus) > 1 else tf.distribute.get_strategy()
BATCH_SIZE = BATCH_SIZE * (len(gpus) if len(gpus) > 1 else 1)
print(f"Effective batch size: {BATCH_SIZE}")


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def load_patches(h5_path):
    with h5py.File(h5_path, "r") as f:
        imgs = f["image"][:]
    return imgs[..., np.newaxis].astype(np.float32)

def filter_low_activity(X, min_hits=MIN_HITS):
    hits = (X[..., 0] > 0).sum(axis=(1, 2))
    mask = hits >= min_hits
    print(f"  activity filter: kept {mask.sum()}/{len(X)} patches (min_hits={min_hits})")
    return X[mask]


# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
print("\nLoading bg patches...")
X_bg  = load_patches(BG_FILE)
print(f"  bg  shape: {X_bg.shape}")
X_bg  = filter_low_activity(X_bg)

print("Loading sig patches (OE + eval)...")
X_sig = load_patches(SIG_FILE)
print(f"  sig shape: {X_sig.shape}")
X_sig = filter_low_activity(X_sig)

INPUT_SHAPE = X_bg.shape[1:]

# bg split
X_train, X_test = train_test_split(X_bg,    test_size=TEST_SPLIT, random_state=42)
X_train, X_val  = train_test_split(X_train, test_size=VAL_SPLIT,  random_state=42)
del X_bg

# sig split: half for OE training, half held-out for unbiased evaluation
X_sig_oe, X_sig_eval = train_test_split(X_sig, test_size=0.5, random_state=42)
del X_sig
print(f"Sig OE: {X_sig_oe.shape[0]}  Sig eval (held-out): {X_sig_eval.shape[0]}")


# ─────────────────────────────────────────────
# NORMALISE
# ─────────────────────────────────────────────
for arr in (X_train, X_val, X_test, X_sig_oe, X_sig_eval):
    np.log1p(arr, out=arr)

nz_vals  = X_train[X_train > 0]
data_min = 0.0
data_max = float(np.percentile(nz_vals, 99))
del nz_vals

def normalise(X):
    return np.clip((X - data_min) / (data_max - data_min), 0.0, 1.0).astype(np.float32)

X_train    = normalise(X_train)
X_val      = normalise(X_val)
X_test     = normalise(X_test)
X_sig_oe   = normalise(X_sig_oe)
X_sig_eval = normalise(X_sig_eval)

np.save(f"{OUTPUT_DIR}/norm_params.npy", np.array([data_min, data_max, 1.0]))
print(f"Norm params: data_max={data_max:.4f}")
print(f"Train: {X_train.shape[0]}  Val: {X_val.shape[0]}  "
      f"Test(bg): {X_test.shape[0]}  Sig eval: {X_sig_eval.shape[0]}")


# ─────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────
print("\n" + "="*50)
print("TRAINING WITH OUTLIER EXPOSURE")
print("="*50)

with strategy.scope():
    ae = FireflyT_ubV2_64_tight(INPUT_SHAPE).get_model()
    optimizer = Adam(LR)

ae.summary()
print(f"Bottleneck: 4×4×4 = 64 values  (vs 512 in base model)")


# ─────────────────────────────────────────────
# LOSS FUNCTIONS
# ─────────────────────────────────────────────
@tf.function
def nonzero_mse_per_sample(y_true, y_pred):
    """Per-hit MSE per sample — no batch reduction."""
    mask = tf.cast(y_true > 0, tf.float32)
    nz   = tf.reduce_sum(mask, axis=[1, 2, 3]) + 1e-8
    err  = tf.reduce_sum(mask * tf.square(y_true - y_pred), axis=[1, 2, 3])
    return err / nz

@tf.function
def nonzero_mse(y_true, y_pred):
    return tf.reduce_mean(nonzero_mse_per_sample(y_true, y_pred))

@tf.function
def train_step(x_bg, x_sig):
    with tf.GradientTape() as tape:
        # Background: minimise reconstruction error
        loss_bg = nonzero_mse(x_bg, ae(x_bg, training=True))

        # Outlier exposure: penalise reconstruction that is TOO GOOD for signal.
        # max(0, margin - mse) is zero once mse >= margin; gradients only fire
        # when the model is still reconstructing signal well.
        mse_sig  = nonzero_mse_per_sample(x_sig, ae(x_sig, training=True))
        loss_oe  = tf.reduce_mean(tf.maximum(0.0, OE_MARGIN - mse_sig))

        total = loss_bg + OE_LAMBDA * loss_oe

    grads = tape.gradient(total, ae.trainable_variables)
    optimizer.apply_gradients(zip(grads, ae.trainable_variables))
    return total, loss_bg, loss_oe


def eval_val_loss(X, batch=256):
    """Batched val-loss to avoid OOM on large arrays."""
    losses = []
    for i in range(0, len(X), batch):
        xb = tf.constant(X[i:i+batch])
        losses.append(float(nonzero_mse(xb, ae(xb, training=False))))
    return float(np.mean(losses))


# ─────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────
n_bg      = len(X_train)
n_sig_oe  = len(X_sig_oe)
steps     = n_bg // BATCH_SIZE
oe_batch  = max(1, int(BATCH_SIZE * OE_FRAC))

best_val  = np.inf
wait      = 0
log_rows  = []

for epoch in range(1, EPOCHS + 1):
    idx_bg  = np.random.permutation(n_bg)
    idx_sig = np.random.permutation(n_sig_oe)

    ep_total, ep_bg, ep_oe = [], [], []
    for step in range(steps):
        bi = idx_bg[step * BATCH_SIZE:(step + 1) * BATCH_SIZE]

        # Cycle through sig if smaller than bg
        si0 = (step * oe_batch) % n_sig_oe
        si1 = si0 + oe_batch
        if si1 <= n_sig_oe:
            si = idx_sig[si0:si1]
        else:
            si = np.concatenate([idx_sig[si0:], idx_sig[:si1 - n_sig_oe]])

        t, b, o = train_step(tf.constant(X_train[bi]), tf.constant(X_sig_oe[si]))
        ep_total.append(float(t))
        ep_bg.append(float(b))
        ep_oe.append(float(o))

    val_loss = eval_val_loss(X_val)
    mean_t   = np.mean(ep_total)
    mean_b   = np.mean(ep_bg)
    mean_o   = np.mean(ep_oe)

    log_rows.append({'epoch': epoch, 'loss': mean_t,
                     'loss_bg': mean_b, 'loss_oe': mean_o, 'val_loss': val_loss})

    improved = val_loss < best_val
    if improved:
        best_val = val_loss
        ae.save_weights(f"{OUTPUT_DIR}/best_weights.h5")
        wait = 0

    print(f"Epoch {epoch:3d}/{EPOCHS}  "
          f"loss={mean_t:.5f}  bg={mean_b:.5f}  oe={mean_o:.5f}  "
          f"val={val_loss:.5f}" + ("  *" if improved else f"  ({wait+1}/{PATIENCE})"))

    if not improved:
        wait += 1
        if wait >= PATIENCE:
            print("Early stopping.")
            break

# Restore best weights
ae.load_weights(f"{OUTPUT_DIR}/best_weights.h5")
pd.DataFrame(log_rows).to_csv(f"{OUTPUT_DIR}/training.log", index=False)

# Save full model for reloading (weights only avoids Keras version issues)
ae.save(f"{OUTPUT_DIR}/teacher_model.keras")


# ─────────────────────────────────────────────
# ANOMALY SCORES
# ─────────────────────────────────────────────
print("\n" + "="*50)
print("COMPUTING ANOMALY SCORES")
print("="*50)

def anomaly_score(model, X, batch_size=256):
    X_hat = model.predict(X, batch_size=batch_size, verbose=1)
    mask  = (X > 0).astype(np.float32)
    nz    = mask.sum(axis=(1, 2, 3))
    err   = ((X - X_hat) ** 2 * mask).sum(axis=(1, 2, 3))
    return np.where(nz > 0, err / nz, 0.0).astype(np.float32)

scores_bg_test = anomaly_score(ae, X_test)
scores_sig     = anomaly_score(ae, X_sig_eval)

np.save(f"{OUTPUT_DIR}/scores_bg_test.npy", scores_bg_test)
np.save(f"{OUTPUT_DIR}/scores_sig.npy",     scores_sig)

print(f"BG  mean: {scores_bg_test.mean():.6f}")
print(f"SIG mean: {scores_sig.mean():.6f}")
print(f"Sig/BG ratio: {scores_sig.mean() / max(scores_bg_test.mean(), 1e-9):.2f}x")


# ─────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────
log = pd.read_csv(f"{OUTPUT_DIR}/training.log")
fig, axes = plt.subplots(1, 3, figsize=(17, 5))

labels = np.concatenate([np.zeros(len(scores_bg_test)), np.ones(len(scores_sig))])

# 1. Score distributions
ax = axes[0]
bins = np.linspace(0, max(scores_bg_test.max(), scores_sig.max()) * 1.05, 80)
ax.hist(scores_bg_test, bins=bins, alpha=0.6, label=f"bg (n={len(scores_bg_test)})", density=True)
ax.hist(scores_sig,     bins=bins, alpha=0.6, label=f"sig eval (n={len(scores_sig)})", density=True)
ax.set_xlabel("Per-hit MSE")
ax.set_ylabel("Density")
ax.set_title("Anomaly score (tight bottleneck + OE)")
ax.legend()

# 2. ROC
fpr, tpr, _ = roc_curve(labels, np.concatenate([scores_bg_test, scores_sig]))
roc_auc = auc(fpr, tpr)
ax = axes[1]
ax.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")
ax.plot([0, 1], [0, 1], "k--")
ax.set_xlabel("FPR (bg mis-tagged)")
ax.set_ylabel("TPR (sig efficiency)")
ax.set_title("ROC curve")
ax.legend()

# 3. Training loss
ax = axes[2]
ax.plot(log["loss"],     label="train (total)")
ax.plot(log["loss_bg"],  label="train (bg recon)", linestyle="--")
ax.plot(log["val_loss"], label="val")
ax.set_xlabel("Epoch")
ax.set_title("Training loss")
ax.legend()

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/anomaly_results.png", dpi=150)
print(f"\nPlots saved → {OUTPUT_DIR}/anomaly_results.png")
print(f"ROC AUC: {roc_auc:.4f}")
print("\nAll done!")
