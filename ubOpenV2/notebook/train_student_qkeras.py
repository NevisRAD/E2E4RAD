"""
Co-learning of teacher and student with Outlier Exposure.

Mirrors cicada/cicada-training.py for ubOpenV2:

  For each outer epoch:
    1. Train teacher one epoch: bg reconstruction + OE margin loss on sig
       (same joint loss as legacy/notebook/train_teacher.py)
    2. Save best teacher checkpoint; RELOAD best checkpoint
    3. Precompute ALL student targets from the best teacher on
       X_train_student = concat(X_train, X_sig_oe)  — CICADA-style OE mixing
    4. Train student N_STUDENT mini-epochs on the fresh, stable targets
       via model.fit() with precomputed (X, y) — no live teacher calls

  Using the best checkpoint (not current epoch weights) for target computation
  ensures targets are stable, letting the QKeras student converge.

Input files:
  {BASE_DIR}/ubOpen/neutrino_plane2_bg.h5
  {BASE_DIR}/ubOpen/neutrino_plane2_sig_nue.h5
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
from tensorflow.keras.callbacks import ModelCheckpoint, CSVLogger, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc

from models_neutrino import FireflyT_ubV2_64_tight, Firefly_uBV2_64

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BASE_DIR     = "/nevis/riverside/data/sc5303/RAD/E2E4RAD/ubOpenV2/data"
BG_FILE      = f"{BASE_DIR}/ubOpen/neutrino_plane2_bg.h5"
SIG_FILE     = f"{BASE_DIR}/ubOpen/neutrino_plane2_sig_nue.h5"
OUTPUT_DIR   = f"{BASE_DIR}/anomaly_model/student_qkeras"

VAL_SPLIT    = 0.15
TEST_SPLIT   = 0.20
EPOCHS        = 100           # outer (teacher) epochs
N_STUDENT     = 10            # student mini-epochs per teacher epoch (CICADA ratio)
TEACHER_BATCH = 512           # teacher step batch (smaller → avoids GPU OOM after many epochs)
STUDENT_BATCH = 1024          # student fit batch (can be larger; no Conv2DTranspose)
LR_T          = 1e-3
LR_S          = 1e-3
PATIENCE      = 15            # teacher early stopping

# Teacher OE (from legacy/notebook/train_teacher.py)
OE_LAMBDA    = 0.5
OE_MARGIN    = 0.05

OE_FRAC      = 0.25          # sig batch fraction per teacher step
MIN_HITS     = 50
Y_SCALE      = 100
INPUT_SHAPE  = (64, 64, 1)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# GPU
# ─────────────────────────────────────────────
gpus = tf.config.list_physical_devices("GPU")
print(f"GPUs available: {len(gpus)}")
strategy      = tf.distribute.MirroredStrategy() if len(gpus) > 1 else tf.distribute.get_strategy()
n_gpu         = len(gpus) if len(gpus) > 1 else 1
TEACHER_BATCH = TEACHER_BATCH * n_gpu
STUDENT_BATCH = STUDENT_BATCH * n_gpu
print(f"Teacher batch: {TEACHER_BATCH}  Student batch: {STUDENT_BATCH}")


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
    print(f"  activity filter: kept {mask.sum()}/{len(X)} (min_hits={min_hits})")
    return X[mask]


# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
print("\nLoading bg patches...")
X_bg  = load_patches(BG_FILE)
X_bg  = filter_low_activity(X_bg)

print("Loading sig patches...")
X_sig = load_patches(SIG_FILE)
X_sig = filter_low_activity(X_sig)

X_train, X_test = train_test_split(X_bg,    test_size=TEST_SPLIT, random_state=42)
X_train, X_val  = train_test_split(X_train, test_size=VAL_SPLIT,  random_state=42)
del X_bg

X_sig_oe, X_sig_eval = train_test_split(X_sig, test_size=0.5, random_state=42)
del X_sig
print(f"Train: {X_train.shape[0]}  Val: {X_val.shape[0]}  "
      f"Test: {X_test.shape[0]}  Sig OE: {X_sig_oe.shape[0]}  Sig eval: {X_sig_eval.shape[0]}")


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

# CICADA-style: merge bg train + sig OE into one student training array upfront
X_train_student = np.concatenate([X_train, X_sig_oe], axis=0)
print(f"Student train set (bg+sig): {X_train_student.shape[0]}")


# ─────────────────────────────────────────────
# MODELS
# ─────────────────────────────────────────────
with strategy.scope():
    teacher = FireflyT_ubV2_64_tight(INPUT_SHAPE).get_model()
    student = Firefly_uBV2_64(INPUT_SHAPE).get_model()
    opt_t   = Adam(LR_T)
    opt_s   = Adam(LR_S)

teacher.compile(optimizer=opt_t, loss="mse")   # compiled for teacher.fit during warmup
student.compile(optimizer=opt_s, loss="mae")

teacher.summary()
student.summary()
print(f"Teacher params: {teacher.count_params():,}  Student params: {student.count_params():,}")


# ─────────────────────────────────────────────
# TEACHER LOSS FUNCTIONS
# ─────────────────────────────────────────────
# No @tf.function on helpers — they're called with varying batch sizes
# (TEACHER_BATCH in teacher_step, 512 in get_student_targets, 256 in eval).
# Leaving them as plain Python avoids spurious retraces.
def nonzero_mse_per_sample(y_true, y_pred):
    mask = tf.cast(y_true > 0, tf.float32)
    nz   = tf.reduce_sum(mask, axis=[1, 2, 3]) + 1e-8
    err  = tf.reduce_sum(mask * tf.square(y_true - y_pred), axis=[1, 2, 3])
    return err / nz

def nonzero_mse(y_true, y_pred):
    return tf.reduce_mean(nonzero_mse_per_sample(y_true, y_pred))

# input_signature fixes a single trace for the large gradient graph —
# prevents OOM-on-retrace that occurs after many student.fit() cycles.
_patch_spec = tf.TensorSpec(shape=(None, 64, 64, 1), dtype=tf.float32)

@tf.function(input_signature=[_patch_spec, _patch_spec])
def teacher_step(x_bg, x_sig):
    """Teacher gradient step: bg reconstruction + OE margin loss."""
    with tf.GradientTape() as tape:
        loss_bg  = nonzero_mse(x_bg, teacher(x_bg, training=True))
        mse_sig  = nonzero_mse_per_sample(x_sig, teacher(x_sig, training=True))
        loss_oe  = tf.reduce_mean(tf.maximum(0.0, OE_MARGIN - mse_sig))
        loss_t   = loss_bg + OE_LAMBDA * loss_oe
    grads = tape.gradient(loss_t, teacher.trainable_variables)
    opt_t.apply_gradients(zip(grads, teacher.trainable_variables))
    return loss_t, loss_bg, loss_oe

def eval_teacher_val(X, batch=256):
    losses = []
    for i in range(0, len(X), batch):
        xb = tf.constant(X[i:i+batch])
        losses.append(float(nonzero_mse(xb, teacher(xb, training=False))))
    return float(np.mean(losses))


# ─────────────────────────────────────────────
# STUDENT TARGET COMPUTATION  (CICADA pattern)
# ─────────────────────────────────────────────
def get_student_targets(X, batch=512):
    """
    Compute student regression targets from the current (best) teacher weights.
    Target = log1p(nonzero_mse_per_sample × Y_SCALE), shape (N, 1).
    Called once per outer epoch after reloading the best teacher checkpoint.
    """
    targets = []
    for i in range(0, len(X), batch):
        xb  = tf.constant(X[i:i+batch])
        mse = nonzero_mse_per_sample(xb, teacher(xb, training=False))
        targets.append(np.log1p(mse.numpy() * Y_SCALE))
    return np.concatenate(targets).astype(np.float32).reshape(-1, 1)


# ─────────────────────────────────────────────
# TRAINING LOOP  (CICADA outer loop)
# ─────────────────────────────────────────────
n_bg     = len(X_train)
n_sig_oe = len(X_sig_oe)
steps    = n_bg // TEACHER_BATCH
oe_batch = max(1, int(TEACHER_BATCH * OE_FRAC))

best_t_val = np.inf;  wait_t = 0
best_s_val = np.inf
log_rows   = []

TEACHER_CKPT = f"{OUTPUT_DIR}/best_teacher.h5"

print("\n" + "="*60)
print("CO-LEARNING  (CICADA-style: best-checkpoint targets)")
print("="*60)

for epoch in range(1, EPOCHS + 1):
    idx_bg  = np.random.permutation(n_bg)
    idx_sig = np.random.permutation(n_sig_oe)

    ep_t, ep_bg_t, ep_oe_t = [], [], []

    # ── 1. Train teacher one epoch ────────────────────────────────
    for step in range(steps):
        bi  = idx_bg[step * TEACHER_BATCH:(step + 1) * TEACHER_BATCH]
        si0 = (step * oe_batch) % n_sig_oe
        si1 = si0 + oe_batch
        if si1 <= n_sig_oe:
            si = idx_sig[si0:si1]
        else:
            si = np.concatenate([idx_sig[si0:], idx_sig[:si1 - n_sig_oe]])
        lt, lbt, lot = teacher_step(tf.constant(X_train[bi]),
                                    tf.constant(X_sig_oe[si]))
        ep_t.append(float(lt)); ep_bg_t.append(float(lbt)); ep_oe_t.append(float(lot))

    t_val = eval_teacher_val(X_val)
    t_imp = t_val < best_t_val
    if t_imp:
        best_t_val = t_val
        teacher.save_weights(TEACHER_CKPT)
        wait_t = 0
    else:
        wait_t += 1

    # ── 2. Reload best teacher checkpoint (CICADA key step) ───────
    teacher.load_weights(TEACHER_CKPT)

    # ── 3. Precompute student targets from best teacher ───────────
    print(f"  Epoch {epoch}: computing student targets...", end=" ", flush=True)
    y_train_student = get_student_targets(X_train_student)
    y_val_student   = get_student_targets(X_val)
    print(f"bg_target_mean={y_train_student[:len(X_train)].mean():.3f}  "
          f"sig_target_mean={y_train_student[len(X_train):].mean():.3f}")

    # ── 4. Train student N_STUDENT mini-epochs on stable targets ──
    hist = student.fit(
        X_train_student, y_train_student,
        validation_data=(X_val, y_val_student),
        epochs=N_STUDENT,
        batch_size=STUDENT_BATCH,
        verbose=0,
    )
    s_val = float(hist.history["val_loss"][-1])
    s_imp = s_val < best_s_val
    if s_imp:
        best_s_val = s_val
        student.save_weights(f"{OUTPUT_DIR}/best_student.h5")

    mean_t = np.mean(ep_t); mean_bt = np.mean(ep_bg_t); mean_ot = np.mean(ep_oe_t)
    log_rows.append({"epoch": epoch,
                     "teacher_bg": mean_bt, "teacher_oe": mean_ot, "teacher_val": t_val,
                     "student_val": s_val})

    print(f"Epoch {epoch:3d}/{EPOCHS}  "
          f"T: bg={mean_bt:.5f} oe={mean_ot:.5f} val={t_val:.5f}{'*' if t_imp else f'({wait_t})'}"
          f"  |  S: val={s_val:.5f}{'*' if s_imp else ''}")

    if wait_t >= PATIENCE:
        print("Teacher early stopping.")
        break

teacher.load_weights(TEACHER_CKPT)
student.load_weights(f"{OUTPUT_DIR}/best_student.h5")
teacher.save(f"{OUTPUT_DIR}/teacher_model.keras")
student.save(f"{OUTPUT_DIR}/student_model.keras")
pd.DataFrame(log_rows).to_csv(f"{OUTPUT_DIR}/training.log", index=False)
print(f"Best teacher val: {best_t_val:.6f}  Best student val: {best_s_val:.6f}")


# ─────────────────────────────────────────────
# ANOMALY SCORES
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("COMPUTING ANOMALY SCORES")
print("="*60)

def teacher_scores_np(X, batch=256):
    out = []
    for i in range(0, len(X), batch):
        xb = tf.constant(X[i:i+batch])
        out.append(nonzero_mse_per_sample(xb, teacher(xb, training=False)).numpy())
    return np.concatenate(out).astype(np.float32)

def student_scores_np(X, batch=256):
    out = []
    for i in range(0, len(X), batch):
        out.append(student(tf.constant(X[i:i+batch]), training=False).numpy().ravel())
    return np.concatenate(out).astype(np.float32)

t_bg  = teacher_scores_np(X_test);      t_sig = teacher_scores_np(X_sig_eval)
s_bg  = student_scores_np(X_test);      s_sig = student_scores_np(X_sig_eval)

for arr, name in [(t_bg, "teacher_bg"), (t_sig, "teacher_sig"),
                  (s_bg, "student_bg"),  (s_sig, "student_sig")]:
    np.save(f"{OUTPUT_DIR}/scores_{name}.npy", arr)

t_log = np.log1p(t_bg * Y_SCALE)
corr  = float(np.corrcoef(t_log, s_bg)[0, 1])

labels_t = np.concatenate([np.zeros(len(t_bg)), np.ones(len(t_sig))])
fpr_t, tpr_t, _ = roc_curve(labels_t, np.concatenate([t_bg, t_sig]))
auc_t = auc(fpr_t, tpr_t)

labels_s = np.concatenate([np.zeros(len(s_bg)), np.ones(len(s_sig))])
fpr_s, tpr_s, _ = roc_curve(labels_s, np.concatenate([s_bg, s_sig]))
auc_s = auc(fpr_s, tpr_s)

print(f"Teacher  AUC={auc_t:.4f}  BG={t_bg.mean():.5f}  SIG={t_sig.mean():.5f}")
print(f"Student  AUC={auc_s:.4f}  BG={s_bg.mean():.4f}  SIG={s_sig.mean():.4f}")
print(f"Teacher–student correlation (bg test, log-space): r={corr:.4f}")


# ─────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────
log = pd.DataFrame(log_rows)

fig, axes = plt.subplots(1, 4, figsize=(22, 5))

ax = axes[0]
ax.plot(log["teacher_bg"],  label="teacher bg")
ax.plot(log["teacher_oe"],  label="teacher oe",  linestyle=":")
ax.plot(log["teacher_val"], label="teacher val", linestyle="--")
ax.plot(log["student_val"], label="student val")
ax.set_xlabel("Epoch")
ax.set_title("Training losses")
ax.legend(fontsize=8)

ax = axes[1]
all_s = np.concatenate([s_bg, s_sig])
bins = np.linspace(all_s.min(), all_s.max() * 1.05, 80)
ax.hist(s_bg,  bins=bins, alpha=0.6, density=True, label=f"bg  n={len(s_bg)}")
ax.hist(s_sig, bins=bins, alpha=0.6, density=True, label=f"sig n={len(s_sig)}")
ax.set_xlabel("Student score")
ax.set_ylabel("Density")
ax.set_title(f"Score distributions  AUC={auc_s:.3f}")
ax.legend(fontsize=8)

ax = axes[2]
ax.plot(fpr_t, tpr_t, "k--", label=f"Teacher  AUC={auc_t:.3f}")
ax.plot(fpr_s, tpr_s,        label=f"Student  AUC={auc_s:.3f}")
ax.plot([0, 1], [0, 1], "gray", linestyle=":")
ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
ax.set_title("ROC curve"); ax.legend()

ax = axes[3]
ax.scatter(t_log, s_bg, s=1, alpha=0.3, rasterized=True)
ax.set_xlabel("Teacher log1p(MSE × Y_SCALE)")
ax.set_ylabel("Student prediction")
ax.set_title(f"Teacher–student correlation  r={corr:.3f}")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/results.png", dpi=150)
plt.close()
print(f"\nPlot saved → {OUTPUT_DIR}/results.png")
print("All done!")
