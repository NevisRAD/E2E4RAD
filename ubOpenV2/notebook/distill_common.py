"""
Shared data / teacher / metrics helpers for distillation from the FROZEN teacher.

Splits, activity filter and normalisation reproduce train_student_qkeras.py exactly
(random_state=42), so the cosmic test, held-out nue and BNB sets are the paper's.
On top of that, an OE-val split is carved out of the nue OE half (never the
held-out half) so the student checkpoint can be chosen on the high-score tail.

Cache (built once by build_cache()):
  {CACHE_DIR}/X_<split>.npy    normalised images, (N, 64, 64, 1) float32
  {CACHE_DIR}/y_<split>.npy    teacher target log1p(100 * s_T), (N,) float32
  {CACHE_DIR}/adc_<split>.npy  raw ADC sum, (N,) float32
"""

import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

import numpy as np
import h5py
from sklearn.model_selection import train_test_split
from scipy.stats import pearsonr, spearmanr

BASE_DIR     = "/nevis/riverside/data/sc5303/RAD/E2E4RAD/ubOpenV2/data"
BG_FILE      = f"{BASE_DIR}/ubOpen/neutrino_plane2_bg.h5"
SIG_FILE     = f"{BASE_DIR}/ubOpen/neutrino_plane2_sig_nue.h5"
BNB_FILE     = f"{BASE_DIR}/ubOpen/neutrino_plane2_sig_bnb.h5"
MODEL_DIR    = f"{BASE_DIR}/anomaly_model/student_qkeras"
TEACHER_CKPT = f"{MODEL_DIR}/best_teacher.h5"
OLD_STUDENT  = f"{MODEL_DIR}/best_student.h5"
DISTILL_DIR  = f"{BASE_DIR}/anomaly_model/distill"
CACHE_DIR    = f"{DISTILL_DIR}/_cache"

VAL_SPLIT    = 0.15
TEST_SPLIT   = 0.20
OE_VAL_SPLIT = 0.15
MIN_HITS     = 50
Y_SCALE      = 100
INPUT_SHAPE  = (64, 64, 1)

SPLITS = ["train", "val", "test", "oe_train", "oe_val", "nue_eval", "bnb"]
EVAL_SETS = {"cosmic": "test", "bnb": "bnb", "nue": "nue_eval"}


def load_patches(h5_path):
    with h5py.File(h5_path, "r") as f:
        imgs = f["image"][:]
    return imgs[..., np.newaxis].astype(np.float32)


def filter_low_activity(X, min_hits=MIN_HITS):
    hits = (X[..., 0] > 0).sum(axis=(1, 2))
    return X[hits >= min_hits]


def nonzero_mse_np(x, xhat):
    mask = (x > 0).astype(np.float32)
    nz = mask.sum(axis=(1, 2, 3)) + 1e-8
    return ((mask * (x - xhat) ** 2).sum(axis=(1, 2, 3)) / nz).astype(np.float32)


def load_teacher():
    from models_neutrino import FireflyT_ubV2_64_tight
    teacher = FireflyT_ubV2_64_tight(INPUT_SHAPE).get_model()
    teacher.load_weights(TEACHER_CKPT)
    teacher.trainable = False
    return teacher


def teacher_scores(teacher, X, batch=1024):
    """Raw teacher score s_T (nonzero-pixel MSE)."""
    out = []
    for i in range(0, len(X), batch):
        xb = X[i:i + batch]
        out.append(nonzero_mse_np(xb, teacher(xb, training=False).numpy()))
    return np.concatenate(out)


def to_target(s_t):
    return np.log1p(s_t * Y_SCALE).astype(np.float32)


def build_cache():
    os.makedirs(CACHE_DIR, exist_ok=True)
    norm = np.load(f"{MODEL_DIR}/norm_params.npy")
    data_min, data_max = float(norm[0]), float(norm[1])

    def normalise(X):
        return np.clip((np.log1p(X) - data_min) / (data_max - data_min), 0.0, 1.0).astype(np.float32)

    X_bg = filter_low_activity(load_patches(BG_FILE))
    X_train, X_test = train_test_split(X_bg, test_size=TEST_SPLIT, random_state=42)
    X_train, X_val = train_test_split(X_train, test_size=VAL_SPLIT, random_state=42)
    del X_bg
    X_sig = filter_low_activity(load_patches(SIG_FILE))
    X_oe, X_nue_eval = train_test_split(X_sig, test_size=0.5, random_state=42)
    del X_sig
    X_oe_train, X_oe_val = train_test_split(X_oe, test_size=OE_VAL_SPLIT, random_state=42)
    X_bnb = filter_low_activity(load_patches(BNB_FILE))

    raw = {"train": X_train, "val": X_val, "test": X_test, "oe_train": X_oe_train,
           "oe_val": X_oe_val, "nue_eval": X_nue_eval, "bnb": X_bnb}
    teacher = load_teacher()
    for name, Xr in raw.items():
        np.save(f"{CACHE_DIR}/adc_{name}.npy", Xr.sum(axis=(1, 2, 3)).astype(np.float32))
        Xn = normalise(Xr)
        np.save(f"{CACHE_DIR}/X_{name}.npy", Xn)
        np.save(f"{CACHE_DIR}/y_{name}.npy", to_target(teacher_scores(teacher, Xn)))
        print(f"  cached {name:9s} {Xn.shape}", flush=True)
    open(f"{CACHE_DIR}/DONE", "w").write("ok\n")


def load_split(name, mmap=False):
    if not os.path.exists(f"{CACHE_DIR}/DONE"):
        raise RuntimeError(f"cache not built; run `python distill_common.py` once ({CACHE_DIR}/DONE missing)")
    X = np.load(f"{CACHE_DIR}/X_{name}.npy", mmap_mode="r" if mmap else None)
    return X, np.load(f"{CACHE_DIR}/y_{name}.npy"), np.load(f"{CACHE_DIR}/adc_{name}.npy")


def predict(model, X, batch=2048):
    out = []
    for i in range(0, len(X), batch):
        out.append(np.asarray(model(np.asarray(X[i:i + batch]), training=False)).ravel())
    return np.concatenate(out).astype(np.float32)


# ─────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────
def threshold_at(bg_scores, acc):
    """Score threshold that accepts a fraction `acc` of background."""
    return float(np.quantile(bg_scores, 1.0 - acc))


def eff_at(bg, sig, acc):
    return float((sig > threshold_at(bg, acc)).mean())


def roc_auc(bg, sig):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(np.r_[np.zeros(len(bg)), np.ones(len(sig))], np.r_[bg, sig]))


def wp_agreement(t_bg, s_bg, t, s, acc):
    """Fraction of teacher-selected images also selected by the student, at equal bg acceptance."""
    sel_t = t > threshold_at(t_bg, acc)
    sel_s = s > threshold_at(s_bg, acc)
    return float((sel_t & sel_s).sum() / max(sel_t.sum(), 1))


def all_metrics(t, s, adc):
    """t, s, adc: dicts keyed by EVAL_SETS names (cosmic/bnb/nue) → arrays."""
    m = {}
    for k in EVAL_SETS:
        m[f"r_{k}"] = float(pearsonr(t[k], s[k])[0])
        m[f"rho_{k}"] = float(spearmanr(t[k], s[k])[0])
        m[f"slope_{k}"] = float(np.polyfit(t[k], s[k], 1)[0])
        m[f"mae_{k}"] = float(np.abs(t[k] - s[k]).mean())
    for k in ("bnb", "nue"):
        m[f"auc_{k}"] = roc_auc(s["cosmic"], s[k])
        for acc, tag in ((0.1, "10"), (0.01, "1"), (0.001, "0p1")):
            m[f"eff{tag}_{k}"] = eff_at(s["cosmic"], s[k], acc)
        for acc, tag in ((0.01, "1"), (0.001, "0p1")):
            m[f"agree{tag}_{k}"] = wp_agreement(t["cosmic"], s["cosmic"], t[k], s[k], acc)
    m["agree1_cosmic"] = wp_agreement(t["cosmic"], s["cosmic"], t["cosmic"], s["cosmic"], 0.01)
    # nue efficiency at 1% acceptance in the lowest-charge third of nue images
    lo = adc["nue"] < np.quantile(adc["nue"], 1 / 3)
    m["eff1_nue_lowq"] = float((s["nue"][lo] > threshold_at(s["cosmic"], 0.01)).mean())
    m["eff1_nue_lowq_teacher"] = float((t["nue"][lo] > threshold_at(t["cosmic"], 0.01)).mean())
    return m


if __name__ == "__main__":
    build_cache()
