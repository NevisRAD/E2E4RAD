"""
Distil a student from the FROZEN co-learned teacher (best_teacher.h5).

Data, targets and metrics come from distill_common.py (build the cache once with
`python distill_common.py`). Each run writes to {DISTILL_DIR}/<run>/:
  best_student.h5   weights of the checkpoint with the best selection metric
  config.json       all CLI options + n_params + best epoch
  history.csv       per-epoch train loss / val metrics
  scores.npz        teacher target t_*, student output s_*, raw ADC adc_* on cosmic/bnb/nue eval sets
and appends one row (config + metrics) to {DISTILL_DIR}/summary.csv.

Selection metric: mean Spearman rho of student vs teacher target on cosmic val and OE val
(OE val is carved out of the OE half, so the held-out nue set is never touched).

Examples:
  python distill_frozen.py --run base_long --model models_neutrino:Firefly_uBV2_64
  python distill_frozen.py --run tailw --tail-gamma 1 --rank-w 0.5 --aug flip,overlay
  python distill_frozen.py --run big --model my_students:Wide --model-kwargs '{"width": 16}'
Extending: import this module and reuse build_model / Batcher / per_sample_loss / finish_run.
"""

import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

import argparse
import fcntl
import importlib
import json
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.stats import spearmanr

import distill_common as dc


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--model", default="models_neutrino:Firefly_uBV2_64", help="module:Class with .get_model()")
    p.add_argument("--model-kwargs", default="{}", help="JSON kwargs for the class constructor")
    p.add_argument("--init", default="", help="weights .h5 to start from (by_name, skip_mismatch)")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--sched", default="cosine", choices=["cosine", "const"])
    p.add_argument("--wd", type=float, default=0.0, help="AdamW weight decay (0 = Adam)")
    p.add_argument("--loss", default="mae", choices=["mae", "mse", "huber"])
    p.add_argument("--huber-delta", type=float, default=0.1)
    p.add_argument("--tail-gamma", type=float, default=0.0, help="weight = (y/mean y)^gamma")
    p.add_argument("--invdens", type=float, default=0.0, help="weight *= density(y)^-a, a in [0,1]")
    p.add_argument("--rank-w", type=float, default=0.0, help="weight of pairwise logistic ranking loss")
    p.add_argument("--rank-tau", type=float, default=0.05)
    p.add_argument("--oe-frac", type=float, default=-1, help="fraction of OE images per batch (-1 = natural)")
    p.add_argument("--aug", default="", help="comma list: flip, overlay (teacher run online on augmented views)")
    p.add_argument("--overlay-p", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=dc.DISTILL_DIR)
    return p.parse_args(argv)


# ─────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────
def build_model(spec, kwargs):
    mod, cls = spec.split(":")
    return getattr(importlib.import_module(mod), cls)(dc.INPUT_SHAPE, **kwargs).get_model()


# ─────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────
class Batcher:
    """GPU-resident cosmic train + OE train; yields (x, y_cached) index batches with a set OE fraction."""

    def __init__(self, batch, oe_frac, seed):
        Xb, yb, _ = dc.load_split("train")
        Xo, yo, _ = dc.load_split("oe_train")
        self.n_bg, self.n_oe = len(Xb), len(Xo)
        self.X = tf.constant(np.concatenate([Xb, Xo]))
        self.y = tf.constant(np.concatenate([yb, yo]))
        self.y_np = np.concatenate([yb, yo])
        if oe_frac < 0:
            oe_frac = self.n_oe / (self.n_bg + self.n_oe)
        self.k_oe = int(round(batch * oe_frac))
        self.k_bg = batch - self.k_oe
        self.steps = self.n_bg // self.k_bg
        self.rng = np.random.default_rng(seed)

    def epoch(self):
        pb = self.rng.permutation(self.n_bg)
        po = self.rng.permutation(self.n_oe)
        for i in range(self.steps):
            ib = pb[i * self.k_bg:(i + 1) * self.k_bg]
            io = po[np.arange(i * self.k_oe, (i + 1) * self.k_oe) % self.n_oe] + self.n_bg
            yield tf.constant(np.concatenate([ib, io]).astype(np.int32))


def density_weights(y, a, bins=60):
    """Per-sample weight table: inverse histogram density of target y, mean 1."""
    h, edges = np.histogram(y, bins=bins)
    d = np.maximum(h, 1)[np.clip(np.digitize(y, edges[1:-1]), 0, bins - 1)].astype(np.float32)
    w = d ** (-a)
    return w / w.mean()


# ─────────────────────────────────────────────
# AUGMENTATION + ONLINE TEACHER
# ─────────────────────────────────────────────
_NORM = np.load(f"{dc.MODEL_DIR}/norm_params.npy")
_DMAX = float(_NORM[1])


def overlay(x, x2, p):
    """Physical overlay: sum raw ADC of two images, renormalise. Applied per sample with prob p."""
    q = tf.math.expm1(x * _DMAX) + tf.math.expm1(x2 * _DMAX)
    xo = tf.clip_by_value(tf.math.log1p(q) / _DMAX, 0.0, 1.0)
    m = tf.cast(tf.random.uniform([tf.shape(x)[0], 1, 1, 1]) < p, tf.float32)
    return m * xo + (1 - m) * x


def random_flip(x):
    n = tf.shape(x)[0]
    f1 = tf.cast(tf.random.uniform([n, 1, 1, 1]) < 0.5, tf.float32)
    f2 = tf.cast(tf.random.uniform([n, 1, 1, 1]) < 0.5, tf.float32)
    x = f1 * tf.reverse(x, [1]) + (1 - f1) * x
    return f2 * tf.reverse(x, [2]) + (1 - f2) * x


def teacher_target_tf(teacher, x):
    xhat = teacher(x, training=False)
    mask = tf.cast(x > 0, tf.float32)
    nz = tf.reduce_sum(mask, axis=[1, 2, 3]) + 1e-8
    s = tf.reduce_sum(mask * tf.square(x - xhat), axis=[1, 2, 3]) / nz
    return tf.math.log1p(s * dc.Y_SCALE)


# ─────────────────────────────────────────────
# LOSS
# ─────────────────────────────────────────────
def per_sample_loss(kind, y, s, delta):
    e = s - y
    if kind == "mae":
        return tf.abs(e)
    if kind == "mse":
        return tf.square(e)
    a = tf.abs(e)
    return tf.where(a < delta, 0.5 * tf.square(e) / delta, a - 0.5 * delta)


def rank_loss(y, s, tau, n=256):
    """Pairwise logistic ranking loss on the first n samples of the batch."""
    y, s = y[:n], s[:n]
    dy = y[:, None] - y[None, :]
    ds = s[:, None] - s[None, :]
    valid = tf.cast(tf.abs(dy) > 0.02, tf.float32)
    l = tf.nn.softplus(-tf.sign(dy) * ds / tau) * valid
    return tf.reduce_sum(l) / (tf.reduce_sum(valid) + 1e-8)


def tail_weight(y, gamma, ymean):
    return tf.pow(tf.maximum(y, 1e-3) / ymean, gamma) if gamma else tf.ones_like(y)


# ─────────────────────────────────────────────
# EVAL / BOOKKEEPING
# ─────────────────────────────────────────────
def selection_metric(model, val_sets):
    rhos = [spearmanr(y, dc.predict(model, X))[0] for X, y in val_sets]
    return float(np.mean(rhos)), rhos


def finish_run(model, args_dict, out_dir, extra=None):
    """Score eval sets with `model` (best weights loaded), save scores.npz, append summary.csv row."""
    t, s, adc = {}, {}, {}
    for k, split in dc.EVAL_SETS.items():
        X, t[k], adc[k] = dc.load_split(split, mmap=True)
        s[k] = dc.predict(model, X)
    np.savez(f"{out_dir}/scores.npz", **{f"{p}_{k}": d[k] for p, d in (("t", t), ("s", s), ("adc", adc)) for k in t})
    m = dc.all_metrics(t, s, adc)
    row = {**args_dict, **(extra or {}), **m}
    summ = f"{os.path.dirname(out_dir.rstrip('/'))}/summary.csv"
    with open(summ + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        df = pd.read_csv(summ) if os.path.exists(summ) else pd.DataFrame()
        pd.concat([df, pd.DataFrame([row])], ignore_index=True).to_csv(summ, index=False)
    keys = ["r_cosmic", "r_bnb", "r_nue", "rho_cosmic", "rho_nue", "agree1_nue", "auc_nue", "eff1_nue", "eff0p1_nue", "eff1_nue_lowq"]
    print("FINAL " + "  ".join(f"{k}={m[k]:.4f}" for k in keys), flush=True)
    return m


def main(argv=None):
    args = get_args(argv)
    tf.keras.utils.set_random_seed(args.seed)
    out_dir = f"{args.out}/{args.run}"
    os.makedirs(out_dir, exist_ok=True)

    model = build_model(args.model, json.loads(args.model_kwargs))
    if args.init:
        model.load_weights(args.init, by_name=True, skip_mismatch=True)
    n_params = int(model.count_params())
    print(f"[{args.run}] {args.model} params={n_params}", flush=True)

    data = Batcher(args.batch, args.oe_frac, args.seed)
    augs = [a for a in args.aug.split(",") if a]
    teacher = dc.load_teacher() if augs else None
    ymean = float(data.y_np.mean())
    w_tab = tf.constant(density_weights(data.y_np, args.invdens)) if args.invdens else None

    total = args.epochs * data.steps
    lr = (tf.keras.optimizers.schedules.CosineDecay(args.lr, total, alpha=0.01)
          if args.sched == "cosine" else args.lr)
    opt = (tf.keras.optimizers.AdamW(lr, weight_decay=args.wd) if args.wd
           else tf.keras.optimizers.Adam(lr))

    @tf.function
    def train_step(idx):
        x = tf.gather(data.X, idx)
        y = tf.gather(data.y, idx)
        if augs:
            if "overlay" in augs:
                x = overlay(x, tf.random.shuffle(x), args.overlay_p)
            if "flip" in augs:
                x = random_flip(x)
            y = teacher_target_tf(teacher, x)
        w = tail_weight(y, args.tail_gamma, ymean)
        if w_tab is not None and not augs:
            w = w * tf.gather(w_tab, idx)
        with tf.GradientTape() as tape:
            s = tf.reshape(model(x, training=True), [-1])
            loss = tf.reduce_sum(w * per_sample_loss(args.loss, y, s, args.huber_delta)) / tf.reduce_sum(w)
            if args.rank_w:
                loss += args.rank_w * rank_loss(y, s, args.rank_tau)
            loss_tot = loss + tf.add_n(model.losses) if model.losses else loss
        g = tape.gradient(loss_tot, model.trainable_variables)
        opt.apply_gradients(zip(g, model.trainable_variables))
        return loss

    Xv, yv, _ = dc.load_split("val")
    Xov, yov, _ = dc.load_split("oe_val")
    val_sets = [(Xv, yv), (Xov, yov)]

    best, best_ep, wait, hist = -np.inf, 0, 0, []
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        losses = [float(train_step(idx)) for idx in data.epoch()]
        sel, rhos = selection_metric(model, val_sets)
        mae_v = float(np.abs(dc.predict(model, Xv) - yv).mean())
        imp = sel > best
        if imp:
            best, best_ep, wait = sel, ep, 0
            model.save_weights(f"{out_dir}/best_student.h5")
        else:
            wait += 1
        hist.append({"epoch": ep, "loss": np.mean(losses), "sel": sel, "rho_val": rhos[0],
                     "rho_oe_val": rhos[1], "mae_val": mae_v, "sec": time.time() - t0})
        if ep % 10 == 0 or imp:
            print(f"ep {ep:4d} loss={np.mean(losses):.4f} rho_val={rhos[0]:.4f} rho_oe={rhos[1]:.4f} "
                  f"mae_val={mae_v:.4f} {'*' if imp else wait} ({time.time() - t0:.1f}s)", flush=True)
        if wait >= args.patience:
            print("early stop", flush=True)
            break

    pd.DataFrame(hist).to_csv(f"{out_dir}/history.csv", index=False)
    model.load_weights(f"{out_dir}/best_student.h5")
    cfg = {**vars(args), "n_params": n_params, "best_epoch": best_ep, "best_sel": best}
    json.dump(cfg, open(f"{out_dir}/config.json", "w"), indent=1)
    return finish_run(model, cfg, out_dir)


if __name__ == "__main__":
    main()
