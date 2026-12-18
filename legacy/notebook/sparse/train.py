#!/usr/bin/env python
"""Distil a sparse student (or a dense control) from the frozen teacher on a pooled input.  ``sparsepix`` env.

Port of distill_frozen.py to Keras 3: same cache, splits, targets (teacher score of the 64x64 image), loss
(tail-weighted MAE), OE fraction, online flip / overlay augmentation with the teacher re-run on the augmented
64x64 image (teacher = TF SavedModel written by export_teacher.py), cosine schedule, and checkpoint selection on
the mean Spearman rho of cosmic val and OE val.  The student sees the image after frontend.FrontEnd
(sum-pooling, threshold, unsigned fixed point).

  --kind sparse   model.build_sparse: InputReduce(n_max) + sparse convs (HGQ2 quantised).  With --beta0 > 0 the
                  training has two stages: all --epochs with bit widths trained (EBOPs regulariser), then
                  --ft-epochs with the quantisers frozen and the checkpoint selected there.  With --beta0 0 the
                  bit widths stay at their initial value and the checkpoint is selected over all epochs.
  --kind dense    model.build_dense: float QDeep-like control on the same input; --dense-nmax N cuts the input
                  to the first N active cells (truncation without sparse layers).

Output: {MODELS}/<run>/  config.json (model), args.json, model.weights.h5, history.csv, scores.npz
        (t_, s_, adc_, nact_ per eval set) and one row in {MODELS}/summary.csv.

  SPY=/nevis/riverside/data/sc5303/conda_environments/envs/sparsepix/bin/python
  CUDA_VISIBLE_DEVICES=1 $SPY train.py --run sp_p2_n64 --kind sparse --pool 2 --nmax 64 --convs 4,8 --pools 2,4
  CUDA_VISIBLE_DEVICES=2 $SPY train.py --run dn_p1 --kind dense --pool 1 --convs 4,6,8,8 --pools 2,2,2,2
"""
import argparse
import csv
import fcntl
import json
import os
import sys
import time
from pathlib import Path

os.environ["TF_USE_LEGACY_KERAS"] = "0"            # distill_common would set 1 (Keras 2); this trainer is Keras 3
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))

import keras  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import distill_common as dc  # noqa: E402
import frontend as F  # noqa: E402
from model import ModelConfig, build  # noqa: E402

MODELS = Path(dc.BASE_DIR) / "anomaly_model" / "sparse"
TEACHER = MODELS / "teacher_savedmodel"


def ints(s):
    return tuple(int(x) for x in s.split(","))


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--kind", default="sparse", choices=("sparse", "dense"))
    p.add_argument("--pool", type=int, default=2, help="front-end sum-pooling of the 64x64 image")
    p.add_argument("--thr", type=float, default=0.0, help="front-end threshold on the pooled charge [ADC]")
    p.add_argument("--bits", type=int, default=10, help="input format ufixed<bits,0>")
    p.add_argument("--nmax", type=int, default=64)
    p.add_argument("--convs", default="4,8")
    p.add_argument("--pools", default="2,4")
    p.add_argument("--fc", type=int, default=16)
    p.add_argument("--pool-op", default="avg", choices=("avg", "max"))
    p.add_argument("--beta0", type=float, default=1e-6)
    p.add_argument("--w-bits", type=int, default=8)
    p.add_argument("--a-int", type=int, default=4)
    p.add_argument("--a-frac", type=int, default=8)
    p.add_argument("--dense-nmax", type=int, default=0)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--ft-epochs", type=int, default=60, help="sparse with beta0 > 0: epochs with frozen quantisers")
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--tail-gamma", type=float, default=0.5)
    p.add_argument("--oe-frac", type=float, default=0.25)
    p.add_argument("--aug", default="flip,overlay")
    p.add_argument("--overlay-p", type=float, default=0.3)
    p.add_argument("--headroom", type=int, default=1, help="integer bits added to the trained activation types")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=MODELS)
    return p.parse_args(argv)


# ───────────────────────────── data (distill_frozen.Batcher) ─────────────────────────────
class Batcher:
    """GPU-resident cosmic train + OE train; yields index batches with a set OE fraction."""

    def __init__(self, batch, oe_frac, seed):
        Xb, yb, _ = dc.load_split("train")
        Xo, yo, _ = dc.load_split("oe_train")
        self.n_bg, self.n_oe = len(Xb), len(Xo)
        self.X = tf.constant(np.concatenate([Xb, Xo]))
        self.y = tf.constant(np.concatenate([yb, yo]))
        self.ymean = float(np.concatenate([yb, yo]).mean())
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


def overlay(x, x2, p):
    """Sum the charge of two images and renormalise; applied per sample with probability p."""
    q = tf.math.expm1(x * F.DMAX) + tf.math.expm1(x2 * F.DMAX)
    xo = tf.clip_by_value(tf.math.log1p(q) / F.DMAX, 0.0, 1.0)
    m = tf.cast(tf.random.uniform([tf.shape(x)[0], 1, 1, 1]) < p, tf.float32)
    return m * xo + (1 - m) * x


def random_flip(x):
    n = tf.shape(x)[0]
    f1 = tf.cast(tf.random.uniform([n, 1, 1, 1]) < 0.5, tf.float32)
    f2 = tf.cast(tf.random.uniform([n, 1, 1, 1]) < 0.5, tf.float32)
    x = f1 * tf.reverse(x, [1]) + (1 - f1) * x
    return f2 * tf.reverse(x, [2]) + (1 - f2) * x


def teacher_target(teacher, x):
    xhat = teacher(x)
    mask = tf.cast(x > 0, tf.float32)
    nz = tf.reduce_sum(mask, axis=[1, 2, 3]) + 1e-8
    s = tf.reduce_sum(mask * tf.square(x - xhat), axis=[1, 2, 3]) / nz
    return tf.math.log1p(s * dc.Y_SCALE)


def front_end_tf(fe):
    """frontend.FrontEnd.to_x(to_v(.)) in TensorFlow, for the augmented training batches."""
    p, top = fe.pool, float(2 ** fe.bits)

    def f(x):
        q = tf.math.expm1(x * F.DMAX)
        if p > 1:
            q = tf.nn.avg_pool2d(q, p, p, "VALID") * float(p * p)
        q = tf.where(q <= max(fe.thr, 1e-6), 0.0, q)
        v = tf.minimum(tf.round(tf.math.log1p(q) / fe.lognorm * top), top - 1.0)
        return v / top

    return f


# ───────────────────────────── bookkeeping ─────────────────────────────
def total_ebops(model):
    try:
        from sparsepixels.utils import _total_ebops
        return float(_total_ebops(model)[0])
    except Exception:
        return float("nan")


def append_row(path, row):
    with open(str(path) + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        rows = list(csv.DictReader(open(path))) if os.path.exists(path) else []
        rows.append({k: (json.dumps(v) if isinstance(v, (list, tuple, dict)) else v) for k, v in row.items()})
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)


def main(argv=None):
    args = get_args(argv)
    keras.utils.set_random_seed(args.seed)
    out = args.out / args.run
    out.mkdir(parents=True, exist_ok=True)
    fe = F.FrontEnd(pool=args.pool, thr=args.thr, bits=args.bits)
    cfg = ModelConfig(kind=args.kind, fe=fe.asdict(), n_max=args.nmax, convs=ints(args.convs), pools=ints(args.pools),
                      fc=args.fc, pool_op=args.pool_op, beta0=args.beta0, w_bits=args.w_bits, a_int=args.a_int,
                      a_frac=args.a_frac, dense_nmax=args.dense_nmax)
    model = build(cfg)
    cfg.save(out / "config.json")
    quant = args.kind == "sparse"
    two_stage = quant and args.beta0 > 0 and args.ft_epochs > 0
    if quant:
        from sparsepixels.utils import set_sparse_ebops_factor
        set_sparse_ebops_factor(model)
    n_weights = int(sum(int(np.prod(w.shape)) for w in model.trainable_weights
                        if w.path.endswith(("kernel", "bias", "sparse_bias", "gamma", "beta"))))
    print(f"[{args.run}] {args.kind} input {fe.shape} n_max {cfg.n_max if quant else cfg.dense_nmax} "
          f"weights={n_weights} count_params={model.count_params()}", flush=True)

    data = Batcher(args.batch, args.oe_frac, args.seed)
    augs = [a for a in args.aug.split(",") if a]
    teacher = tf.saved_model.load(str(TEACHER)) if augs else None
    to_in = front_end_tf(fe)

    def val_set(split):
        X, y, _ = dc.load_split(split)
        return fe(X), y

    val_sets = [val_set("val"), val_set("oe_val")]

    def selection():
        rhos = [float(spearmanr(y, dc.predict(model, x))[0]) for x, y in val_sets]
        return float(np.nanmean(rhos)) if np.isfinite(rhos).any() else -1.0, rhos

    hist = []
    state = {"best": -np.inf, "best_ep": 0, "ep": 0}
    wfile = out / "model.weights.h5"

    def run_stage(name, epochs, lr0, select):
        opt = keras.optimizers.Adam(keras.optimizers.schedules.CosineDecay(lr0, epochs * data.steps, alpha=0.01))
        tv = model.trainable_variables

        @tf.function
        def train_step(idx):
            x = tf.gather(data.X, idx)
            y = tf.gather(data.y, idx)
            if augs:
                if "overlay" in augs:
                    x = overlay(x, tf.random.shuffle(x), args.overlay_p)
                if "flip" in augs:
                    x = random_flip(x)
                y = teacher_target(teacher, x)
            xin = to_in(x)
            w = tf.pow(tf.maximum(y, 1e-3) / data.ymean, args.tail_gamma) if args.tail_gamma else tf.ones_like(y)
            with tf.GradientTape() as tape:
                s = tf.reshape(model(xin, training=True), [-1])
                loss = tf.reduce_sum(w * tf.abs(s - y)) / tf.reduce_sum(w)
                tot = loss + tf.add_n(model.losses) if model.losses else loss
            g = tape.gradient(tot, tv)
            opt.apply_gradients([(a, b) for a, b in zip(g, tv) if a is not None])
            return loss

        if select:       # the state the stage starts from is a candidate too
            sel, _ = selection()
            if sel > state["best"]:
                state.update(best=sel, best_ep=state["ep"])
                model.save_weights(wfile)
        for _ in range(epochs):
            t0 = time.time()
            state["ep"] += 1
            ep = state["ep"]
            losses = [float(train_step(idx)) for idx in data.epoch()]
            sel, rhos = selection()
            imp = select and sel > state["best"]
            if imp:
                state.update(best=sel, best_ep=ep)
                model.save_weights(wfile)
            eb = total_ebops(model) if quant else float("nan")
            hist.append({"epoch": ep, "stage": name, "loss": float(np.mean(losses)), "sel": sel, "rho_val": rhos[0],
                         "rho_oe_val": rhos[1], "ebops": eb, "sec": time.time() - t0})
            if ep % 10 == 0 or ep == 1:
                print(f"{name} ep {ep:4d} loss={np.mean(losses):.4f} rho_val={rhos[0]:.4f} rho_oe={rhos[1]:.4f} "
                      f"ebops={eb:.0f} best={state['best']:.4f}@{state['best_ep']} ({time.time() - t0:.1f}s)", flush=True)
        if not select:
            model.save_weights(wfile)

    t_start = time.time()
    if two_stage:
        from sparsepixels.utils import freeze_quantization
        run_stage("qat", args.epochs, args.lr, select=False)
        print(f"froze {freeze_quantization(model)} quantiser layers", flush=True)
        run_stage("finetune", args.ft_epochs, args.lr * 0.1, select=True)
    else:
        run_stage("train", args.epochs, args.lr, select=True)
    model.load_weights(wfile)

    # HGQ2 sizes the integer bits of the wrapping activation types to the range seen in training; an image with more
    # charge would wrap, in Keras and - differently - in hls4ml.  One more integer bit changes nothing for values
    # that fit.  conv1's input type is the front-end format and cannot overflow.
    if quant and args.headroom:
        grown = [w for w in model.weights if "_iq/" in w.path and w.path.endswith("/i") and "conv1" not in w.path]
        for w in grown:
            w.assign(w + args.headroom)
        print(f"headroom: +{args.headroom} integer bit(s) on {len(grown)} activation quantisers", flush=True)
        model.save_weights(wfile)

    with open(out / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0]))
        w.writeheader()
        w.writerows(hist)

    # ---- eval sets (the paper's cosmic test, BNB and held-out nue)
    n_cut = cfg.n_max if quant else cfg.dense_nmax
    t, s, adc, nact = {}, {}, {}, {}
    for k, split in dc.EVAL_SETS.items():
        X, t[k], adc[k] = dc.load_split(split, mmap=True)
        v = np.concatenate([fe.to_v(X[i:i + 8192]) for i in range(0, len(X), 8192)])
        nact[k] = F.n_active(v)
        s[k] = dc.predict(model, fe.to_x(v))
    np.savez(out / "scores.npz", **{f"{p}_{k}": d[k] for p, d in (("t", t), ("s", s), ("adc", adc), ("nact", nact))
                                    for k in t})
    m = dc.all_metrics(t, s, adc)
    thr_s, thr_t = dc.threshold_at(s["cosmic"], 0.01), dc.threshold_at(t["cosmic"], 0.01)
    for k in t:
        m[f"med_nact_{k}"] = float(np.median(nact[k]))
        cut = nact[k] > n_cut if n_cut else np.zeros(len(nact[k]), bool)
        m[f"frac_cut_{k}"] = float(cut.mean())
        if k != "cosmic":       # efficiency at 1% cosmic acceptance: images above / within the cell budget
            for name, sel in (("cut", cut), ("fit", ~cut)):
                m[f"eff1_{k}_{name}"] = float((s[k][sel] > thr_s).mean()) if sel.any() else float("nan")
                m[f"eff1_{k}_{name}_teacher"] = float((t[k][sel] > thr_t).mean()) if sel.any() else float("nan")
    row = {"run": args.run, **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "run"},
           "n_weights": n_weights, "count_params": int(model.count_params()), "best_epoch": state["best_ep"],
           "best_sel": state["best"], "ebops": total_ebops(model) if quant else float("nan"),
           "minutes": (time.time() - t_start) / 60, **m}
    json.dump(row, open(out / "args.json", "w"), indent=1)
    append_row(args.out / "summary.csv", row)
    keys = ["r_cosmic", "r_bnb", "r_nue", "rho_cosmic", "rho_nue", "eff1_bnb", "eff1_nue", "eff0p1_nue",
            "agree1_nue", "frac_cut_cosmic", "frac_cut_nue", "eff1_nue_cut", "eff1_nue_cut_teacher"]
    print("FINAL " + "  ".join(f"{k}={m[k]:.4f}" for k in keys) + f"  ebops={row['ebops']:.0f}", flush=True)


if __name__ == "__main__":
    main()
