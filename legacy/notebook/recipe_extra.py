"""
M6: float pre-training -> post-training quantisation (PTQ) -> QAT fine-tune, at FIXED
architecture (models_neutrino:Firefly_uBV2_64).

The float twin has the same topology and layer names (conv1..3 plain Conv2D without bias,
ReLU, GAP+GMP, Dense(16)+BatchNormalization, ReLU, Dense(1)+ReLU). Its weights map 1:1
onto the QKeras model: QConv2D kernels, QDenseBatchnorm kernel/bias + BN gamma/beta/
moving_mean/moving_variance, dense2 kernel/bias.

Three summary.csv rows per call (all with the same flags):
  <run>_float  float twin (no quantisation at all)
  <run>_ptq    float weights loaded into the QKeras model, no fine-tune
  <run>        after QAT fine-tune (--qat-epochs at --qat-lr, cosine)

All distill_frozen flags (loss shaping, rank, oe-frac, aug) apply to both phases.

  CUDA_VISIBLE_DEVICES=1 python recipe_extra.py --run A_recipe_m6 --float-epochs 300 --qat-epochs 100 --qat-lr 1e-4
"""

import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, Model

import distill_common as dc
import distill_frozen as dfz


def float_twin(input_shape=dc.INPUT_SHAPE):
    inp = layers.Input(shape=input_shape, name="inputs_")
    x = layers.Conv2D(4, 4, strides=4, padding="same", use_bias=False, name="conv1")(inp)
    x = layers.ReLU(name="relu0")(x)
    x = layers.Conv2D(4, 4, strides=2, padding="same", use_bias=False, name="conv2")(x)
    x = layers.ReLU(name="relu1")(x)
    x = layers.Conv2D(8, 3, strides=1, padding="same", use_bias=False, name="conv3")(x)
    x = layers.ReLU(name="relu2")(x)
    x = layers.Concatenate(name="pool_concat")([layers.GlobalAveragePooling2D(name="gap")(x),
                                                layers.GlobalMaxPooling2D(name="gmp")(x)])
    x = layers.Dense(16, kernel_initializer="he_normal", name="dense1")(x)
    x = layers.BatchNormalization(momentum=0.99, epsilon=0.001, name="dense1_bn")(x)
    x = layers.ReLU(name="relu3")(x)
    x = layers.Dense(1, name="dense2")(x)
    return Model(inp, layers.Activation("relu", name="outputs")(x), name="Firefly_uBV2_64_float")


def transfer_float_to_q(fm, qm):
    for n in ("conv1", "conv2", "conv3", "dense2"):
        qm.get_layer(n).set_weights(fm.get_layer(n).get_weights())
    d, bn = fm.get_layer("dense1"), fm.get_layer("dense1_bn")
    qd = qm.get_layer("dense1")
    k, b = d.get_weights()
    qd.kernel.assign(k)
    qd.bias.assign(b)
    g, be, mm, mv = bn.get_weights()
    qbn = qd.batchnorm
    qbn.gamma.assign(g); qbn.beta.assign(be)
    qbn.moving_mean.assign(mm); qbn.moving_variance.assign(mv)


def train(model, args, epochs, lr0, out_dir, tag, data, teacher, val_sets, init_eval=False):
    """Same loop as distill_frozen.main, model-agnostic. Saves best weights to out_dir/best_<tag>.h5."""
    augs = [a for a in args.aug.split(",") if a]
    ymean = float(data.y_np.mean())
    w_tab = tf.constant(dfz.density_weights(data.y_np, args.invdens)) if args.invdens else None
    total = max(epochs * data.steps, 1)
    lr = (tf.keras.optimizers.schedules.CosineDecay(lr0, total, alpha=0.01)
          if args.sched == "cosine" else lr0)
    opt = (tf.keras.optimizers.AdamW(lr, weight_decay=args.wd) if args.wd
           else tf.keras.optimizers.Adam(lr))

    @tf.function
    def train_step(idx):
        x = tf.gather(data.X, idx)
        y = tf.gather(data.y, idx)
        if augs:
            if "overlay" in augs:
                x = dfz.overlay(x, tf.random.shuffle(x), args.overlay_p)
            if "flip" in augs:
                x = dfz.random_flip(x)
            y = dfz.teacher_target_tf(teacher, x)
        w = dfz.tail_weight(y, args.tail_gamma, ymean)
        if w_tab is not None and not augs:
            w = w * tf.gather(w_tab, idx)
        with tf.GradientTape() as tape:
            s = tf.reshape(model(x, training=True), [-1])
            loss = tf.reduce_sum(w * dfz.per_sample_loss(args.loss, y, s, args.huber_delta)) / tf.reduce_sum(w)
            if args.rank_w:
                loss += args.rank_w * dfz.rank_loss(y, s, args.rank_tau)
            loss_tot = loss + tf.add_n(model.losses) if model.losses else loss
        g = tape.gradient(loss_tot, model.trainable_variables)
        opt.apply_gradients(zip(g, model.trainable_variables))
        return loss

    ckpt = f"{out_dir}/best_{tag}.h5"
    best, best_ep, wait, hist = -np.inf, 0, 0, []
    if init_eval:
        best, rhos = dfz.selection_metric(model, val_sets)
        model.save_weights(ckpt)
        print(f"[{tag}] ep    0 rho_val={rhos[0]:.4f} rho_oe={rhos[1]:.4f} (start)", flush=True)
    for ep in range(1, epochs + 1):
        t0 = time.time()
        losses = [float(train_step(idx)) for idx in data.epoch()]
        sel, rhos = dfz.selection_metric(model, val_sets)
        imp = sel > best
        if imp:
            best, best_ep, wait = sel, ep, 0
            model.save_weights(ckpt)
        else:
            wait += 1
        hist.append({"epoch": ep, "loss": np.mean(losses), "sel": sel, "rho_val": rhos[0],
                     "rho_oe_val": rhos[1], "sec": time.time() - t0})
        if ep % 10 == 0 or imp:
            print(f"[{tag}] ep {ep:4d} loss={np.mean(losses):.4f} rho_val={rhos[0]:.4f} rho_oe={rhos[1]:.4f} "
                  f"{'*' if imp else wait} ({time.time() - t0:.1f}s)", flush=True)
        if wait >= args.patience:
            print(f"[{tag}] early stop", flush=True)
            break
    pd.DataFrame(hist).to_csv(f"{out_dir}/history_{tag}.csv", index=False)
    model.load_weights(ckpt)
    return best, best_ep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--float-epochs", type=int, default=300)
    p.add_argument("--qat-epochs", type=int, default=100)
    p.add_argument("--qat-lr", type=float, default=1e-4)
    p.add_argument("--qat-patience", type=int, default=50)
    extra, rest = p.parse_known_args()
    args = dfz.get_args(rest)
    tf.keras.utils.set_random_seed(args.seed)

    data = dfz.Batcher(args.batch, args.oe_frac, args.seed)
    teacher = dc.load_teacher() if args.aug else None
    Xv, yv, _ = dc.load_split("val")
    Xov, yov, _ = dc.load_split("oe_val")
    val_sets = [(Xv, yv), (Xov, yov)]
    base = {**vars(args), **vars(extra), "recipe": "M6"}

    # 1) float pre-training
    d_f = f"{args.out}/{args.run}_float"
    os.makedirs(d_f, exist_ok=True)
    fm = float_twin()
    print(f"[{args.run}] float twin params={fm.count_params()}", flush=True)
    b, e = train(fm, args, extra.float_epochs, args.lr, d_f, "float", data, teacher, val_sets)
    cfg = {**base, "run": args.run + "_float", "n_params": int(fm.count_params()), "best_epoch": e, "best_sel": b}
    json.dump(cfg, open(f"{d_f}/config.json", "w"), indent=1)
    print("float:", end=" ")
    dfz.finish_run(fm, cfg, d_f)

    # 2) PTQ: load into QKeras model
    qm = dfz.build_model(args.model, json.loads(args.model_kwargs))
    qm(tf.zeros([2, *dc.INPUT_SHAPE]), training=False)
    transfer_float_to_q(fm, qm)
    d_p = f"{args.out}/{args.run}_ptq"
    os.makedirs(d_p, exist_ok=True)
    sel_p, _ = dfz.selection_metric(qm, val_sets)
    cfg = {**base, "run": args.run + "_ptq", "n_params": int(qm.count_params()), "best_epoch": 0, "best_sel": sel_p}
    qm.save_weights(f"{d_p}/best_student.h5")
    json.dump(cfg, open(f"{d_p}/config.json", "w"), indent=1)
    print("ptq:", end=" ")
    dfz.finish_run(qm, cfg, d_p)

    # 3) QAT fine-tune
    d_q = f"{args.out}/{args.run}"
    os.makedirs(d_q, exist_ok=True)
    args.patience = extra.qat_patience
    b, e = train(qm, args, extra.qat_epochs, extra.qat_lr, d_q, "student", data, teacher, val_sets, init_eval=True)
    cfg = {**base, "n_params": int(qm.count_params()), "best_epoch": e, "best_sel": b}
    json.dump(cfg, open(f"{d_q}/config.json", "w"), indent=1)
    print("qat:", end=" ")
    dfz.finish_run(qm, cfg, d_q)


if __name__ == "__main__":
    main()
