#!/usr/bin/env python
"""Checks of the front end (``sparsepix`` env):
1. the TensorFlow front end of train.py equals frontend.FrontEnd (NumPy) on test images;
2. frontend.truncate keeps the same cells as sparsepixels' InputReduce.
  CUDA_VISIBLE_DEVICES= $SPY check_frontend.py
"""
import os
import sys
from pathlib import Path

os.environ["TF_USE_LEGACY_KERAS"] = "0"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))

import numpy as np
import tensorflow as tf
from sparsepixels.layers import InputReduce

import distill_common as dc
import frontend as F
from train import front_end_tf

X = np.concatenate([np.asarray(dc.load_split(s, mmap=True)[0][:2000]) for s in ("test", "nue_eval")])
for pool, thr, nmax in ((1, 0, 128), (2, 0, 64), (4, 0, 32), (8, 0, 16), (1, 500, 128), (2, 200, 64)):
    fe = F.FrontEnd(pool=pool, thr=thr)
    v = fe.to_v(X)
    xt = front_end_tf(fe)(tf.constant(X)).numpy()
    d = np.abs(xt[..., 0] * 2 ** fe.bits - v)
    na = F.n_active(v)
    kept, _ = InputReduce(n=nmax, threshold=0.0, learn_n=False, learn_threshold=False, beta_maskedE=0.0)(fe.to_x(v))
    same = np.array_equal(np.asarray(kept)[..., 0], fe.to_x(F.truncate(v, nmax))[..., 0])
    print(f"pool {pool} thr {thr:3d}: TF vs NumPy cells differing {int((d > 0).sum())} of {d.size} "
          f"(max {d.max():.0f} LSB); above N_max={nmax}: {(na > nmax).mean():.3f}; InputReduce == truncate: {same}")
