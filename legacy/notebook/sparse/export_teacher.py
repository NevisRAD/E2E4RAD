#!/usr/bin/env python
"""Export the frozen teacher as a TensorFlow SavedModel so the Keras 3 trainer (train.py, ``sparsepix`` env) can run
it online on augmented batches.  ``rad`` env (Keras 2 / tf_keras), run from the notebook folder:

  cd code/E2E4RAD/ubOpenV2/notebook
  TF_USE_LEGACY_KERAS=1 CUDA_VISIBLE_DEVICES= $RAD_PY sparse/export_teacher.py

Writes {DISTILL_DIR}/../sparse/teacher_savedmodel and checks it against the cached targets of the val split.
"""
import os
import sys

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import tensorflow as tf

import distill_common as dc

OUT = f"{dc.BASE_DIR}/anomaly_model/sparse/teacher_savedmodel"

teacher = dc.load_teacher()


class Wrapper(tf.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    @tf.function(input_signature=[tf.TensorSpec([None, 64, 64, 1], tf.float32)])
    def __call__(self, x):
        return self.m(x, training=False)


os.makedirs(os.path.dirname(OUT), exist_ok=True)
tf.saved_model.save(Wrapper(teacher), OUT)
loaded = tf.saved_model.load(OUT)
X, y, _ = dc.load_split("val")
xhat = np.concatenate([loaded(tf.constant(X[i:i + 1024])).numpy() for i in range(0, len(X), 1024)])
y2 = dc.to_target(dc.nonzero_mse_np(X, xhat))
print(f"saved {OUT}; val targets vs cache: max |diff| = {np.abs(y2 - y).max():.3e} on {len(y)} images")
