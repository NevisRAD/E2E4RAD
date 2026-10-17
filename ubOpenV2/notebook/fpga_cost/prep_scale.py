"""Stage a trained students_scale model for the cost model (manannan, rad env, run from ubOpenV2/notebook):
  TF_USE_LEGACY_KERAS=1 python fpga_cost/prep_scale.py <run_dir> <tag> [n_cosmic] [n_nue]
Builds the model from config.json, loads best_student.h5, checks Keras output against scores.npz,
prints per-layer activation ranges (for choosing hls4ml integer bits) and writes to logs/fpga_cost/stage/:
  X_nue_<n>.npy (first n of X_nue_eval), s_cosmic_<tag>.npy, s_nue_<tag>.npy (training-time scores).
"""
import json, os, sys
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import importlib
import numpy as np

run_dir, tag = sys.argv[1], sys.argv[2]
nc = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
nn = int(sys.argv[4]) if len(sys.argv) > 4 else 300
STAGE = "/nevis/riverside/data/sc5303/RAD/logs/fpga_cost/stage"
CACHE = "/nevis/riverside/data/sc5303/RAD/E2E4RAD/ubOpenV2/data/anomaly_model/distill/_cache"
cfg = json.load(open(f"{run_dir}/config.json"))
mod, cls = cfg["model"].split(":")
kw = json.loads(cfg["model_kwargs"])
m = getattr(importlib.import_module(mod), cls)(input_shape=(64, 64, 1), **kw).get_model()
m.load_weights(f"{run_dir}/best_student.h5")
print("MODEL", cls, kw, "params", m.count_params(), "config n_params", cfg.get("n_params"))
Xc = np.asarray(np.load(f"{CACHE}/X_test.npy", mmap_mode="r")[:nc], dtype="float32")
Xn = np.asarray(np.load(f"{CACHE}/X_nue_eval.npy", mmap_mode="r")[:nn], dtype="float32")
sc = np.load(f"{run_dir}/scores.npz")
yc, yn = m.predict(Xc, verbose=0).ravel(), m.predict(Xn, verbose=0).ravel()
print("keras vs scores.npz max|d| cosmic", float(np.abs(yc - sc["s_cosmic"][:nc]).max()),
      "nue", float(np.abs(yn - sc["s_nue"][:nn]).max()))
np.save(f"{STAGE}/s_cosmic_{tag}.npy", sc["s_cosmic"][:nc])
np.save(f"{STAGE}/s_nue_{tag}.npy", sc["s_nue"][:nn])
if not os.path.exists(f"{STAGE}/X_nue_{nn}.npy"):
    np.save(f"{STAGE}/X_nue_{nn}.npy", Xn)
from tensorflow.keras.models import Model
X = np.concatenate([Xc, Xn])
outs = Model(m.input, [l.output for l in m.layers[1:]]).predict(X, verbose=0)
for l, o in zip(m.layers[1:], outs):
    w = [f"{v.name.split('/')[-1]} max|w|={np.abs(v.numpy()).max():.3f}" for v in l.weights]
    print(f"{l.name:12s} out {str(o.shape[1:]):16s} min {o.min():9.4f} max {o.max():9.4f} p99.9|x| {np.quantile(np.abs(o), 0.999):8.4f}", *w)
print("score range keras", float(yc.min()), float(yc.max()), float(yn.max()))
