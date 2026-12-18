"""Per-layer hls4ml emulation vs Keras for a trained students_arch model (docker; writes a temp project).
  /workspace/venv/bin/python trace_arch.py <run> <Class> [variant] [n_images]
"""
import os, sys, tempfile

os.environ["TF_USE_LEGACY_KERAS"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import hls4ml
import students_arch
from gen_arch import ROOT, make_config, pairwise_concat

run, cls = sys.argv[1], sys.argv[2]
variant = sys.argv[3] if len(sys.argv) > 3 else "paper"
n = int(sys.argv[4]) if len(sys.argv) > 4 else 200
m = getattr(students_arch, cls)().get_model()
m.load_weights(f"{ROOT}/weights/{run}/best_student.h5")
m0 = m
m, extra = pairwise_concat(m)
cfg = make_config(m, variant, extra)
for k in cfg["LayerName"]:
    cfg["LayerName"][k]["Trace"] = True
out = tempfile.mkdtemp(prefix=f"trace_{run}_", dir="/tmp")
hm = hls4ml.converters.convert_from_keras_model(m, hls_config=cfg, backend="Vivado", output_dir=out,
                                                part="xcu250-figd2104-2L-e", io_type="io_stream")
hm.compile()
X = np.ascontiguousarray(np.load(f"{ROOT}/data/X_test_1000.npy")[:n].astype("float32"))
_, th = hm.trace(X)
from tf_keras.models import Model
names = [l.name for l in m0.layers[1:]]  # original graph (node 0); extra pairwise concats are skipped
tk = dict(zip(names, Model(m0.input, [l.get_output_at(0) for l in m0.layers[1:]]).predict(X, verbose=0)))
print(f"{'layer':22s} {'max|d|':>10s} {'mean|d|':>10s} {'mean_k':>10s} {'mean_h':>10s}")
for name in th:
    if name not in tk:
        continue
    a, b = np.asarray(tk[name]).reshape(n, -1), np.asarray(th[name]).reshape(n, -1)
    if a.shape != b.shape:
        print(f"{name:22s} shape mismatch {a.shape} {b.shape}")
        continue
    d = np.abs(a - b)
    print(f"{name:22s} {d.max():10.5f} {d.mean():10.6f} {a.mean():10.5f} {b.mean():10.5f}")
for name in ("occ_gap", "in_gap", "in_gmp"):
    if name in th:
        print(name, "keras[:5]", np.asarray(tk[name]).ravel()[:5], "hls[:5]", np.asarray(th[name]).ravel()[:5])
