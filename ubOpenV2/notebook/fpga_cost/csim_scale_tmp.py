"""C-emulation of a gen_scale config into /tmp (does not touch designs/). docker:
  /workspace/venv/bin/python csim_scale_tmp.py <run> <tag> <rf> <prec>   -> prints CSIM json"""
import json, sys, tempfile
import numpy as np
import hls4ml
from gen_scale import ROOT, load, make_config, stats
run, tag, rf, prec = sys.argv[1:5]
m = load(run)
out = tempfile.mkdtemp(prefix=f"csim_{tag}_{rf}_{prec}_", dir="/tmp")
hm = hls4ml.converters.convert_from_keras_model(m, hls_config=make_config(m, rf, prec), backend="VitisAccelerator",
                                                output_dir=out, part="xcu250-figd2104-2L-e", board="alveo-u250", io_type="io_stream")
hm.compile()
res = {}
for s, xf in (("cosmic", "X_test_1000.npy"), ("nue", "X_nue_300.npy")):
    X = np.ascontiguousarray(np.load(f"{ROOT}/data/{xf}").astype("float32"))
    yk, yh = m.predict(X, batch_size=256, verbose=0).ravel(), np.asarray(hm.predict(X)).ravel()
    res[s] = stats(yh, yk, np.load(f"{ROOT}/data/s_{s}_{tag}.npy").ravel())
print("CSIM", json.dumps(res)); print("TMPDIR", out)
