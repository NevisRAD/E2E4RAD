"""Bit-accurate hls4ml C emulation of a gen_scale design on the full paper test set
(test_inputs_{bg,bnb,nue}.npy, same order as all_inputs.dat / scores_with_fpga.csv). docker:
  /workspace/venv/bin/python csim_full.py <run> <tag> <rf> <prec>
Writes ROOT/../fpga_builds/<tag>_<rf>_<prec>/tb_data/csim_full.npz (keras, hls)."""
import os, sys, tempfile
import numpy as np
import hls4ml
from gen_scale import ROOT, load, make_config
RS = "/workspace/RAD_FPGA/saved_models/ubOpenV2/rad_scores"
run, tag, rf, prec = sys.argv[1:5]
m = load(run)
out = tempfile.mkdtemp(prefix=f"csimfull_{tag}_", dir="/tmp")
hm = hls4ml.converters.convert_from_keras_model(m, hls_config=make_config(m, rf, prec), backend="VitisAccelerator",
                                                output_dir=out, part="xcu250-figd2104-2L-e", board="alveo-u250", io_type="io_stream")
hm.compile()
yk, yh = [], []
for k in ("bg", "bnb", "nue"):
    X = np.load(f"{RS}/test_inputs_{k}.npy", mmap_mode="r")
    for i in range(0, len(X), 2048):
        xb = np.ascontiguousarray(X[i:i + 2048], dtype="float32")
        yk.append(m.predict(xb, batch_size=512, verbose=0).ravel())
        yh.append(np.asarray(hm.predict(xb)).ravel())
    print(k, "done", flush=True)
yk, yh = np.concatenate(yk), np.concatenate(yh)
dst = f"{ROOT}/../fpga_builds/{tag}_{rf}_{prec}/tb_data"
os.makedirs(dst, exist_ok=True)
np.savez(f"{dst}/csim_full.npz", keras=yk, hls=yh)
print("N", len(yk), "max|hls-keras|", float(np.abs(yh - yk).max()), "mean", float((yh - yk).mean()), "TMPDIR", out)
