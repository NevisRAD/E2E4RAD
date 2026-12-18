"""Cost of the deployed dense student on a pooled input: the same hls4ml project as fpga_cost/gen_scale.py
(io_stream, VitisAccelerator, same reuse factors and precisions), with the input shape as a parameter.

QDeep is convolutional with global pooling, so the Student-S weights load at any input size.  The scores mean
nothing at another size (the student was trained on 64x64); only the C-synthesis cost is used.  Runs in the
cleopatra docker, next to the dense cost-model code:

  /workspace/venv/bin/python gen_dense_pooled.py <run> <tag> <rf> <prec> <size>
  -> /workspace/E2E4RAD/cost_model/designs/<tag>_in<size>_<rf>_<prec>/
C synthesis: code/run_hls.sh <name>; numbers: python3 code/parse.py <name>
"""
import json
import os
import sys

os.environ["TF_USE_LEGACY_KERAS"] = "1"
sys.path.insert(0, "/workspace/E2E4RAD/cost_model/code")
import gen_scale as G  # noqa: E402
import hls4ml  # noqa: E402
import students_scale  # noqa: E402

run, tag, rf, prec, size = sys.argv[1:6]
size = int(size)
c = json.load(open(f"{G.ROOT}/weights/{run}/config.json"))
m = getattr(students_scale, c["model"].split(":")[1])(input_shape=(size, size, 1),
                                                      **json.loads(c["model_kwargs"])).get_model()
m.load_weights(f"{G.ROOT}/weights/{run}/best_student.h5")
cfg = G.make_config(m, rf, prec)
name = f"{tag}_in{size}_{rf}_{prec}"
out = f"{G.ROOT}/designs/{name}"
hm = hls4ml.converters.convert_from_keras_model(m, hls_config=cfg, backend="VitisAccelerator", output_dir=out,
                                                part="xcu250-figd2104-2L-e", board="alveo-u250", io_type="io_stream")
hm.write()
mult = int(sum(l.kernel.shape.num_elements() for l in m.layers if hasattr(l, "kernel")))
json.dump(dict(run=run, rf=rf, prec=prec, input=size, multipliers=mult, params=int(m.count_params())),
          open(f"{out}/design_meta.json", "w"), indent=1)
print("WROTE", out)
