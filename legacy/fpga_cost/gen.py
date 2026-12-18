"""Generate an hls4ml VitisAccelerator project (paper E2E4RAD config) for a Firefly-like student.

Runs in the cleopatra docker (hls4ml 1.2.0.dev firefly branch, TF 2.21 + tf_keras, QKeras 0.9):
  /workspace/venv/bin/python gen.py specs/<name>.json
Spec keys (defaults = paper Firefly_uBV2_64):
  name, filters [4,4,8], kernels [4,4,3], strides [4,2,1], pools [1,1,1], pool_type avg|max, dense [16]
  conv_q [16,6]   QKeras quantized_bits(bits, integer) for conv kernels  (hls type fixed<bits, integer+1>)
  dense1_q [8,1]  QKeras quantized_bits(bits, integer, 1) for QDenseBatchnorm kernel
  dense2_w "fixed<16,7>"  weight precision of the final float Dense(1)
  rf 1 or {layer: rf, "default": rf}, strategy Latency|Resource or {layer: strat, "default": strat},
  weights trained|random, seed
Writes the project to <outroot>/<name> (no csim compile, no build).
"""
import json, os, sys, zipfile, tempfile

os.environ["TF_USE_LEGACY_KERAS"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import tf_keras as keras
from tf_keras.layers import (Activation, AveragePooling2D, Concatenate, Dense, GlobalAveragePooling2D,
                             GlobalMaxPooling2D, Input, MaxPooling2D)
from tf_keras.models import Model
from qkeras import QActivation, QConv2D, quantized_bits
from QDenseBatchnorm import QDenseBatchnorm
import hls4ml

TRAINED = "/workspace/E2E4RAD/cost_model/weights/student_model.keras"
OUTROOT = "/workspace/E2E4RAD/cost_model/designs"


def build(s):
    cb, ci = s["conv_q"]
    db, di = s["dense1_q"]
    Pool = AveragePooling2D if s["pool_type"] == "avg" else MaxPooling2D
    inp = Input(shape=(64, 64, 1), name="inputs_")
    x = inp
    for i, (f, k, st, p) in enumerate(zip(s["filters"], s["kernels"], s["strides"], s["pools"])):
        x = QConv2D(f, (k, k), strides=st, padding="same", use_bias=False,
                    kernel_quantizer=quantized_bits(cb, ci, alpha=1.0), name=f"conv{i + 1}")(x)
        x = QActivation("quantized_relu(16, 6)", name=f"relu{i}")(x)
        if p > 1:
            x = Pool((p, p), name=f"pool{i + 1}")(x)
    gap = GlobalAveragePooling2D(name="gap")(x)
    gmp = GlobalMaxPooling2D(name="gmp")(x)
    x = Concatenate(name="pool_concat")([gap, gmp])
    nconv = len(s["filters"])
    names_d = []
    for j, u in enumerate(s["dense"]):
        x = QDenseBatchnorm(u, kernel_quantizer=quantized_bits(db, di, 1, alpha=1.0),
                            bias_quantizer=quantized_bits(8, 3, 1, alpha=1.0), name=f"dense{j + 1}")(x)
        x = QActivation("quantized_relu(16, 6)", name=f"relu{nconv + j}")(x)
    x = Dense(1, use_bias=True, name=f"dense{len(s['dense']) + 1}")(x)
    out = Activation("relu", name="outputs")(x)
    return Model(inp, out, name=s["name"])


def set_weights(m, s):
    if s["weights"] == "trained":
        with tempfile.TemporaryDirectory() as d:
            zipfile.ZipFile(TRAINED).extractall(d)
            m.load_weights(os.path.join(d, "model.weights.h5"))
        return
    rng = np.random.default_rng(s.get("seed", 1))
    for l in m.layers:
        if not hasattr(l, "kernel"):
            continue
        q = None
        if l.name.startswith("conv"):
            q = s["conv_q"]
        elif isinstance(l, QDenseBatchnorm):
            q = s["dense1_q"]
        new = []
        for w in l.get_weights():
            new.append(w)
        k = l.kernel.numpy()
        fan_in = int(np.prod(k.shape[:-1]))
        w = rng.normal(0, np.sqrt(2.0 / fan_in), size=k.shape).astype("float32")
        if q is not None:
            lsb = 2.0 ** -(q[0] - 1 - q[1])
            w = np.sign(w) * np.maximum(np.abs(w), lsb)  # never quantize to zero (zeros are optimized away)
        else:
            w = np.sign(w) * np.maximum(np.abs(w), 2.0 ** -9)
        wl = l.get_weights()
        wl[0] = w
        if isinstance(l, QDenseBatchnorm):
            # gamma/beta/mean/var: keep BN near-identity but non-trivial
            names = [v.name for v in l.weights]
            for i, n in enumerate(names):
                if "gamma" in n:
                    wl[i] = rng.uniform(0.5, 2.0, wl[i].shape).astype("float32")
                elif "beta" in n:
                    wl[i] = rng.normal(0, 0.5, wl[i].shape).astype("float32")
                elif "moving_mean" in n:
                    wl[i] = rng.normal(0, 1.0, wl[i].shape).astype("float32")
                elif "moving_variance" in n:
                    wl[i] = rng.uniform(0.5, 1.5, wl[i].shape).astype("float32")
        l.set_weights(wl)


def make_config(m, s):
    nconv = len(s["filters"])
    cb, ci = s["conv_q"]
    db, di = s["dense1_q"]
    conv_w = f"fixed<{cb},{ci + 1}>"
    d1_w = f"fixed<{db},{di + 1}>"
    config = hls4ml.utils.config_from_keras_model(m, granularity="name")
    config["Model"]["Precision"] = "fixed<24,12>"
    config["Model"]["ReuseFactor"] = 1
    strat = s["strategy"]
    config["Model"]["Strategy"] = strat.get("default", "Latency") if isinstance(strat, dict) else strat
    config["Model"]["OverflowMode"] = "AP_SAT"
    # paper per-layer result precisions (conv accumulators 20/24/22 bits)
    conv_res = ["fixed<20,10>", "fixed<24,14>", "fixed<22,12>"] + ["fixed<22,12>"] * 8
    prec = {"inputs_": "ufixed<16,1>", "gap": "ufixed<18,6>", "gmp": "ufixed<16,6>", "pool_concat": "ufixed<18,6>"}
    for i in range(nconv):
        prec[f"conv{i + 1}"] = conv_res[i]
        prec[f"conv{i + 1}_linear"] = conv_res[i]
        prec[f"pool{i + 1}"] = "ufixed<18,6>" if s["pool_type"] == "avg" else "ufixed<16,6>"
    nd = len(s["dense"])
    for j in range(nd):
        prec[f"dense{j + 1}"] = "fixed<22,12>"
        prec[f"dense{j + 1}_linear"] = "fixed<22,12>"
    prec[f"dense{nd + 1}"] = "fixed<22,10>"
    prec[f"dense{nd + 1}_linear"] = "fixed<22,10>"
    prec["outputs"] = "fixed<22,10>"
    LN = config["LayerName"]
    for layer, p in prec.items():
        if layer not in [l.name for l in m.layers] and not layer.endswith("_linear"):
            continue
        LN.setdefault(layer, {})
        if layer.startswith("conv") and not layer.endswith("_linear"):
            LN[layer]["Precision"] = {"result": p, "weight": conv_w, "bias": "fixed<16,6>"}
        elif layer == f"dense{nd + 1}":
            LN[layer]["Precision"] = {"result": p, "weight": s["dense2_w"], "bias": "fixed<16,6>"}
        elif layer.startswith("dense") and not layer.endswith("_linear"):
            LN[layer]["Precision"] = {"result": p, "weight": d1_w, "bias": "fixed<12,6>"}
        else:
            LN[layer]["Precision"] = {"result": p}
    for i in range(nconv + nd):
        LN.setdefault(f"relu{i}", {}).setdefault("Precision", {})
        LN[f"relu{i}"]["Precision"]["result"] = "ap_ufixed<16,6,AP_RND_CONV,AP_SAT>"
    LN[f"relu{nconv + nd - 1}"]["Precision"]["result"] = "ap_ufixed<20,10,AP_RND_CONV,AP_SAT>"
    rf = s["rf"]
    for l in m.layers:
        if l.name == "inputs_":
            continue
        LN.setdefault(l.name, {})
        r = rf.get(l.name, rf.get("default", 1)) if isinstance(rf, dict) else rf
        if hasattr(l, "kernel") or l.name.startswith("relu") or l.name == "outputs":
            LN[l.name]["ReuseFactor"] = r
        if hasattr(l, "kernel"):
            LN[l.name]["Strategy"] = (strat.get(l.name, strat.get("default", "Latency"))
                                      if isinstance(strat, dict) else strat)
    return config


DEFAULT = dict(filters=[4, 4, 8], kernels=[4, 4, 3], strides=[4, 2, 1], pools=[1, 1, 1], pool_type="avg",
               dense=[16], conv_q=[16, 6], dense1_q=[8, 1], dense2_w="fixed<16,7>", rf=1, strategy="Latency",
               weights="random", seed=1)


def main():
    s = dict(DEFAULT)
    s.update(json.load(open(sys.argv[1])))
    out = os.path.join(sys.argv[2] if len(sys.argv) > 2 else OUTROOT, s["name"])
    m = build(s)
    set_weights(m, s)
    mult = int(sum(l.kernel.shape.num_elements() for l in m.layers if hasattr(l, "kernel")))
    params = int(m.count_params())
    trainable = int(sum(v.shape.num_elements() for v in m.trainable_weights))
    shapes = {l.name: list(l.output_shape[1:]) for l in m.layers if hasattr(l, "kernel")}
    cfg = make_config(m, s)
    hm = hls4ml.converters.convert_from_keras_model(
        m, hls_config=cfg, backend="VitisAccelerator", output_dir=out, part="xcu250-figd2104-2L-e",
        board="alveo-u250", io_type="io_stream")
    hm.write()
    meta = dict(spec=s, multipliers=mult, params=params, trainable=trainable, kernel_out_shapes=shapes,
                kernels={l.name: list(l.kernel.shape) for l in m.layers if hasattr(l, "kernel")})
    json.dump(meta, open(os.path.join(out, "design_meta.json"), "w"), indent=1)
    print("WROTE", out, "mult", mult, "params", params)


if __name__ == "__main__":
    main()
