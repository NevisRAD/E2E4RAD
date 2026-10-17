"""Convert a trained students_arch model with the paper hls4ml config (RF 1, Latency, io_stream,
VitisAccelerator) and compare bit-accurate C++ emulation (hls_model.compile/predict) with Keras.

Runs in the cleopatra docker:
  /workspace/venv/bin/python gen_arch.py <run> <Class> [variant]
  variant: "paper" (default) = paper precisions; "tuned" = wider occupancy / concat types,
           AP_RND_CONV,AP_SAT on the occupancy mask; "rnd" = paper widths with AP_RND,AP_SAT on all results.
Writes designs/<run>_<variant>, plus csim_<run>_<variant>.npz (keras, hls, ref) in the design dir.
"""
import json, os, sys

os.environ["TF_USE_LEGACY_KERAS"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import students_arch
import hls4ml

ROOT = "/workspace/E2E4RAD/cost_model"


def pairwise_concat(m):
    """Rebuild m re-using its layer objects (same weights) with every N>2 Concatenate replaced by a chain of
    2-input Concatenates in the same order (hls4ml 1.2.0.dev: 'Merging more than two tensors is not yet
    supported'). Output is numerically identical in Keras."""
    from tf_keras.layers import Concatenate, Input
    from tf_keras.models import Model
    if not any(l.__class__.__name__ == "Concatenate" and len(l._inbound_nodes[0].inbound_layers) > 2
               for l in m.layers):
        return m, []
    t = {}
    inp = Input(shape=m.input_shape[1:], name=m.layers[0].name)
    t[m.layers[0].name] = inp
    extra = []
    for l in m.layers[1:]:
        ib = l._inbound_nodes[0].inbound_layers
        ib = ib if isinstance(ib, list) else [ib]
        xs = [t[b.name] for b in ib]
        if l.__class__.__name__ == "Concatenate" and len(xs) > 2:
            x = xs[0]
            for k, y in enumerate(xs[1:]):
                nm = l.name if k == len(xs) - 2 else f"{l.name}_{k}"
                if nm != l.name:
                    extra.append(nm)
                x = Concatenate(name=nm)([x, y])
            t[l.name] = x
        else:
            t[l.name] = l(xs if len(xs) > 1 else xs[0])
    return Model(inp, t[m.layers[-1].name], name=m.name + "_pw"), extra


def make_config(m, variant, extra=()):
    cfg = hls4ml.utils.config_from_keras_model(m, granularity="name")
    cfg["Model"].update(Precision="fixed<24,12>", ReuseFactor=1, Strategy="Latency", OverflowMode="AP_SAT")
    LN = cfg["LayerName"]
    names = [l.name for l in m.layers]
    convs = [n for n in names if n.startswith("conv")]
    relu = "ap_ufixed<16,6,AP_RND_CONV,AP_SAT>"
    LN.setdefault("inputs_", {})["Precision"] = {"result": "ufixed<16,1>"}
    for i, c in enumerate(convs):
        res = "fixed<20,10>" if i == 0 else ("fixed<22,12>" if i == len(convs) - 1 else "fixed<24,14>")
        LN.setdefault(c, {})["Precision"] = {"result": res, "weight": "fixed<16,7>", "bias": "fixed<16,6>"}
        LN.setdefault(c + "_linear", {})["Precision"] = {"result": res}
    for n in names:
        if n.startswith("relu_c"):
            LN.setdefault(n, {})["Precision"] = {"result": relu}
        if n.startswith("pool"):
            LN.setdefault(n, {})["Precision"] = {"result": "ufixed<16,6>"}
    last_relu = [n for n in names if n.startswith("relu_c")][-1]
    LN[last_relu]["Precision"]["result"] = "ap_ufixed<20,10,AP_RND_CONV,AP_SAT>"
    LN.setdefault("gap", {})["Precision"] = {"result": "ufixed<18,6>"}
    LN.setdefault("gmp", {})["Precision"] = {"result": "ufixed<16,6>"}
    concat = "ufixed<18,6>"
    if variant == "tuned":
        concat = "ufixed<24,6>"
    for n in ("occ_gap", "in_gap", "in_gmp", "hist_gap"):
        if n in names:
            LN.setdefault(n, {})["Precision"] = {"result": concat if variant == "tuned" else "ufixed<18,6>"}
            if variant == "tuned":
                LN[n]["Precision"]["accum"] = "ufixed<24,13>"
    if "occ_mask" in names and variant == "tuned":
        LN.setdefault("occ_mask", {})["Precision"] = {"result": "ap_ufixed<1,0,AP_RND_CONV,AP_SAT>"}
    for n in ["pool_concat", *extra]:
        if n in names:
            LN.setdefault(n, {})["Precision"] = {"result": concat}
    LN.setdefault("dense1", {})["Precision"] = {"result": "fixed<22,12>", "weight": "fixed<8,2>", "bias": "fixed<12,6>"}
    LN.setdefault("dense1_linear", {})["Precision"] = {"result": "fixed<22,12>"}
    LN.setdefault("relu_d1", {})["Precision"] = {"result": relu}
    LN.setdefault("dense2", {})["Precision"] = {"result": "fixed<22,10>", "weight": "fixed<16,7>", "bias": "fixed<16,6>"}
    LN.setdefault("dense2_linear", {})["Precision"] = {"result": "fixed<22,10>"}
    LN.setdefault("outputs", {})["Precision"] = {"result": "fixed<22,10>"}
    for l in m.layers:
        if l.name == "inputs_":
            continue
        LN.setdefault(l.name, {})
        LN[l.name]["ReuseFactor"] = 1
        if hasattr(l, "kernel"):
            LN[l.name]["Strategy"] = "Latency"
    if variant == "rnd":  # same widths, but round instead of truncate on every result type
        for k, v in LN.items():
            r = v.get("Precision", {}).get("result") if isinstance(v.get("Precision"), dict) else None
            if r and "AP_" not in r and r.count(",") == 1:
                base = r.replace("ap_", "")
                sign = "ufixed" if base.startswith("ufixed") else "fixed"
                w, i = base[base.find("<") + 1:-1].split(",")
                v["Precision"]["result"] = f"ap_{sign}<{w},{i},AP_RND,AP_SAT>"
    return cfg


def main():
    run, cls = sys.argv[1], sys.argv[2]
    variant = sys.argv[3] if len(sys.argv) > 3 else "paper"
    m = getattr(students_arch, cls)().get_model()
    m.load_weights(f"{ROOT}/weights/{run}/best_student.h5")
    mult = students_arch.multipliers(m)
    out = f"{ROOT}/designs/{run}_{variant}"
    m0 = m
    m, extra = pairwise_concat(m)
    if extra:
        Xc = np.load(f"{ROOT}/data/X_test_1000.npy")[:64].astype("float32")
        print("PAIRWISE_CONCAT", extra, "max|diff| vs original",
              float(np.abs(m.predict(Xc, verbose=0) - m0.predict(Xc, verbose=0)).max()))
    cfg = make_config(m, variant, extra)
    print(json.dumps({k: v.get("Precision") for k, v in cfg["LayerName"].items()}, indent=0)[:4000])
    hm = hls4ml.converters.convert_from_keras_model(
        m, hls_config=cfg, backend="VitisAccelerator", output_dir=out, part="xcu250-figd2104-2L-e",
        board="alveo-u250", io_type="io_stream")
    hm.compile()
    X = np.load(f"{ROOT}/data/X_test_1000.npy").astype("float32")
    yk = m.predict(X, batch_size=256, verbose=0).ravel()
    yh = np.asarray(hm.predict(np.ascontiguousarray(X))).ravel()
    ref = np.load(f"{ROOT}/data/s_cosmic_{run}.npy").ravel()
    np.savez(f"{out}/csim_{run}_{variant}.npz", keras=yk, hls=yh, ref=ref)
    d = yh - yk
    from scipy.stats import spearmanr
    res = dict(run=run, variant=variant, mult=mult, params=int(m.count_params()),
               keras_vs_train_maxabs=float(np.abs(yk - ref).max()),
               hls_vs_keras_maxabs=float(np.abs(d).max()), hls_vs_keras_meanabs=float(np.abs(d).mean()),
               hls_vs_keras_rel_median=float(np.median(np.abs(d) / np.maximum(np.abs(yk), 1e-3))),
               pearson=float(np.corrcoef(yh, yk)[0, 1]), spearman=float(spearmanr(yh, yk).correlation),
               frac_within_1pct=float(np.mean(np.abs(d) <= 0.01 * np.abs(yk) + 2 ** -10)),
               keras_mean=float(yk.mean()), hls_mean=float(yh.mean()))
    json.dump(dict(multipliers=mult, params=res["params"], csim=res), open(f"{out}/design_meta.json", "w"), indent=1)
    print("CSIM", json.dumps(res))


if __name__ == "__main__":
    main()
