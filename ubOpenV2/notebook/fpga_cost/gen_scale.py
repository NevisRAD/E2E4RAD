"""hls4ml VitisAccelerator project + bit-accurate C emulation for a trained students_scale model
(ScaleCNN layer names: conv1..N, relu0..N-1, pool1..N, gap, gmp, pool_concat, dense1, relu_d1, dense2, outputs).

Runs in the cleopatra docker:
  /workspace/venv/bin/python gen_scale.py <run> <tag> <rf> <prec> [csim|trace|write]
  run : weights at ROOT/weights/<run>/{best_student.h5,config.json}
  rf  : rf1    = RF 1 / Latency everywhere (paper)
        mix8   = conv1 (+relu0) RF 1 Latency, all other kernel/relu layers RF 8 Resource
        mix8c2 = conv1, conv2 (+relu0, relu1) RF 1 Latency, rest RF 8 Resource
        mix8c2r4 = conv1 (+relu0) RF 1 Latency, conv2 (+relu1) RF 4 Resource, rest RF 8 Resource
  prec: paper = legacy/fpga_cost/gen_arch.py paper widths (truncating results) with the 16-bit QDBN weights (fixed<16,7>)
        rnd   = paper widths, AP_RND,AP_SAT on every result type
        wide  = accum fixed<32,14>, +4 fractional bits on every result, AP_RND,AP_SAT
        <p>d2 (paperd2, rndd2, wided2) = same, plus final float Dense(1) weight fixed<16,2> / bias fixed<16,3>
              (14 / 13 fractional bits instead of the paper fixed<16,7> / fixed<16,6>, which truncate every weight)
        widec1d2 = wided2 but conv1 keeps the paper truncating datapath (accum fixed<24,12>, result fixed<24,10>
              without AP_RND/AP_SAT): the rounding/saturating conv1 output raised conv1 pixel II 3 -> 5 at w=1.5
  mode: csim (default) writes, compiles and predicts X_test_1000 + X_nue_300; trace = per-layer diff (Vivado,
        /tmp); write = project only.
Writes designs/<tag>_<rf>_<prec>/ with design_meta.json and csim_*.npz (keras, hls, ref for cosmic and nue).
"""
import json, os, sys, tempfile

os.environ["TF_USE_LEGACY_KERAS"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import students_scale
import hls4ml

ROOT = "/workspace/E2E4RAD/cost_model"


def fx(sign, w, i, rnd):
    t = f"{'ufixed' if sign == 'u' else 'fixed'}<{w},{i}>"
    return f"ap_{t[:-1]},AP_RND,AP_SAT>" if rnd else t


def make_config(m, rf, prec):
    names = [l.name for l in m.layers]
    convs = [n for n in names if n.startswith("conv")]
    nconv = len(convs)
    d2 = prec.endswith("d2")
    prec = prec[:-2] if d2 else prec
    c1t = prec.endswith("c1")
    prec = prec[:-2] if c1t else prec
    wide, rnd = prec == "wide", prec in ("rnd", "wide")
    e = 4 if wide else 0  # extra fractional bits
    cfg = hls4ml.utils.config_from_keras_model(m, granularity="name")
    cfg["Model"].update(Precision="fixed<32,14>" if wide else "fixed<24,12>", ReuseFactor=1, Strategy="Latency",
                        OverflowMode="AP_SAT")
    LN = cfg["LayerName"]
    P = lambda n: LN.setdefault(n, {}).setdefault("Precision", {})
    relu = f"ap_ufixed<{16 + e},6,AP_RND_CONV,AP_SAT>"
    P("inputs_")["result"] = "ufixed<16,1>"
    for i, c in enumerate(convs):
        w, ib = (20, 10) if i == 0 else ((22, 12) if i == nconv - 1 else (24, 14))
        P(c).update(result=fx("s", w + e, ib, rnd), weight="fixed<16,7>", bias="fixed<16,6>")
        P(c + "_linear")["result"] = fx("s", w + e, ib, rnd)
        if wide:
            P(c)["accum"] = "fixed<32,14>"
        if c1t and i == 0:
            P(c).update(result=f"fixed<{w + e},{ib}>", accum="fixed<24,12>")
            P(c + "_linear")["result"] = f"fixed<{w + e},{ib}>"
    for n in names:
        if n.startswith("relu"):
            P(n)["result"] = relu
        if n.startswith("pool") and n != "pool_concat":
            P(n)["result"] = fx("u", 18 + e, 6, rnd)
            if wide:
                P(n)["accum"] = "fixed<32,14>"
    P(f"relu{nconv - 1}")["result"] = f"ap_ufixed<{20 + e},10,AP_RND_CONV,AP_SAT>"
    P("gap")["result"] = fx("u", 18 + e, 6, rnd)
    P("gmp")["result"] = fx("u", 16 + e, 6, rnd)
    P("pool_concat")["result"] = fx("u", 18 + e, 6, rnd)
    if wide:
        P("gap")["accum"] = "fixed<32,14>"
    nd = len([n for n in names if n.startswith("dense")]) - 1
    for j in range(1, nd + 1):  # QDenseBatchnorm(16,6): folded kernel/bias are fixed<16,7>
        P(f"dense{j}").update(result=fx("s", 22 + e, 12, rnd), weight="fixed<16,7>", bias="fixed<16,7>")
        P(f"dense{j}_linear")["result"] = fx("s", 22 + e, 12, rnd)
    last = f"dense{nd + 1}"
    P(last).update(result=fx("s", 22 + e, 10, rnd), weight="fixed<16,2>" if d2 else "fixed<16,7>",
                   bias="fixed<16,3>" if d2 else "fixed<16,6>")
    P(last + "_linear")["result"] = fx("s", 22 + e, 10, rnd)
    P("outputs")["result"] = fx("s", 22 + e, 10, rnd)
    if wide:
        for n in [f"dense{j}" for j in range(1, nd + 2)]:
            P(n)["accum"] = "fixed<32,14>"
    lat = {"rf1": set(names), "mix8": {"conv1", "relu0"}, "mix8c2": {"conv1", "relu0", "conv2", "relu1"},
           "mix8c2r4": {"conv1", "relu0"}}[rf]
    special = {"conv2": 4, "relu1": 4} if rf == "mix8c2r4" else {}
    for l in m.layers:
        if l.name == "inputs_":
            continue
        LN.setdefault(l.name, {})
        r = 1 if l.name in lat else special.get(l.name, 8)
        if rf == "rf1" or hasattr(l, "kernel") or l.name.startswith("relu") or l.name == "outputs":
            LN[l.name]["ReuseFactor"] = r
        if hasattr(l, "kernel"):
            LN[l.name]["Strategy"] = "Latency" if r == 1 else "Resource"
    return cfg


def load(run):
    c = json.load(open(f"{ROOT}/weights/{run}/config.json"))
    cls = c["model"].split(":")[1]
    m = getattr(students_scale, cls)(input_shape=(64, 64, 1), **json.loads(c["model_kwargs"])).get_model()
    m.load_weights(f"{ROOT}/weights/{run}/best_student.h5")
    return m


def stats(yh, yk, ref):
    from scipy.stats import spearmanr
    d = yh - yk
    return dict(n=int(len(yk)), keras_vs_train_maxabs=float(np.abs(yk - ref).max()),
                hls_vs_keras_maxabs=float(np.abs(d).max()), hls_vs_keras_meanabs=float(np.abs(d).mean()),
                mean_bias=float(d.mean()), rel_bias=float(d.mean() / yk.mean()),
                hls_vs_keras_rel_median=float(np.median(np.abs(d) / np.maximum(np.abs(yk), 1e-3))),
                pearson=float(np.corrcoef(yh, yk)[0, 1]), spearman=float(spearmanr(yh, yk).correlation),
                keras_mean=float(yk.mean()), hls_mean=float(yh.mean()))


def main():
    run, tag, rf, prec = sys.argv[1:5]
    mode = sys.argv[5] if len(sys.argv) > 5 else "csim"
    m = load(run)
    mult = int(sum(l.kernel.shape.num_elements() for l in m.layers if hasattr(l, "kernel")))
    cfg = make_config(m, rf, prec)
    name = f"{tag}_{rf}_{prec}"
    if mode == "trace":
        for k in cfg["LayerName"]:
            cfg["LayerName"][k]["Trace"] = True
        out = tempfile.mkdtemp(prefix=f"trace_{name}_", dir="/tmp")
        hm = hls4ml.converters.convert_from_keras_model(m, hls_config=cfg, backend="Vivado", output_dir=out,
                                                        part="xcu250-figd2104-2L-e", io_type="io_stream")
        hm.compile()
        n = 300
        X = np.ascontiguousarray(np.load(f"{ROOT}/data/X_test_1000.npy")[:n].astype("float32"))
        _, th = hm.trace(X)
        from tf_keras.models import Model
        tk = dict(zip([l.name for l in m.layers[1:]], Model(m.input, [l.output for l in m.layers[1:]]).predict(X, verbose=0)))
        print(f"{'layer':14s} {'max|d|':>9s} {'mean|d|':>9s} {'mean(h-k)':>10s} {'mean_k':>9s}")
        for k in th:
            if k in tk:
                a, b = np.asarray(tk[k]).reshape(n, -1), np.asarray(th[k]).reshape(n, -1)
                if a.shape == b.shape:
                    print(f"{k:14s} {np.abs(a - b).max():9.5f} {np.abs(a - b).mean():9.6f} {(b - a).mean():10.6f} {a.mean():9.5f}")
        return
    out = f"{ROOT}/designs/{name}"
    print("PRECISION", json.dumps({k: v.get("Precision") for k, v in cfg["LayerName"].items()}))
    print("RF/STRAT", json.dumps({k: (v.get("ReuseFactor"), v.get("Strategy")) for k, v in cfg["LayerName"].items()}))
    hm = hls4ml.converters.convert_from_keras_model(
        m, hls_config=cfg, backend="VitisAccelerator", output_dir=out, part="xcu250-figd2104-2L-e",
        board="alveo-u250", io_type="io_stream")
    meta = dict(run=run, rf=rf, prec=prec, multipliers=mult, params=int(m.count_params()))
    if mode == "write":
        hm.write()
    else:
        hm.compile()
        res = {}
        arrs = {}
        for s, xf, rfile in (("cosmic", "X_test_1000.npy", f"s_cosmic_{tag}.npy"), ("nue", "X_nue_300.npy", f"s_nue_{tag}.npy")):
            X = np.ascontiguousarray(np.load(f"{ROOT}/data/{xf}").astype("float32"))
            yk = m.predict(X, batch_size=256, verbose=0).ravel()
            yh = np.asarray(hm.predict(X)).ravel()
            ref = np.load(f"{ROOT}/data/{rfile}").ravel()
            arrs.update({f"keras_{s}": yk, f"hls_{s}": yh, f"ref_{s}": ref})
            res[s] = stats(yh, yk, ref)
        res["all"] = stats(np.r_[arrs["hls_cosmic"], arrs["hls_nue"]], np.r_[arrs["keras_cosmic"], arrs["keras_nue"]],
                           np.r_[arrs["ref_cosmic"], arrs["ref_nue"]])
        np.savez(f"{out}/csim_{name}.npz", **arrs)
        meta["csim"] = res
        print("CSIM", json.dumps(res))
    json.dump(meta, open(f"{out}/design_meta.json", "w"), indent=1)
    print("WROTE", out, "mult", mult)


if __name__ == "__main__":
    main()
