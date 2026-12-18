"""measure_latency_v2.py

Per-image latency of the Teacher and the Students on manannan, with the protocol of
legacy/documents/measure_latency_gpu.py / measure_latency_csim.py:
  GPU   : TensorFlow, model(x, training=False); batch 1 = mean ± std over 50 calls after
          10 warm-up calls; batch 512 = 1 / throughput over 10,240 images after warm-up.
  C-sim : hls4ml bridge .so (bit-accurate ap_fixed emulation) on one CPU core (taskset),
          mean ± std over 2000 calls after 200 warm-up calls.
Inputs are real cosmic test images (rad_scores/test_inputs_bg.npy), not random numbers.

Run with the `rad` env (TF_USE_LEGACY_KERAS=1):
    CUDA_VISIBLE_DEVICES=1 taskset -c 2 $RAD_PY measure_latency_v2.py [--gpu-only|--csim-only]
Output: E2E4RAD/data/latency_v2.json (+ stdout)
"""
import ctypes, glob, json, os, platform, subprocess, sys, time
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
sys.path.insert(0, "/nevis/riverside/share/sc5303/RAD/code/E2E4RAD/ubOpenV2/notebook")
import numpy as np

D        = "/nevis/riverside/data/sc5303/RAD/E2E4RAD/data"
CSIM_SRC = f"{D}/csim_src"        # firmware + bridge copied from cleopatra, built with build_lib.sh
OUT      = f"{D}/latency_v2.json"
N_B1, WARM_B1 = 50, 10
BATCH, N_BULK = 512, 10_240
N_CSIM, WARM_CSIM = 2000, 200


def gpu_models():
    import distill_common as dc
    from models_neutrino import Firefly_uBV2_64
    import importlib

    def load_run(run):                    # as in score_students_v2.py (which runs on import)
        c = json.load(open(f"{dc.DISTILL_DIR}/{run}/config.json"))
        mod, cls = c["model"].split(":")
        m = getattr(importlib.import_module(mod), cls)(input_shape=dc.INPUT_SHAPE, **json.loads(c["model_kwargs"] or "{}")).get_model()
        m.load_weights(f"{dc.DISTILL_DIR}/{run}/best_student.h5")
        return m
    old = Firefly_uBV2_64(dc.INPUT_SHAPE).get_model()
    old.load_weights(dc.OLD_STUDENT)
    return {"teacher": dc.load_teacher(), "paper": old,
            "qdeep_w1p5": load_run("B_scale_qdeep_w1p5_d16_best_s0"),
            "qdeep_w1": load_run("B_scale_qdeep_w1_d16_best_s0")}


def time_gpu(model, X):
    x1, xb = X[:1], X[:BATCH]
    for _ in range(WARM_B1):
        np.asarray(model(x1, training=False))
    lat = []
    for i in range(N_B1):
        xi = X[i:i + 1]
        t0 = time.perf_counter()
        np.asarray(model(xi, training=False))       # includes copy back to host
        lat.append((time.perf_counter() - t0) * 1e6)
    for _ in range(WARM_B1):
        np.asarray(model(xb, training=False))
    n = N_BULK // BATCH
    t0 = time.perf_counter()
    for i in range(n):
        np.asarray(model(X[(i % (len(X) // BATCH)) * BATCH:][:BATCH], training=False))
    bulk = (time.perf_counter() - t0) * 1e6 / (n * BATCH)
    return {"b1_mean_us": float(np.mean(lat)), "b1_std_us": float(np.std(lat)), "b512_us": float(bulk)}


def time_csim(tag, X):
    so = glob.glob(f"{CSIM_SRC}/{tag}/firmware/myproject-*.so")[0]
    fn = ctypes.CDLL(so).myproject_float
    fn.restype = None
    fn.argtypes = [ctypes.POINTER(ctypes.c_float)] * 2
    out = np.zeros(1, np.float32)
    po = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    Xc = np.ascontiguousarray(X[:N_CSIM + WARM_CSIM].reshape(-1, 4096), dtype=np.float32)
    ptrs = [r.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for r in Xc]
    for p in ptrs[N_CSIM:]:
        fn(p, po)
    lat = []
    for p in ptrs[:N_CSIM]:
        t0 = time.perf_counter()
        fn(p, po)
        lat.append((time.perf_counter() - t0) * 1e6)
    return {"mean_us": float(np.mean(lat)), "std_us": float(np.std(lat)), "median_us": float(np.median(lat)), "so": so}


def main():
    import distill_common as dc
    X = np.ascontiguousarray(np.load(f"{dc.MODEL_DIR}/rad_scores/test_inputs_bg.npy", mmap_mode="r")[:N_BULK], dtype=np.float32)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
    res["host"] = {"node": platform.node(), "cpu": cpu, "affinity": sorted(os.sched_getaffinity(0)),
                   "date": time.strftime("%Y-%m-%d %H:%M")}
    if "--csim-only" not in sys.argv:
        import tensorflow as tf
        for g in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(g, True)
        res["host"]["gpu"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0")]).decode().strip()
        res["host"]["tf"] = tf.__version__
        res["gpu"] = {}
        for k, m in gpu_models().items():
            res["gpu"][k] = time_gpu(m, X) | {"params": int(m.count_params())}
            print(f"GPU {k:11s} {res['gpu'][k]}", flush=True)
    if "--gpu-only" not in sys.argv:
        res["csim"] = {}
        for tag in ("paper", "qdeep_w1", "qdeep_w1p5"):
            res["csim"][tag] = time_csim(tag, X)
            print(f"C-sim {tag:11s} {res['csim'][tag]}", flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
