"""measure_power_v2.py

Power on manannan while the models run, compared with an idle baseline (protocol of legacy/documents/measure_power.py):
  GPU : board power from nvidia-smi (power.draw, polled every 0.1 s) during sustained batch-512
        TensorFlow inference (~20 s per model) and during 10 s idle.
  CPU : socket power from the AMD HSMP hwmon sensors (power1_input of both sockets, polled every
        0.2 s; RAPL energy counters are root-only here) during ~20 s of single-core C-sim calls,
        and during 10 s idle.
The FPGA board power is measured on cleopatra with fpga_builds/profile_card.sh.

Run with the `rad` env:  CUDA_VISIBLE_DEVICES=1 taskset -c 2 $RAD_PY measure_power_v2.py
Output: power entries added to E2E4RAD/data/latency_v2.json
"""
import ctypes, glob, json, os, subprocess, sys, threading, time
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from measure_latency_v2 import CSIM_SRC, OUT, gpu_models

GPU_IDX = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
HSMP = [h for h in glob.glob("/sys/class/hwmon/hwmon*") if open(f"{h}/name").read().strip() == "amd_hsmp_hwmon"]
IDLE_S, RUN_S = 10, 20


def gpu_w():
    return float(subprocess.check_output(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits", "-i", GPU_IDX]))


def cpu_w():
    return sum(int(open(f"{h}/power1_input").read()) for h in HSMP) / 1e6


class Poll(threading.Thread):
    def __init__(self, f, dt):
        super().__init__(daemon=True)
        self.f, self.dt, self.v, self.stop = f, dt, [], threading.Event()

    def run(self):
        while not self.stop.is_set():
            self.v.append(self.f())
            self.stop.wait(self.dt)

    def result(self):
        self.stop.set(); self.join()
        return {"mean_w": float(np.mean(self.v)), "std_w": float(np.std(self.v)), "n": len(self.v)}


def measure(f, dt, work=None):
    p = Poll(f, dt); p.start()
    t0 = time.time()
    while time.time() - t0 < (RUN_S if work else IDLE_S):
        work() if work else time.sleep(0.1)
    return p.result()


def main():
    import distill_common as dc
    X = np.ascontiguousarray(np.load(f"{dc.MODEL_DIR}/rad_scores/test_inputs_bg.npy", mmap_mode="r")[:2048], dtype=np.float32)
    res = json.load(open(OUT))
    pw = res.setdefault("power", {})
    pw["cpu_idle"] = measure(cpu_w, 0.2)
    print("CPU idle", pw["cpu_idle"], flush=True)
    out = np.zeros(1, np.float32)
    po = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    ptrs = [r.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for r in X.reshape(-1, 4096)]
    for tag in ("paper", "qdeep_w1", "qdeep_w1p5"):
        fn = ctypes.CDLL(glob.glob(f"{CSIM_SRC}/{tag}/firmware/myproject-*.so")[0]).myproject_float
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_float)] * 2
        pw[f"cpu_csim_{tag}"] = measure(cpu_w, 0.2, lambda: [fn(p, po) for p in ptrs[:16]])
        print(f"CPU C-sim {tag}", pw[f"cpu_csim_{tag}"], flush=True)

    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    models = gpu_models()
    time.sleep(5)
    pw["gpu_idle"] = measure(gpu_w, 0.1)
    print("GPU idle", pw["gpu_idle"], flush=True)
    xb = X[:512]
    for k, m in models.items():
        for _ in range(10):
            np.asarray(m(xb, training=False))
        pw[f"gpu_{k}"] = measure(gpu_w, 0.1, lambda: np.asarray(m(xb, training=False)))
        print(f"GPU {k}", pw[f"gpu_{k}"], flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
