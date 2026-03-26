"""measure_latency_gpu.py

Measure per-sample GPU inference latency for the Teacher and Student models.

Results are reported as mean ± std over N_REPEAT timed runs.
A warm-up phase (WARMUP_RUNS batches) is performed first to allow XLA/cuDNN
kernel compilation and caching to complete.

Usage:
    python measure_latency_gpu.py [--n_samples N] [--batch_size B]

Requirements:
    TensorFlow with CUDA, qkeras  (activate /workspace/venv first)
    /workspace/RAD_FPGA/saved_models/ubOpenV2/teacher_model.keras
    /workspace/RAD_FPGA/saved_models/ubOpenV2/student_model.keras
"""

import os, sys, zipfile, tempfile, argparse, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import tensorflow as tf

sys.path.insert(0, "/exp/dune/data/users/sc5303/RAD/ubOpenV2/notebook")
from models_neutrino import FireflyT_ubV2_64_tight, Firefly_uBV2_64

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MODEL_DIR   = "/exp/dune/data/users/sc5303/RAD/ubOpenV2/data/anomaly_model/student_qkeras"
INPUT_SHAPE = (64, 64, 1)
WARMUP_RUNS = 10   # number of warm-up batches (not timed)
N_REPEAT    = 50   # number of timed runs


def load_weights(model, keras_path):
    """Extract weights from .keras zip and load them."""
    with tempfile.TemporaryDirectory() as tmpdir:
        with zipfile.ZipFile(keras_path, "r") as z:
            z.extractall(tmpdir)
        model.load_weights(os.path.join(tmpdir, "model.weights.h5"))
    return model


def time_model(model, batch_size, n_samples, warmup_runs, n_repeat, name):
    """Run timed inference. Returns (mean_us, std_us) per sample."""
    dummy = np.random.rand(batch_size, *INPUT_SHAPE).astype(np.float32)

    print(f"\n[{name}]  batch_size={batch_size}  n_samples={n_samples}")

    # Warm-up
    print(f"  Warming up ({warmup_runs} batches)...")
    for _ in range(warmup_runs):
        _ = model(dummy, training=False)

    # Time N_REPEAT individual samples (batch_size=1)
    single = np.random.rand(1, *INPUT_SHAPE).astype(np.float32)
    latencies_us = []
    print(f"  Timing {n_repeat} single-sample inferences...")
    for _ in range(n_repeat):
        t0 = time.perf_counter()
        _ = model(single, training=False)
        t1 = time.perf_counter()
        latencies_us.append((t1 - t0) * 1e6)

    mean_us = np.mean(latencies_us)
    std_us  = np.std(latencies_us)
    print(f"  Per-sample latency: {mean_us:.1f} ± {std_us:.1f}  µs")

    # Also measure batch throughput
    n_batches  = n_samples // batch_size
    batch_data = np.random.rand(batch_size, *INPUT_SHAPE).astype(np.float32)
    t0 = time.perf_counter()
    for _ in range(n_batches):
        _ = model(batch_data, training=False)
    t1 = time.perf_counter()
    throughput = (n_batches * batch_size) / (t1 - t0)
    print(f"  Batch throughput (batch={batch_size}): {throughput:.0f} samples/s")

    return mean_us, std_us


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n_samples",  type=int, default=10_000)
    parser.add_argument("--batch_size", type=int, default=512)
    args = parser.parse_args()

    gpus = tf.config.list_physical_devices("GPU")
    print(f"GPUs available: {gpus}")
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    else:
        print("WARNING: No GPU detected, running on CPU.")

    def nonzero_mse(y_true, y_pred):
        mask = tf.cast(y_true > 0, tf.float32)
        nz   = tf.reduce_sum(mask, axis=[1, 2, 3]) + 1e-8
        err  = tf.reduce_sum(mask * tf.square(y_true - y_pred), axis=[1, 2, 3])
        return tf.reduce_mean(err / nz)

    # ── Teacher ───────────────────────────────────────────────────────────
    print("\nBuilding Teacher (FireflyT_ubV2_64_tight)...")
    teacher = FireflyT_ubV2_64_tight(INPUT_SHAPE).get_model()
    teacher.compile(optimizer="adam", loss=nonzero_mse)
    load_weights(teacher, os.path.join(MODEL_DIR, "teacher_model.keras"))
    print(f"  Parameters: {teacher.count_params():,}")

    t_mean, t_std = time_model(teacher, args.batch_size, args.n_samples,
                                WARMUP_RUNS, N_REPEAT, "Teacher (GPU)")

    # ── Student ───────────────────────────────────────────────────────────
    print("\nBuilding Student (Firefly_uBV2_64)...")
    student = Firefly_uBV2_64(INPUT_SHAPE).get_model()
    student.compile(optimizer="adam", loss="mae")
    load_weights(student, os.path.join(MODEL_DIR, "student_model.keras"))
    print(f"  Parameters: {student.count_params():,}")

    s_mean, s_std = time_model(student, args.batch_size, args.n_samples,
                                WARMUP_RUNS, N_REPEAT, "Student (GPU)")

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("Summary (single-sample latency, GPU)")
    print("=" * 55)
    print(f"  Teacher : {t_mean:.1f} ± {t_std:.1f}  µs")
    print(f"  Student : {s_mean:.1f} ± {s_std:.1f}  µs")
    print("=" * 55)
    print("\nNote: single-sample GPU latency is dominated by kernel launch")
    print("overhead. Throughput figures (batch mode) are more meaningful")
    print("for GPU performance comparisons.")


if __name__ == "__main__":
    main()
