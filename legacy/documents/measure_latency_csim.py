"""measure_latency_csim.py

Measure per-sample CPU inference latency using the precompiled HLS C-simulation
shared library (myproject_bridge .so).

The .so file exposes a `myproject_float(float *in, float *out)` function that
runs a single inference of the hls4ml-generated student network on CPU, with the
same fixed-point arithmetic as synthesised on the FPGA (via ap_fixed emulation).

Usage:
    python measure_latency_csim.py [--so PATH] [--n_repeat N]

Inputs:
    /workspace/RAD_FPGA/saved_models/hls/ubOpenV2_firefly/firmware/myproject-*.so
        (the script auto-selects the most recently modified .so)

Outputs:
    Prints per-sample latency statistics to stdout.
"""

import argparse
import ctypes
import glob
import os
import time

import numpy as np

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
FIRMWARE_DIR = "/workspace/RAD_FPGA/saved_models/hls/ubOpenV2_firefly/firmware"
INPUT_SIZE   = 64 * 64 * 1  # = 4096
OUTPUT_SIZE  = 1
WARMUP       = 200           # un-timed warm-up calls
N_REPEAT     = 2000          # timed calls


def find_so(so_dir):
    candidates = sorted(glob.glob(os.path.join(so_dir, "myproject-*.so")),
                         key=os.path.getmtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(
            f"No myproject-*.so found in {so_dir}. "
            "Build the HLS bridge first with hls4ml or the firmware Makefile."
        )
    return candidates[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--so",       default=None,
                        help="Path to myproject bridge .so (auto-detected if omitted)")
    parser.add_argument("--n_repeat", type=int, default=N_REPEAT,
                        help=f"Number of timed single-sample calls (default {N_REPEAT})")
    parser.add_argument("--warmup",   type=int, default=WARMUP,
                        help=f"Un-timed warm-up calls (default {WARMUP})")
    args = parser.parse_args()

    so_path = args.so or find_so(FIRMWARE_DIR)
    print(f"Loading: {so_path}")

    lib = ctypes.CDLL(so_path)

    # void myproject_float(float *inputs_, float *layer19_out)
    fn = lib.myproject_float
    fn.restype  = None
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_float),   # inputs_
        ctypes.POINTER(ctypes.c_float),   # output
    ]

    # Allocate fixed input/output buffers (reused across calls)
    rng = np.random.default_rng(42)
    in_np  = rng.uniform(0.0, 1.0, INPUT_SIZE).astype(np.float32)
    out_np = np.zeros(OUTPUT_SIZE, dtype=np.float32)

    in_ptr  = in_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    out_ptr = out_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    # Warm-up
    print(f"Warming up ({args.warmup} calls)...")
    for _ in range(args.warmup):
        fn(in_ptr, out_ptr)
    print(f"  Warm-up output: {out_np[0]:.6f}")

    # Timed loop — vary the input each call to avoid caching effects
    print(f"Timing {args.n_repeat} calls...")
    latencies_us = []
    for i in range(args.n_repeat):
        # Small perturbation so each call uses a distinct input
        in_np[:] = rng.uniform(0.0, 1.0, INPUT_SIZE).astype(np.float32)
        t0 = time.perf_counter()
        fn(in_ptr, out_ptr)
        t1 = time.perf_counter()
        latencies_us.append((t1 - t0) * 1e6)

    latencies_us = np.array(latencies_us)
    mean_us  = np.mean(latencies_us)
    std_us   = np.std(latencies_us)
    p50_us   = np.percentile(latencies_us, 50)
    p95_us   = np.percentile(latencies_us, 95)

    print("\n" + "=" * 55)
    print("HLS C-simulation (CPU, ap_fixed emulation)  — Student")
    print("=" * 55)
    print(f"  Mean   : {mean_us:.1f}  µs")
    print(f"  Std    : {std_us:.1f}   µs")
    print(f"  Median : {p50_us:.1f}   µs")
    print(f"  P95    : {p95_us:.1f}   µs")
    print(f"  Min    : {latencies_us.min():.1f}   µs")
    print(f"  Max    : {latencies_us.max():.1f}   µs")
    print("=" * 55)
    print("\nNote: This measures the ap_fixed software-emulated inference on CPU,")
    print("not the physical FPGA. Physical FPGA latency is given by make run.")


if __name__ == "__main__":
    main()
