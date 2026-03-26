# -*- coding: utf-8 -*-
"""latency_from_fpga.py

Extract per-sample FPGA latency from the stdout of the host application.

The host application (FpgaObj::evaluateAll) prints one of two sets of lines
depending on whether profiling mode is active:

  Normal mode (dataRepeatCount <= 0):
      "Utilized throughput: <T> predictions/second"
      "Max possible throughput: <T_max> predictions/second"

  Profiling mode (dataRepeatCount > 0, enabled via -r flag):
      "Processed <N> samples in <ms> ms"
      "Profiling throughput: <T> predictions/second"

This script:
  1. Accepts the captured stdout as a text file (or reads from stdin).
  2. Parses throughput / timing lines.
  3. Reports per-sample latency (us) and throughput.

The HLS synthesis report gives the hardware latency of a single inference:
  12,365 cycles @ 500 MHz = 24.73 us (pure compute, no host <-> FPGA transfer).

Usage -- pipe stdout into this script:
    ./host -x ./build_hw_rel/kernel_wrapper.xclbin \\
           -i tb_data/all_inputs.dat \\
           -o tb_data/all_hw_results.dat 2>&1 | tee run.log | python latency_from_fpga.py

Or supply a saved log file:
    python latency_from_fpga.py --log run.log

For profiling mode (repeats data to get more accurate timing):
    ./host -x ./build_hw_rel/kernel_wrapper.xclbin \\
           -i tb_data/all_inputs.dat \\
           -o tb_data/all_hw_results.dat \\
           -r 1 2>&1 | python latency_from_fpga.py
"""

from __future__ import print_function
import argparse
import re
import sys


HLS_LATENCY_CYCLES = 12365       # from kernel_wrapper_csynth.rpt
HLS_CLOCK_MHZ      = 500.0       # Alveo U250 shell clock
HLS_LATENCY_US     = HLS_LATENCY_CYCLES / HLS_CLOCK_MHZ  # 24.73 us pure compute


def parse_log(text):
    results = {}

    m = re.search(r"Utilized throughput:\s*([\d.eE+\-]+)\s*predictions/second", text)
    if m:
        results["utilized_throughput_hz"] = float(m.group(1))

    m = re.search(r"Max possible throughput:\s*([\d.eE+\-]+)\s*predictions/second", text)
    if m:
        results["max_throughput_hz"] = float(m.group(1))

    m = re.search(r"Processed\s+(\d+)\s+samples in\s+([\d.]+)\s+ms", text)
    if m:
        results["profiling_n_samples"] = int(m.group(1))
        results["profiling_total_ms"]  = float(m.group(2))

    m = re.search(r"Profiling throughput:\s*([\d.eE+\-]+)\s*predictions/second", text)
    if m:
        results["profiling_throughput_hz"] = float(m.group(1))

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Parse FPGA host output and report per-sample latency.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--log", default=None,
                        help="Path to captured host output (reads stdin if omitted)")
    args = parser.parse_args()

    if args.log:
        with open(args.log, "r") as f:
            text = f.read()
    else:
        text = sys.stdin.read()

    r = parse_log(text)
    if not r:
        print("ERROR: Could not parse any throughput/timing information from the log.")
        print("Expected lines such as:")
        print('  "Utilized throughput: X predictions/second"')
        print('  "Processed N samples in X ms"')
        sys.exit(1)

    print("=" * 60)
    print("FPGA Inference Latency Report  (Xilinx Alveo U250)")
    print("=" * 60)

    if "profiling_n_samples" in r:
        n   = r["profiling_n_samples"]
        ms  = r["profiling_total_ms"]
        us_per_sample = (ms * 1000.0) / n
        print("\n[Profiling mode]")
        print("  Samples processed : {:,}".format(n))
        print("  Total time        : {:.1f} ms".format(ms))
        print("  Per-sample latency: {:.2f} us  (wall-clock, incl. transfer)".format(us_per_sample))

    if "profiling_throughput_hz" in r:
        tp = r["profiling_throughput_hz"]
        print("  Profiling throughput: {:.1f} samples/s".format(tp))

    if "utilized_throughput_hz" in r:
        tp = r["utilized_throughput_hz"]
        lat_us = 1.0e6 / tp
        print("\n[Normal mode]")
        print("  Utilized throughput : {:.1f} samples/s".format(tp))
        print("  Effective latency   : {:.2f} us  (= 1/throughput)".format(lat_us))

    if "max_throughput_hz" in r:
        tp = r["max_throughput_hz"]
        lat_us = 1.0e6 / tp
        print("  Max throughput      : {:.1f} samples/s".format(tp))
        print("  Min possible latency: {:.2f} us".format(lat_us))

    print("\n[HLS synthesis report (pure FPGA compute, no I/O)]")
    print("  Cycles  : {:,}  @ {:.0f} MHz".format(HLS_LATENCY_CYCLES, HLS_CLOCK_MHZ))
    print("  Latency : {:.2f} us".format(HLS_LATENCY_US))
    print("=" * 60)


if __name__ == "__main__":
    main()
