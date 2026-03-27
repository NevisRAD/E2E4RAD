"""measure_power.py

Measure inference power consumption for each platform:

  CPU  -- Intel RAPL energy counters (/sys/class/powercap/intel-rapl/)
         sampled during HLS C-simulation (.so, ap_fixed emulation).
         Both CPU sockets are summed.

  FPGA -- Xilinx xbutil electrical report polled in a background thread
         while the FPGA host application runs.

  GPU  -- Cannot be measured from this machine (GPU is on a separate
         server). Instructions for nvidia-smi are printed at the end.

Usage:
    python measure_power.py [--device PCIE_ADDR] [--n_cpu N] [--poll_hz HZ]

    --device   PCIe BDF of the Alveo (default: 0000:5e:00.1)
    --n_cpu    Number of C-sim calls for CPU power measurement (default: 2000)
    --poll_hz  xbutil polling frequency in Hz (default: 2)

Outputs:
    Power summary printed to stdout.
"""

import argparse
import ctypes
import glob
import os
import re
import subprocess
import threading
import time

import numpy as np

# -----------------------------------------------------------------------------
# CONFIG
# -----------------------------------------------------------------------------
FIRMWARE_DIR    = "/mnt/storage1/RAD/RAD_FPGA/saved_models/hls/ubOpenV2_firefly/firmware"
FPGA_DIR        = "/mnt/storage1/RAD/RAD_FPGA/saved_models/hls/ubOpenV2_firefly"
XCLBIN          = os.path.join(FPGA_DIR, "build_hw_rel/kernel_wrapper.xclbin")
FPGA_INPUT      = os.path.join(FPGA_DIR, "tb_data/all_inputs.dat")
FPGA_OUTPUT     = os.path.join(FPGA_DIR, "tb_data/power_hw_results.dat")
XBUTIL          = "/opt/xilinx/xrt/bin/xbutil"
RAPL_ROOT       = "/sys/class/powercap/intel-rapl"
INPUT_SIZE      = 64 * 64   # 4096 floats per sample
OUTPUT_SIZE     = 1
IDLE_SECS       = 10        # baseline idle measurement window
DEFAULT_DEVICE  = "0000:5e:00.1"
DEFAULT_N_CPU   = 2000
DEFAULT_POLL_HZ = 2


# -----------------------------------------------------------------------------
# RAPL helpers
# -----------------------------------------------------------------------------

def _rapl_packages():
    """Return list of (name, energy_uj_path, max_range_uj) for each package."""
    packages = []
    for entry in sorted(os.listdir(RAPL_ROOT)):
        if not entry.startswith("intel-rapl:") or ":" in entry[len("intel-rapl:"):]:
            continue  # skip sub-domains
        base        = os.path.join(RAPL_ROOT, entry)
        name_file   = os.path.join(base, "name")
        energy_file = os.path.join(base, "energy_uj")
        max_file    = os.path.join(base, "max_energy_range_uj")
        if not (os.path.exists(energy_file) and os.path.exists(max_file)):
            continue
        name   = open(name_file).read().strip() if os.path.exists(name_file) else entry
        max_uj = int(open(max_file).read().strip())
        packages.append((name, energy_file, max_uj))
    return packages


def _read_rapl_uj(packages):
    """Sum energy_uj across all packages. Returns (total_uj, timestamp)."""
    total = 0
    for _, path, _ in packages:
        total += int(open(path).read().strip())
    return total, time.perf_counter()


def measure_rapl_power(duration_s):
    """
    Measure mean power (W) over duration_s seconds using RAPL.
    Returns (watts, elapsed_s) or raises RuntimeError if unreadable.
    """
    packages = _rapl_packages()
    if not packages:
        raise RuntimeError("No readable RAPL packages found.")
    e0, t0 = _read_rapl_uj(packages)
    time.sleep(duration_s)
    e1, t1 = _read_rapl_uj(packages)
    delta_uj = e1 - e0
    if delta_uj < 0:  # handle counter rollover
        max_uj = sum(m for _, _, m in packages)
        delta_uj += max_uj
    elapsed = t1 - t0
    return (delta_uj / 1e6) / elapsed, elapsed  # joules / seconds = watts


# -----------------------------------------------------------------------------
# xbutil helpers
# -----------------------------------------------------------------------------

def xbutil_power(device):
    """Query FPGA board power in Watts via xbutil. Returns float or None."""
    try:
        out = subprocess.check_output(
            [XBUTIL, "examine", "--report", "electrical", "--device", device],
            stderr=subprocess.DEVNULL
        ).decode()
    except Exception:
        return None
    m = re.search(r"^\s*Power\s*:\s*([\d.]+)\s*Watts", out, re.MULTILINE)
    return float(m.group(1)) if m else None


class _PowerPoller(threading.Thread):
    """Background thread that polls xbutil every 1/poll_hz seconds."""
    def __init__(self, device, poll_hz):
        super(_PowerPoller, self).__init__()
        self.daemon   = True
        self.device   = device
        self.interval = 1.0 / poll_hz
        self.readings = []
        self._stop_event = threading.Event()

    def run(self):
        while not self._stop_event.is_set():
            w = xbutil_power(self.device)
            if w is not None:
                self.readings.append(w)
            self._stop_event.wait(self.interval)

    def stop(self):
        self._stop_event.set()


# -----------------------------------------------------------------------------
# C-sim .so helpers
# -----------------------------------------------------------------------------

def find_so():
    candidates = sorted(glob.glob(os.path.join(FIRMWARE_DIR, "myproject-*.so")),
                        key=os.path.getmtime, reverse=True)
    if not candidates:
        raise IOError("No myproject-*.so in {}".format(FIRMWARE_DIR))
    return candidates[0]


def load_csim_fn(so_path):
    lib = ctypes.CDLL(so_path)
    fn  = lib.myproject_float
    fn.restype  = None
    fn.argtypes = [ctypes.POINTER(ctypes.c_float),
                   ctypes.POINTER(ctypes.c_float)]
    return fn


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device",  default=DEFAULT_DEVICE,
                        help="PCIe BDF of the Alveo (default: {})".format(DEFAULT_DEVICE))
    parser.add_argument("--n_cpu",   type=int, default=DEFAULT_N_CPU,
                        help="C-sim calls for CPU measurement (default: {})".format(DEFAULT_N_CPU))
    parser.add_argument("--poll_hz", type=float, default=DEFAULT_POLL_HZ,
                        help="xbutil poll rate in Hz (default: {})".format(DEFAULT_POLL_HZ))
    args = parser.parse_args()

    sep = "=" * 60

    # -- 1. CPU idle baseline --------------------------------------------------
    print("\n" + sep)
    print("CPU idle baseline ({}s) ...".format(IDLE_SECS))
    try:
        cpu_idle_w, _ = measure_rapl_power(IDLE_SECS)
        print("  CPU idle power : {:.2f} W  (both sockets, RAPL)".format(cpu_idle_w))
    except RuntimeError as e:
        print("  WARNING: {}".format(e))
        cpu_idle_w = None

    # -- 2. FPGA idle baseline -------------------------------------------------
    print("\nFPGA idle power ...")
    fpga_idle_w = xbutil_power(args.device)
    if fpga_idle_w is not None:
        print("  FPGA idle power: {:.2f} W".format(fpga_idle_w))
    else:
        print("  WARNING: Could not query FPGA via xbutil (device {})".format(args.device))

    # -- 3. CPU active power during C-sim --------------------------------------
    print("\n" + sep)
    print("CPU active power during C-sim ({} calls) ...".format(args.n_cpu))
    so_path = find_so()
    print("  Loaded: {}".format(so_path))
    fn = load_csim_fn(so_path)
    rng    = np.random.RandomState(42)
    in_np  = rng.uniform(0.0, 1.0, INPUT_SIZE).astype(np.float32)
    out_np = np.zeros(OUTPUT_SIZE, dtype=np.float32)
    in_ptr  = in_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    out_ptr = out_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    # Warm-up
    for _ in range(200):
        fn(in_ptr, out_ptr)

    cpu_active_w = None
    if cpu_idle_w is not None:
        packages = _rapl_packages()
        e0, t0 = _read_rapl_uj(packages)

    t_run0 = time.perf_counter()
    for _ in range(args.n_cpu):
        in_np[:] = rng.uniform(0.0, 1.0, INPUT_SIZE).astype(np.float32)
        fn(in_ptr, out_ptr)
    t_run1 = time.perf_counter()
    elapsed_cpu = t_run1 - t_run0

    if cpu_idle_w is not None:
        e1, t1 = _read_rapl_uj(packages)
        delta_uj = e1 - e0
        if delta_uj < 0:
            delta_uj += sum(m for _, _, m in packages)
        cpu_active_w = (delta_uj / 1e6) / (t1 - t0)

    us_per_call = elapsed_cpu / args.n_cpu * 1e6
    print("  {} calls in {:.2f} s  ({:.1f} us/call)".format(
        args.n_cpu, elapsed_cpu, us_per_call))
    if cpu_active_w is not None:
        print("  CPU active power : {:.2f} W  (both sockets, RAPL)".format(cpu_active_w))
        print("  CPU draw increase: {:+.2f} W over idle".format(cpu_active_w - cpu_idle_w))

    # -- 4. FPGA active power during host run ----------------------------------
    print("\n" + sep)
    print("FPGA active power during host run ...")

    if not os.path.exists(XCLBIN):
        print("  WARNING: xclbin not found at {}".format(XCLBIN))
        print("           Skipping FPGA power measurement.")
        fpga_active_w = None
    elif not os.path.exists(FPGA_INPUT):
        print("  WARNING: FPGA input file not found at {}".format(FPGA_INPUT))
        print("           Run prepare_fpga_inputs.py first.")
        fpga_active_w = None
    else:
        poller = _PowerPoller(args.device, args.poll_hz)
        poller.start()

        t_fpga0 = time.perf_counter()
        proc = subprocess.Popen(
            ["./host", "-x", XCLBIN, "-i", FPGA_INPUT, "-o", FPGA_OUTPUT],
            cwd=FPGA_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        stdout_bytes, _ = proc.communicate()
        t_fpga1 = time.perf_counter()
        poller.stop()
        poller.join()

        stdout_text  = stdout_bytes.decode("utf-8", errors="replace")
        elapsed_fpga = t_fpga1 - t_fpga0
        readings     = poller.readings
        print("  Host run completed in {:.1f} s".format(elapsed_fpga))
        print("  xbutil samples collected: {}".format(len(readings)))

        m = re.search(r"Utilized throughput:\s*([\d.]+)\s*predictions/second", stdout_text)
        if m:
            tp = float(m.group(1))
            print("  Utilized throughput: {:.1f} predictions/s  ({:.2f} us/sample)".format(
                tp, 1e6 / tp))

        if readings:
            fpga_active_w = float(np.mean(readings))
            fpga_min_w    = float(np.min(readings))
            fpga_max_w    = float(np.max(readings))
            print("  FPGA active power : {:.2f} W  (min {:.2f}, max {:.2f})".format(
                fpga_active_w, fpga_min_w, fpga_max_w))
            if fpga_idle_w is not None:
                print("  FPGA draw increase: {:+.2f} W over idle".format(
                    fpga_active_w - fpga_idle_w))
        else:
            fpga_active_w = None
            print("  WARNING: No xbutil readings collected.")

    # -- 5. Summary ------------------------------------------------------------
    print("\n" + sep)
    print("Power summary")
    print(sep)
    print("{:<30} {:>10} {:>12} {:>10}".format("Platform", "Idle (W)", "Active (W)", "Delta (W)"))
    print("-" * 65)

    def fmt(v):
        return "{:.2f}".format(v) if v is not None else "  N/A  "

    cpu_delta  = (cpu_active_w - cpu_idle_w)   if (cpu_active_w  is not None and cpu_idle_w  is not None) else None
    fpga_delta = (fpga_active_w - fpga_idle_w) if (fpga_active_w is not None and fpga_idle_w is not None) else None

    print("{:<30} {:>10} {:>12} {:>10}".format(
        "CPU (Intel Xeon Gold 6226, 2 skt)", fmt(cpu_idle_w), fmt(cpu_active_w), fmt(cpu_delta)))
    print("{:<30} {:>10} {:>12} {:>10}".format(
        "FPGA (Xilinx Alveo U250)", fmt(fpga_idle_w), fmt(fpga_active_w), fmt(fpga_delta)))

    print("\n" + sep)
    print("GPU power -- measure on the GPU server with:")
    print("  # Idle baseline (board quiescent):")
    print("  nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits")
    print("")
    print("  # Active -- poll every 500 ms while inference runs in another terminal:")
    print("  nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits \\")
    print("             --loop-ms=500 | tee gpu_power.log")
    print("")
    print("  # Summarise the log (mean/min/max in Watts):")
    print("  python -c \"import numpy as np; w = np.loadtxt('gpu_power.log'); "
          "print('mean {:.1f} W  min {:.1f}  max {:.1f}'.format(w.mean(), w.min(), w.max()))\"")
    print(sep + "\n")


if __name__ == "__main__":
    main()
