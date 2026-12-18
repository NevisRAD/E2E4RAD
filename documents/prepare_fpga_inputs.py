"""prepare_fpga_inputs.py

Convert the normalised test input .npy files (bg, bnb, nue) into the whitespace-
separated text format expected by the FPGA host application.

The files are written in order:  bg → bnb → nue.
A companion labels file is saved so that collect_fpga_scores.py can map each
FPGA output back to its class.

Usage:
    python prepare_fpga_inputs.py

The /workspace/... paths in this file are those of the container on the FPGA
server, where the script runs. The inputs (test_inputs_{bg,bnb,nue}.npy) are
copied there from rad_scores/ of the training machine.

Outputs (written to the HLS firefly project directory):
    tb_data/all_inputs.dat      — FPGA input file (N_all × 4096 floats per line)
    tb_data/all_labels.npy      — int array of length N_all with class labels

After running this script, execute FPGA inference by calling ./host directly
(NOT via 'make run' — make run hardcodes the default input/output filenames):

    cd /workspace/RAD_FPGA/saved_models/hls/ubOpenV2_firefly
    source $XILINX_XRT/setup.sh   # ensure XRT libraries are in PATH
    ./host -x ./build_hw_rel/kernel_wrapper.xclbin \\
           -i tb_data/all_inputs.dat \\
           -o tb_data/all_hw_results.dat 2>&1 | tee run.log

    # Parse throughput / latency from the log:
    python /workspace/E2E4RAD/documents/latency_from_fpga.py --log run.log

Then run collect_fpga_scores.py to merge the outputs into the scores CSV.
"""

import os
import numpy as np

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
RAD_SCORES = "/workspace/RAD_FPGA/saved_models/ubOpenV2/rad_scores"
HLS_DIR    = "/workspace/RAD_FPGA/saved_models/hls/ubOpenV2_firefly"
TB_DATA    = os.path.join(HLS_DIR, "tb_data")

BG_NPY  = os.path.join(RAD_SCORES, "test_inputs_bg.npy")
BNB_NPY = os.path.join(RAD_SCORES, "test_inputs_bnb.npy")
NUE_NPY = os.path.join(RAD_SCORES, "test_inputs_nue.npy")

OUT_DAT    = os.path.join(TB_DATA, "all_inputs.dat")
OUT_LABELS = os.path.join(TB_DATA, "all_labels.npy")

os.makedirs(TB_DATA, exist_ok=True)

# ─────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────
print("Loading npy files...")
bg  = np.load(BG_NPY)   # (N_bg,  64, 64, 1)  float32, normalised [0,1]
bnb = np.load(BNB_NPY)  # (N_bnb, 64, 64, 1)
nue = np.load(NUE_NPY)  # (N_nue, 64, 64, 1)

print(f"  bg:  {bg.shape}")
print(f"  bnb: {bnb.shape}")
print(f"  nue: {nue.shape}")

n_bg, n_bnb, n_nue = bg.shape[0], bnb.shape[0], nue.shape[0]
n_total = n_bg + n_bnb + n_nue
print(f"  Total: {n_total}")

# Build label array (same ordering as dat file)
labels = np.concatenate([
    np.zeros(n_bg,  dtype=np.int32),
    np.ones(n_bnb,  dtype=np.int32),
    np.full(n_nue, 2, dtype=np.int32),
])
np.save(OUT_LABELS, labels)
print(f"Labels saved → {OUT_LABELS}")

# ─────────────────────────────────────────────
# WRITE DAT FILE
# ─────────────────────────────────────────────
# Each line: 4096 space-separated floats (64×64, flattened, channel-last squeezed)
# Values must be in [0, 1] — the network input precision is ap_ufixed<16,1>.
print(f"\nWriting {OUT_DAT}  ({n_total} lines × 4096 values)...")

all_data = np.concatenate([bg, bnb, nue], axis=0)  # (N_total, 64, 64, 1)
flat = all_data.reshape(n_total, -1)                # (N_total, 4096)

chunk = 1000
with open(OUT_DAT, "w") as f:
    for i in range(0, n_total, chunk):
        batch = flat[i : i + chunk]
        for row in batch:
            f.write(" ".join(f"{v:.8f}" for v in row) + "\n")
        if (i // chunk) % 10 == 0:
            print(f"  {min(i + chunk, n_total)}/{n_total}", end="\r", flush=True)

print(f"\nDone.  {OUT_DAT}")
print(f"\nNext step — run FPGA inference:")
print(f"  cd {HLS_DIR}")
print(f"")
print(f"  # Run inference and save outputs:")
print(f"  ./host -x ./build_hw_rel/kernel_wrapper.xclbin \\")
print(f"         -i tb_data/all_inputs.dat \\")
print(f"         -o tb_data/all_hw_results.dat 2>&1 | tee run.log")
print(f"")
print(f"  # Parse latency from the same run log:")
print(f"  python /workspace/E2E4RAD/documents/latency_from_fpga.py --log run.log")
print(f"")
print(f"  # Note: ./host is called directly (not via 'make run') so that custom")
print(f"  # -i/-o paths can be passed. 'make run' hardcodes tb_data/tb_input_features.dat.")
print(f"  # Ensure XRT is sourced (source $XILINX_XRT/setup.sh) before running ./host.")
print(f"")
print(f"Then run:  python /workspace/E2E4RAD/documents/collect_fpga_scores.py")
