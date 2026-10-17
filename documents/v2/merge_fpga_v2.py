"""merge_fpga_v2.py

Add C-sim and FPGA outputs of the v2 Students to scores_v2.csv.

Inputs (pulled from cleopatra fpga_builds/<design>/tb_data/ into data/exp_dune/E2E4RAD/data/fpga_v2/<tag>/):
    csim_full.npz        keras + hls (bit-accurate C emulation), all test images
    all_hw_results.dat   U250 outputs, one per line, order bg → bnb → nue
Output: data/exp_dune/E2E4RAD/data/scores_v2_fpga.csv
Usage: python merge_fpga_v2.py [--allow-missing-fpga]   (missing FPGA → copies C-sim, for dry runs only)
"""
import os, sys
import numpy as np
import pandas as pd

D = "/nevis/riverside/data/sc5303/RAD/exp_dune/E2E4RAD/data"
TAGS = ("qdeep_w1p5", "qdeep_w1")
df = pd.read_csv(f"{D}/scores_v2.csv")
for tag in TAGS:
    src = f"{D}/fpga_v2/{tag}"
    cs = np.load(f"{src}/csim_full.npz")
    assert len(cs["hls"]) == len(df)
    df[f"csim_{tag}"] = cs["hls"]
    dk = np.abs(cs["keras"] - df[f"student_{tag}"].values).max()
    hw = f"{src}/all_hw_results.dat"
    if os.path.exists(hw):
        y = np.loadtxt(hw).ravel()
        assert len(y) == len(df), (len(y), len(df))
        df[f"fpga_{tag}"] = y
    elif "--allow-missing-fpga" in sys.argv:
        print(f"  WARNING {tag}: no FPGA results, using C-sim as placeholder")
        df[f"fpga_{tag}"] = cs["hls"]
    else:
        sys.exit(f"missing {hw}")
    py, c, f = df[f"student_{tag}"].values, df[f"csim_{tag}"].values, df[f"fpga_{tag}"].values
    print(f"{tag}: docker-keras vs manannan-keras max {dk:.2e} | C-sim−Py mean {np.mean(c-py):+.5f} max {np.abs(c-py).max():.4f}"
          f" | FPGA−C-sim max {np.abs(f-c).max():.2e} | FPGA−Py mean {np.mean(f-py):+.5f} max {np.abs(f-py).max():.4f}")
df.to_csv(f"{D}/scores_v2_fpga.csv", index=False, float_format="%.7g")
print("wrote", f"{D}/scores_v2_fpga.csv")
