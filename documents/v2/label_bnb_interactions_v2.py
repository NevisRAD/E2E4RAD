"""label_bnb_interactions_v2.py

Attach the truth interaction type to the BNB rows (label == 1) of scores_v2_fpga.csv.
The BNB rows are the images of neutrino_plane2_sig_bnb.h5 that pass the activity filter
(distill_common.MIN_HITS), in file order, so the label comes from the image's event_id
looked up in the event_table (is_cc, nu_pdg) of bnb_WithWire_*.h5. Antineutrinos are
grouped with their flavor (|nu_pdg|), as in preprocess_plane2.py.

Input:  E2E4RAD/data/scores_v2_fpga.csv, ubOpenV2/data/ubOpen/{neutrino_plane2_sig_bnb,bnb_WithWire_*}.h5
Output: E2E4RAD/data/scores_v2_fpga_interaction.csv (new column `interaction`; "" for non-BNB rows)

Usage (sc_root env):  python label_bnb_interactions_v2.py
"""

import glob
import numpy as np
import pandas as pd
import h5py

D        = "/nevis/riverside/data/sc5303/RAD/E2E4RAD"
UB       = f"{D}/ubOpenV2/data/ubOpen"
CSV_IN   = f"{D}/data/scores_v2_fpga.csv"
CSV_OUT  = f"{D}/data/scores_v2_fpga_interaction.csv"
MIN_HITS = 50    # distill_common.MIN_HITS

# truth table: event_id -> (is_cc, |nu_pdg|)
truth = {}
for fn in sorted(glob.glob(f"{UB}/bnb_WithWire_*.h5")):
    with h5py.File(fn, "r") as f:
        t = f["event_table"]
        for eid, cc, pdg in zip(t["event_id"][:], t["is_cc"][:, 0], t["nu_pdg"][:, 0]):
            truth[tuple(eid)] = (bool(cc), abs(int(pdg)))

with h5py.File(f"{UB}/neutrino_plane2_sig_bnb.h5", "r") as f:
    eids = f["event_id"][:]
    hits = (f["image"][:] > 0).sum(axis=(1, 2))
    adc  = f["image"][:].sum(axis=(1, 2))
keep = hits >= MIN_HITS
eids, adc = eids[keep], adc[keep]

flavor = {12: "nue", 14: "numu"}
inter = np.array([f"{flavor[truth[tuple(e)][1]]}_{'cc' if truth[tuple(e)][0] else 'nc'}"
                  for e in eids])

df = pd.read_csv(CSV_IN)
bnb = df.label == 1
assert bnb.sum() == len(inter) == 15752, (bnb.sum(), len(inter))
# row order check: raw ADC sum of each image
assert np.allclose(df.loc[bnb, "raw_adc_sum"].values, adc, rtol=1e-5), "BNB row order mismatch"
df["interaction"] = ""
df.loc[bnb, "interaction"] = inter

counts = pd.Series(inter).value_counts()
print(counts.to_string())
assert counts.to_dict() == {"numu_cc": 12305, "numu_nc": 3351, "nue_cc": 81, "nue_nc": 15}
df.to_csv(CSV_OUT, index=False)
print(f"wrote {CSV_OUT}")
