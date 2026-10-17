"""paper_numbers_v2.py — numbers quoted in the paper text for the two v2 Students (sc_root env).
Uses the same held-out split and charge intervals as make_figures_v2.py."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split

df = pd.read_csv("/nevis/riverside/data/sc5303/RAD/exp_dune/E2E4RAD/data/scores_v2_fpga.csv")
nue_all = df[df.label == 2].reset_index(drop=True)
_, idx = train_test_split(np.arange(len(nue_all)), test_size=0.5, random_state=42)
S = {"cosmic": df[df.label == 0], "bnb": df[df.label == 1], "nue": nue_all.loc[np.sort(idx)]}
for d in S.values():
    d["tlog"] = np.log1p(100 * d.teacher_score)
bg, nue = S["cosmic"], S["nue"]
q_edges = np.quantile(np.r_[bg.raw_adc_sum, nue.raw_adc_sum], np.linspace(0, 1, 9))

for tag in ("paper", "qdeep_w1p5", "qdeep_w1"):
    py = "student_score" if tag == "paper" else f"student_{tag}"
    fp = "hls_fpga_score" if tag == "paper" else f"fpga_{tag}"
    print(f"\n=== {tag}")
    for k, d in S.items():
        r = np.corrcoef(d.tlog, d[py])[0, 1]; rho = spearmanr(d.tlog, d[py])[0]
        slope = np.polyfit(d.tlog, d[py], 1)[0]
        off = d[fp] - d[py]
        print(f"  {k:6s} r={r:.3f} rho={rho:.3f} slope={slope:.3f} | FPGA-Py mean {off.mean():+.4f} max|{off.abs().max():.4f}| r={np.corrcoef(d[fp], d[py])[0,1]:.5f}")
    # working-point agreement: overlap of Teacher- and Student-selected nue sets at 1% / 0.1%
    for a in (0.01, 0.001):
        tt, ts = np.quantile(bg.tlog, 1 - a), np.quantile(bg[fp], 1 - a)
        selT, selS = nue.tlog > tt, nue[fp] > ts
        print(f"  agree@{a:g}: |T&S|/|T or S| = {(selT & selS).sum() / (selT | selS).sum():.3f}  frac of T kept {(selT & selS).sum() / selT.sum():.3f}")
    for col, nm in ((fp, "FPGA"), ("tlog", "Teacher")):
        thr = np.quantile(bg[col], 0.99)
        e = []; c = []
        for d, out in ((nue, e), (bg, c)):
            kk = np.digitize(d.raw_adc_sum, q_edges[1:-1])
            out += [(d[col].values[kk == i] > thr).mean() for i in range(8)]
        print(f"  charge bins {nm}: nue eff " + " ".join(f"{x:.2f}" for x in e) + " | cosmic acc " + " ".join(f"{x:.3f}" for x in c))
