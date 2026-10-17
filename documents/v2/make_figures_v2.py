"""make_figures_v2.py

v2 of make_frontiers_figures.py for the redistilled Student (default: QDeep w1.5,
16-bit dense quantizer, best recipe; select with STUDENT_V2=qdeep_w1p5|qdeep_w1).
The Teacher is unchanged. Figures go to plots/frontiers_v2/ so the submitted
figures are untouched until reviewed. Extra outputs: fig_correlation_compare
(paper Student vs v2 Student) and performance_summary_v2.csv.

Inputs (manannan paths):
    data/exp_dune/E2E4RAD/data/scores_v2_fpga.csv   (merge_fpga_v2.py)
    distill/<run>/history.csv                        (v2 Student training)

--- original docstring ---
make_frontiers_figures.py

Regenerate all figures for the Frontiers in Physics submission from saved outputs,
and print the numbers quoted in the text and tables.

Style follows the Frontiers figure guidelines: no in-figure titles (captions carry
the description), panel labels (A), (B), ... placed outside the data area,
180 mm (two-column) width, fonts >= 8 pt at final size.

The nu_e evaluation uses only the held-out half of the nu_e sample. In
train_student_qkeras.py the activity-filtered nu_e sample is split 50/50
(train_test_split, random_state=42) into an outlier-exposure (OE) set used in
training and an evaluation set. The CSV contains the full filtered sample in the
same order, so the identical split is reproduced here; it was cross-checked
against scores_teacher_sig.npy saved at training time (max |diff| ~ 2e-4).

Inputs:
    /workspace/E2E4RAD/data/scores_with_fpga.csv
    /workspace/RAD_FPGA/saved_models/ubOpenV2/training.log
    /workspace/RAD_FPGA/saved_models/ubOpenV2/rad_scores/test_inputs_{bg,bnb,nue}.npy
    /workspace/RAD_FPGA/saved_models/ubOpenV2/rad_scores/ubOpenV2_{qkeras,hls}_prediction.dat

Outputs (PDF for LaTeX, 300-dpi TIFF for upload):
    /workspace/E2E4RAD/plots/frontiers/fig*.{pdf,tif}
    /workspace/E2E4RAD/data/performance_summary.csv

Usage:
    python make_frontiers_figures.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve, roc_curve, roc_auc_score, auc

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
TAG        = os.environ.get("STUDENT_V2", "qdeep_w1p5")
RUN        = {"qdeep_w1p5": "B_scale_qdeep_w1p5_d16_best_s0", "qdeep_w1": "B_scale_qdeep_w1_d16_best_s0"}[TAG]
CSV_PATH   = "/nevis/riverside/data/sc5303/RAD/exp_dune/E2E4RAD/data/scores_v2_fpga.csv"
LOG_PATH   = "/nevis/riverside/data/sc5303/RAD/exp_dune/ubOpenV2/data/anomaly_model/student_qkeras/training.log"
HIST_PATH  = f"/nevis/riverside/data/sc5303/RAD/exp_dune/ubOpenV2/data/anomaly_model/distill/{RUN}/history.csv"
RAD_SCORES = "/nevis/riverside/data/sc5303/RAD/exp_dune/ubOpenV2/data/anomaly_model/student_qkeras/rad_scores"
OUT_DIR    = "/nevis/riverside/share/sc5303/RAD/E2E4RAD/plots/frontiers_v2" + ("" if TAG == "qdeep_w1p5" else f"_{TAG}")
SUMMARY    = f"/nevis/riverside/data/sc5303/RAD/exp_dune/E2E4RAD/data/performance_summary_v2_{TAG}.csv"
os.makedirs(OUT_DIR, exist_ok=True)

Y_SCALE = 100          # Student target = log(1 + Y_SCALE * Teacher MSE)
BG_ACC  = (0.10, 0.01, 0.001)

# ─────────────────────────────────────────────
# STYLE
# ─────────────────────────────────────────────
MM = 1 / 25.4
FULL_W = 180 * MM
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.linewidth": 1.4, "grid.linewidth": 0.4, "grid.alpha": 0.35,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "savefig.dpi": 300,
})
INK_MUTED = "#52514e"

# Models: categorical slots validated for CVD separation; baselines are grey.
MODELS = [
    # column,           label,                   color,     linestyle
    ("raw_adc_sum",    "Raw ADC sum",            "#8a8984", ":"),
    ("norm_adc_sum",   "Normalized ADC sum",     "#8a8984", "--"),
    ("teacher_score",  "Teacher",                "#2a78d6", "-"),
    ("student_score",  "Python Student",         "#eb6834", "-"),
    ("hls_fpga_score", "FPGA Student",           "#199e70", (0, (4, 2))),
]
# Samples
CLASSES = [
    (0, "Cosmic",   "#52514e"),
    (1, "BNB",      "#eda100"),
    (2, r"$\nu_e$ CC", "#d55181"),
]


def panel_label(ax, s, x=-0.16, y=1.04):
    ax.text(x, y, f"({s})", transform=ax.transAxes, fontweight="bold",
            fontsize=9, va="bottom", ha="left")


def save(fig, name):
    for ext in ("pdf", "tif"):
        kw = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tif" else {}
        fig.savefig(os.path.join(OUT_DIR, f"{name}.{ext}"), bbox_inches="tight", **kw)
    plt.close(fig)
    print(f"  saved {name}")


# ─────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────
df = pd.read_csv(CSV_PATH)
df["student_paper"] = df.student_score
df["student_score"] = df[f"student_{TAG}"]
df["hls_fpga_score"] = df[f"fpga_{TAG}"]
df["hls_csim_score"] = df[f"csim_{TAG}"]
nue_all = df[df.label == 2].reset_index(drop=True)
_, idx_eval = train_test_split(np.arange(len(nue_all)), test_size=0.5, random_state=42)
nue = nue_all.loc[np.sort(idx_eval)].copy()
bg, bnb = df[df.label == 0].copy(), df[df.label == 1].copy()
samples = {0: bg, 1: bnb, 2: nue}
for d in samples.values():
    d["teacher_log"] = np.log1p(Y_SCALE * d.teacher_score)
print(f"bg {len(bg)}  bnb {len(bnb)}  nue held-out {len(nue)} (of {len(nue_all)})")


def eff_at_bg_acc(b, s, acc):
    thr = np.quantile(b, 1 - acc)
    e = float((s > thr).mean())
    return e, np.sqrt(e * (1 - e) / len(s)), thr


def eff_misid(b, s):
    y = np.r_[np.ones(len(s)), np.zeros(len(b))]
    p, r, _ = precision_recall_curve(y, np.r_[s, b])
    return r, 1 - p


# ─────────────────────────────────────────────
# SUMMARY TABLE
# ─────────────────────────────────────────────
rows = []
for lab, name in [(2, "nue"), (1, "bnb")]:
    s_df = samples[lab]
    for col, lbl, *_ in MODELS:
        b, s = bg[col].values, s_df[col].values
        r, m = eff_misid(b, s)
        row = {"signal": name, "score": lbl,
               "roc_auc": roc_auc_score(np.r_[np.ones(len(s)), np.zeros(len(b))], np.r_[s, b]),
               "eff_misid_auc": auc(r, m)}
        for a in BG_ACC:
            e, de, _ = eff_at_bg_acc(b, s, a)
            row[f"eff@{a:g}"], row[f"err@{a:g}"] = e, de
        rows.append(row)
summary = pd.DataFrame(rows)
summary.to_csv(SUMMARY, index=False, float_format="%.4f")
print(summary.round(3).to_string())


# ─────────────────────────────────────────────
# FIGURE: input examples
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 62 * MM), constrained_layout=True)
for ax, (lab, name, _), key, pl in zip(axes, CLASSES, ("bg", "bnb", "nue"), "ABC"):
    x = np.load(os.path.join(RAD_SCORES, f"test_inputs_{key}.npy"), mmap_mode="r")[0, ..., 0]
    im = ax.imshow(x, cmap="viridis", vmin=0, vmax=1, origin="upper",
                   interpolation="nearest", aspect="equal")
    ax.set_xlabel("Wire bin (8 wires per bin)")
    ax.set_ylabel("Time bin (24 ticks per bin)")
    ax.text(-0.08, 1.04, name, transform=ax.transAxes, ha="left", va="bottom", fontsize=8)
    for sp in ax.spines.values():
        sp.set_visible(True)
    panel_label(ax, pl, x=-0.3)
fig.colorbar(im, ax=axes, shrink=0.85, label="Normalized charge")
save(fig, "fig_inputs")


# ─────────────────────────────────────────────
# FIGURE: training history (two panels; no dual axis)
# ─────────────────────────────────────────────
log = pd.read_csv(LOG_PATH)
best = int(log.loc[log.teacher_val.idxmin(), "epoch"])
fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, 60 * MM), constrained_layout=True)
a1.plot(log.epoch, log.teacher_bg, color="#2a78d6", label="Cosmic reconstruction (train)")
a1.plot(log.epoch, log.teacher_val, color="#2a78d6", ls="--", label="Cosmic reconstruction (validation)")
a1.plot(log.epoch, log.teacher_oe, color="#d55181", label="Outlier-exposure margin term (train)")
a1.set_ylabel("Teacher loss")
a1.set_ylim(0, 0.03)
hist = pd.read_csv(HIST_PATH)
best_s = int(hist.loc[hist.sel.idxmax(), "epoch"])
a2.plot(hist.epoch, hist.mae_val, color="#eb6834", label="Student, cosmic validation (MAE)")
a2.set_ylabel("Student loss (MAE)")
a2.set_yscale("log")
for ax, pl, h, b in ((a1, "A", log, best), (a2, "B", hist, best_s)):
    ax.axvline(b, color=INK_MUTED, lw=0.8, ls=":")
    ax.set_xlabel("Epoch")
    ax.set_xlim(1, h.epoch.max())
    ax.grid(True)
    ax.legend(frameon=False, loc="upper right")
    panel_label(ax, pl)
save(fig, "fig_training")
print(f"  best teacher epoch: {best} of {log.epoch.max()}")


# ─────────────────────────────────────────────
# FIGURE: Teacher-Student correlation (2D histograms)
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 60 * MM), sharex=True, sharey=True,
                         constrained_layout=True)
edges = np.linspace(0, 3.4, 69)
for ax, (lab, name, _), pl in zip(axes, CLASSES, "ABC"):
    d = samples[lab]
    h = ax.hist2d(d.teacher_log, d.student_score, bins=[edges, edges],
                  cmap="Blues", norm=LogNorm(vmin=1, vmax=1e3), rasterized=True)
    ax.plot([0, 3.4], [0, 3.4], color=INK_MUTED, lw=0.8, ls="--")
    r = np.corrcoef(d.teacher_log, d.student_score)[0, 1]
    ax.text(0.04, 0.96, f"{name}\n$n$ = {len(d):,}\n$r$ = {r:.2f}", transform=ax.transAxes,
            va="top", fontsize=7.5)
    ax.set_xlabel(r"Teacher target  $\ln(1 + 100\,\mathrm{MSE})$")
    panel_label(ax, pl, x=-0.12 if pl != "A" else -0.2)
    print(f"  T-S correlation {name}: r={r:.3f}")
axes[0].set_ylabel("Python Student output")
fig.colorbar(h[3], ax=axes, shrink=0.85, label="Images per bin")
save(fig, "fig_correlation")


# ─────────────────────────────────────────────
# FIGURE: Python vs HLS C-sim vs FPGA
# ─────────────────────────────────────────────
y_py_bg  = bg.student_score.values
y_cs_bg  = bg.hls_csim_score.values
y_fp_bg  = bg.hls_fpga_score.values
n = min(len(y_py_bg), len(y_cs_bg), len(y_fp_bg))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, 62 * MM), constrained_layout=True)
allp = pd.concat([bg, bnb, nue])
e = np.linspace(0, 3.2, 81)
h = a1.hist2d(allp.student_score, allp.hls_fpga_score, bins=[e, e], cmap="Blues",
              norm=LogNorm(vmin=1, vmax=3e3), rasterized=True)
a1.plot([0, 3.2], [0, 3.2], color=INK_MUTED, lw=0.8, ls="--")
a1.set_xlabel("Python Student output")
a1.set_ylabel("FPGA Student output")
fig.colorbar(h[3], ax=a1, label="Images per bin")
dd = np.r_[allp.hls_fpga_score - allp.student_score, y_fp_bg - y_cs_bg]
lim = max(0.02, float(np.quantile(np.abs(dd), 0.9999)) * 1.1)
db = np.linspace(-lim, lim, 71)
for (lab, name, c) in CLASSES:
    d = samples[lab]
    a2.hist(d.hls_fpga_score - d.student_score, bins=db, histtype="step", color=c, lw=1.2,
            density=True, label=f"FPGA $-$ Python, {name}")
a2.hist(y_fp_bg[:n] - y_cs_bg[:n], bins=db, histtype="stepfilled", color="#2a78d6", alpha=0.25,
        density=True, label="FPGA $-$ HLS C-sim, cosmic")
a2.set_yscale("log")
a2.set_ylim(2e-2, 3e4)
a2.set_xlabel("Output difference")
a2.set_ylabel("Normalized density")
a2.legend(frameon=False, loc="upper left")
for ax, pl in ((a1, "A"), (a2, "B")):
    panel_label(ax, pl)
save(fig, "fig_hls_agreement")
dfp = allp.hls_fpga_score - allp.student_score
print(f"  FPGA-Python: mean {dfp.mean():.4f}  MAE {dfp.abs().mean():.4f}  max {dfp.abs().max():.4f}"
      f"  r={np.corrcoef(allp.hls_fpga_score, allp.student_score)[0,1]:.5f}")
print(f"  C-sim-Python (bg): MAE {np.abs(y_cs_bg[:n]-y_py_bg[:n]).mean():.4f}"
      f"  FPGA-C-sim (bg): max {np.abs(y_fp_bg[:n]-y_cs_bg[:n]).max():.5f}")


# ─────────────────────────────────────────────
# FIGURE: anomaly-score distributions
# ─────────────────────────────────────────────
fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, 60 * MM), sharey=True, constrained_layout=True)
bins = np.linspace(0, 3.4, 69)
for ax, col, xl in ((a1, "teacher_log", r"Teacher score  $\ln(1 + 100\,\mathrm{MSE})$"),
                    (a2, "hls_fpga_score", "FPGA Student score")):
    for (lab, name, c) in CLASSES:
        ax.hist(samples[lab][col], bins=bins, histtype="step", color=c, lw=1.4, density=True,
                label=f"{name} ({len(samples[lab]):,})")
    thr = np.quantile(bg[col], 0.99)
    ax.axvline(thr, color=INK_MUTED, lw=0.8, ls=":")
    ax.text(thr + 0.04, 0.97, "1% cosmic\nacceptance", transform=ax.get_xaxis_transform(),
            va="top", fontsize=7, color=INK_MUTED)
    ax.set_xlabel(xl)
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 100)
a1.set_ylabel("Normalized density")
a1.legend(frameon=False, loc="upper left")
panel_label(a1, "A"); panel_label(a2, "B", x=-0.08)
save(fig, "fig_scores")


# ─────────────────────────────────────────────
# FIGURE: performance (rows: nu_e, BNB; cols: eff vs mis-id, eff vs bg acceptance)
# ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(FULL_W, 125 * MM), constrained_layout=True)
for row, (lab, sname) in enumerate(((2, r"$\nu_e$ CC"), (1, "BNB"))):
    s_df = samples[lab]
    frac_bg = len(bg) / (len(bg) + len(s_df))
    for col, lbl, c, ls in MODELS:
        b, s = bg[col].values, s_df[col].values
        r, m = eff_misid(b, s)
        fpr, tpr, _ = roc_curve(np.r_[np.ones(len(s)), np.zeros(len(b))], np.r_[s, b])
        axes[row, 0].plot(r, m, color=c, ls=ls, label=lbl)
        axes[row, 1].plot(tpr, np.clip(fpr, 1 / len(b) / 2, None), color=c, ls=ls, label=lbl)
    a = axes[row, 0]
    a.axhline(frac_bg, color=INK_MUTED, lw=0.6, ls="-.")
    a.text(0.02, frac_bg + 0.015, "random selection", fontsize=7, color=INK_MUTED)
    a.set_xlim(0, 1); a.set_ylim(0, 0.8 if lab == 2 else 1.0)
    a.set_xlabel(f"{sname} efficiency"); a.set_ylabel("Mis-ID rate")
    a = axes[row, 1]
    a.set_yscale("log"); a.set_xlim(0, 1); a.set_ylim(1 / len(bg) / 2, 1.05)
    xx = np.linspace(1e-4, 1, 400)
    a.plot(xx, xx, color=INK_MUTED, lw=0.6, ls="-.")
    a.set_xlabel(f"{sname} efficiency"); a.set_ylabel("Cosmic acceptance")
    for ax in axes[row]:
        ax.grid(True)
    a.text(0.03, 0.96, sname + " vs. cosmic", transform=a.transAxes, va="top", fontsize=8)
    axes[row, 0].text(0.97, 0.96, sname + " vs. cosmic", transform=axes[row, 0].transAxes,
                      va="top", ha="right", fontsize=8)
axes[0, 1].legend(frameon=False, loc="lower right")
for ax, pl in zip(axes.ravel(), "ABCD"):
    panel_label(ax, pl, x=-0.14)
save(fig, "fig_performance")


# ─────────────────────────────────────────────
# FIGURE: nu_e efficiency vs deposited charge at fixed 1% cosmic acceptance
# ─────────────────────────────────────────────
q_edges = np.quantile(np.r_[bg.raw_adc_sum, nue.raw_adc_sum], np.linspace(0, 1, 9))
centers = np.sqrt(q_edges[1:] * q_edges[:-1])
fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, 60 * MM), constrained_layout=True)
for col, lbl, c, ls in MODELS[1:3] + MODELS[4:]:
    thr = np.quantile(bg[col], 0.99)
    for ax, d in ((a1, nue), (a2, bg)):
        k = np.digitize(d.raw_adc_sum, q_edges[1:-1])
        e = np.array([(d[col].values[k == i] > thr).mean() for i in range(len(centers))])
        nn = np.array([(k == i).sum() for i in range(len(centers))])
        err = np.sqrt(np.clip(e * (1 - e), 1 / nn, None) / nn)
        if ax is a2:  # zero counts cannot be shown on a log axis
            e = np.where(e > 0, e, np.nan)
        ax.errorbar(centers, e, yerr=err, color=c, ls=ls, marker="o", ms=3.5, lw=1.2,
                    capsize=0, label=lbl)
for ax in (a1, a2):
    ax.set_xscale("log")
    ax.set_xlabel("Total ADC in image (before normalization)")
    ax.grid(True)
a1.set_ylabel(r"$\nu_e$ CC efficiency"); a1.set_ylim(0, 1)
a2.set_ylabel("Cosmic acceptance"); a2.set_yscale("log"); a2.set_ylim(1e-4, 1)
a1.legend(frameon=False, loc="upper left")
panel_label(a1, "A"); panel_label(a2, "B")
save(fig, "fig_charge_dependence")


# ─────────────────────────────────────────────
# FIGURE: paper Student vs v2 Student correlation (2 x 3)
# ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(FULL_W, 115 * MM), sharex=True, sharey=True,
                         constrained_layout=True)
for row, (col, ylab) in enumerate((("student_paper", "Paper Student output"),
                                   ("student_score", "New Student output"))):
    for ax, (lab, name, _), pl in zip(axes[row], CLASSES, ("ABC", "DEF")[row]):
        d = samples[lab]
        h = ax.hist2d(d.teacher_log, d[col], bins=[edges, edges],
                      cmap="Blues", norm=LogNorm(vmin=1, vmax=1e3), rasterized=True)
        ax.plot([0, 3.4], [0, 3.4], color=INK_MUTED, lw=0.8, ls="--")
        r = np.corrcoef(d.teacher_log, d[col])[0, 1]
        ax.text(0.04, 0.96, f"{name}\n$r$ = {r:.2f}", transform=ax.transAxes, va="top", fontsize=7.5)
        if row == 1:
            ax.set_xlabel(r"Teacher target  $\ln(1 + 100\,\mathrm{MSE})$")
        panel_label(ax, pl, x=-0.12 if pl not in "AD" else -0.2)
    axes[row, 0].set_ylabel(ylab)
fig.colorbar(h[3], ax=axes, shrink=0.85, label="Images per bin")
save(fig, "fig_correlation_compare")

print("\nDone.")
