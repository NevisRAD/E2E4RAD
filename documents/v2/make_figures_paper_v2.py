"""make_figures_paper_v2.py

Paper figures for the v2 manuscript, with both redistilled Students (QDeep w1 and w1.5,
best recipe, distilled from the frozen Teacher). Same style, panel layout and binning as
make_figures_v2.py / make_frontiers_figures.py; the single-Student figures from
make_figures_v2.py (STUDENT_V2=...) remain available as per-Student checks.

Inputs (manannan):
    E2E4RAD/data/scores_v2_fpga.csv     (merge_fpga_v2.py)
    student_qkeras/training.log                        (Teacher co-learning history)
    distill/<run>/history.csv                          (Student distillation histories)
Outputs: E2E4RAD/documents/manuscript/plots/frontiers_v2/fig_*.{pdf,tif}

Usage (sc_root env):  python make_figures_paper_v2.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from sklearn.model_selection import train_test_split

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
D          = "/nevis/riverside/data/sc5303/RAD/E2E4RAD"
CSV_PATH   = f"{D}/data/scores_v2_fpga.csv"
LOG_PATH   = f"{D}/ubOpenV2/data/anomaly_model/student_qkeras/training.log"
DISTILL    = f"{D}/ubOpenV2/data/anomaly_model/distill"
RAD_SCORES = f"{D}/ubOpenV2/data/anomaly_model/student_qkeras/rad_scores"
OUT_DIR    = "/nevis/riverside/share/sc5303/RAD/code/E2E4RAD/documents/manuscript/plots/frontiers_v2"
os.makedirs(OUT_DIR, exist_ok=True)

Y_SCALE = 100          # Student target = log(1 + Y_SCALE * Teacher MSE)

# Students: tag, label, run, color
STUDENTS = [
    ("qdeep_w1",   "Student-S", "B_scale_qdeep_w1_d16_best_s0",   "#199e70"),
    ("qdeep_w1p5", "Student-L", "B_scale_qdeep_w1p5_d16_best_s0", "#eb6834"),
]
LABEL = {t: l for t, l, *_ in STUDENTS}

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

# Scores in the performance figures: column, label, color, linestyle
MODELS = [
    ("raw_adc_sum",     "Raw ADC sum",         "#8a8984", ":"),
    ("norm_adc_sum",    "Normalized ADC sum",  "#8a8984", "--"),
    ("teacher_score",   "Teacher",             "#2a78d6", "-"),
    ("fpga_qdeep_w1",   "Student-S (FPGA)",    "#199e70", "-"),
    ("fpga_qdeep_w1p5", "Student-L (FPGA)",    "#eb6834", "-"),
]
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


def eff_misid(b, s):
    from sklearn.metrics import precision_recall_curve
    y = np.r_[np.ones(len(s)), np.zeros(len(b))]
    p, r, _ = precision_recall_curve(y, np.r_[s, b])
    return r, 1 - p


# ─────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────
df = pd.read_csv(CSV_PATH)
nue_all = df[df.label == 2].reset_index(drop=True)
_, idx_eval = train_test_split(np.arange(len(nue_all)), test_size=0.5, random_state=42)
nue = nue_all.loc[np.sort(idx_eval)].copy()
bg, bnb = df[df.label == 0].copy(), df[df.label == 1].copy()
samples = {0: bg, 1: bnb, 2: nue}
for d in samples.values():
    d["teacher_log"] = np.log1p(Y_SCALE * d.teacher_score)
print(f"bg {len(bg)}  bnb {len(bnb)}  nue held-out {len(nue)} (of {len(nue_all)})")


# ─────────────────────────────────────────────
# FIGURE: input examples (unchanged)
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
# FIGURE: training history. (A) Teacher co-learning, (B) Student distillation
# ─────────────────────────────────────────────
log = pd.read_csv(LOG_PATH)
best = int(log.loc[log.teacher_val.idxmin(), "epoch"])
fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, 60 * MM), constrained_layout=True)
a1.plot(log.epoch, log.teacher_bg, color="#2a78d6", label="Cosmic reconstruction (train)")
a1.plot(log.epoch, log.teacher_val, color="#2a78d6", ls="--", label="Cosmic reconstruction (validation)")
a1.plot(log.epoch, log.teacher_oe, color="#d55181", label="Outlier-exposure margin term (train)")
a1.set_ylabel("Teacher loss")
a1.set_ylim(0, 0.03)
a1.axvline(best, color=INK_MUTED, lw=0.8, ls=":")
a1.set_xlim(1, log.epoch.max())
for tag, lbl, run, c in STUDENTS:
    h = pd.read_csv(f"{DISTILL}/{run}/history.csv")
    b = int(h.loc[h.sel.idxmax(), "epoch"])
    a2.plot(h.epoch, h.rho_val, color=c, lw=1.0, label=f"{lbl}, cosmic validation")
    a2.plot(h.epoch, h.rho_oe_val, color=c, lw=1.0, ls="--", label=f"{lbl}, OE validation")
    a2.axvline(b, color=c, lw=0.8, ls=":")
    print(f"  {lbl}: best epoch {b}, selection metric {h.sel.max():.3f}")
a2.set_ylabel(r"Student–Teacher Spearman $\rho$")
a2.set_ylim(0.5, 1.0)
a2.set_xlim(1, 600)
for ax, pl in ((a1, "A"), (a2, "B")):
    ax.set_xlabel("Epoch")
    ax.grid(True)
    ax.legend(frameon=False, loc="upper right" if ax is a1 else "lower right")
    panel_label(ax, pl)
save(fig, "fig_training")
print(f"  best teacher epoch: {best} of {log.epoch.max()}")


# ─────────────────────────────────────────────
# FIGURE: Teacher-Student correlation (rows: Students, cols: samples)
# ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(FULL_W, 115 * MM), sharex=True, sharey=True,
                         constrained_layout=True)
edges = np.linspace(0, 3.4, 69)
for row, (tag, lbl, _, _) in enumerate(STUDENTS):
    for ax, (lab, name, _), pl in zip(axes[row], CLASSES, ("ABC", "DEF")[row]):
        d = samples[lab]
        h = ax.hist2d(d.teacher_log, d[f"student_{tag}"], bins=[edges, edges],
                      cmap="Blues", norm=LogNorm(vmin=1, vmax=1e3), rasterized=True)
        ax.plot([0, 3.4], [0, 3.4], color=INK_MUTED, lw=0.8, ls="--")
        r = np.corrcoef(d.teacher_log, d[f"student_{tag}"])[0, 1]
        ax.text(0.04, 0.96, f"{name}\n$n$ = {len(d):,}\n$r$ = {r:.2f}", transform=ax.transAxes,
                va="top", fontsize=7.5)
        if row == 1:
            ax.set_xlabel(r"Teacher target  $\ln(1 + 100\,\mathrm{MSE})$")
        panel_label(ax, pl, x=-0.12 if pl not in "AD" else -0.2)
        print(f"  T-S correlation {lbl} {name}: r={r:.3f}")
    axes[row, 0].set_ylabel(f"{lbl} output (Python)")
fig.colorbar(h[3], ax=axes, shrink=0.85, label="Images per bin")
save(fig, "fig_correlation")


# ─────────────────────────────────────────────
# FIGURE: anomaly-score distributions (Teacher, FPGA Student-S, FPGA Student-L)
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 60 * MM), sharey=True, constrained_layout=True)
bins = np.linspace(0, 3.4, 69)
for ax, col, xl in zip(axes, ("teacher_log", "fpga_qdeep_w1", "fpga_qdeep_w1p5"),
                       (r"Teacher score  $\ln(1 + 100\,\mathrm{MSE})$",
                        "Student-S score (FPGA)", "Student-L score (FPGA)")):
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
axes[0].set_ylabel("Normalized density")
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="outside upper center", ncol=3)
for ax, pl in zip(axes, "ABC"):
    panel_label(ax, pl, x=-0.2 if pl == "A" else -0.08)
save(fig, "fig_scores")


# ─────────────────────────────────────────────
# FIGURE: performance (rows: nu_e, BNB; cols: eff vs mis-id, eff vs bg acceptance)
# ─────────────────────────────────────────────
from sklearn.metrics import roc_curve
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
for col, lbl, c, ls in MODELS[1:]:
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
# FIGURE: Python vs HLS C-sim vs FPGA, both Students
# (A) FPGA vs Python Student-L; (B, C) output differences for Student-S and Student-L
# ─────────────────────────────────────────────
allp = pd.concat([bg, bnb, nue])
fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 60 * MM), constrained_layout=True)
e = np.linspace(0, 3.2, 81)
h = axes[0].hist2d(allp.student_qdeep_w1p5, allp.fpga_qdeep_w1p5, bins=[e, e], cmap="Blues",
                   norm=LogNorm(vmin=1, vmax=3e3), rasterized=True)
axes[0].plot([0, 3.2], [0, 3.2], color=INK_MUTED, lw=0.8, ls="--")
axes[0].set_xlabel("Student-L output (Python)")
axes[0].set_ylabel("Student-L output (FPGA)")
fig.colorbar(h[3], ax=axes[0], label="Images per bin")
db = np.linspace(-0.01, 0.01, 81)
for ax, (tag, lbl, _, _) in zip(axes[1:], STUDENTS):
    for (lab, name, c) in CLASSES:
        d = samples[lab]
        ax.hist(d[f"fpga_{tag}"] - d[f"student_{tag}"], bins=db, histtype="step", color=c, lw=1.2,
                density=True, label=f"FPGA $-$ Python, {name}")
    ax.hist(allp[f"fpga_{tag}"] - allp[f"csim_{tag}"], bins=db, histtype="stepfilled", color="#2a78d6",
            alpha=0.25, density=True, label="FPGA $-$ HLS C-sim, all")
    ax.set_yscale("log")
    ax.set_ylim(1e-1, 3e4)
    ax.set_xlabel(f"{lbl} output difference")
    ax.set_ylabel("Normalized density")
    dfp = allp[f"fpga_{tag}"] - allp[f"student_{tag}"]
    dfc = allp[f"fpga_{tag}"] - allp[f"csim_{tag}"]
    print(f"  {lbl} FPGA-Python: mean {dfp.mean():.4f}  max {dfp.abs().max():.4f}"
          f"  r={np.corrcoef(allp[f'fpga_{tag}'], allp[f'student_{tag}'])[0,1]:.6f};"
          f"  FPGA-C-sim max {dfc.abs().max():.2e}")
axes[1].legend(frameon=False, loc="upper left", fontsize=6.5)
for ax, pl in zip(axes, "ABC"):
    panel_label(ax, pl, x=-0.22)
save(fig, "fig_hls_agreement")

print("\nDone.")
