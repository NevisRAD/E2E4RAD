#!/usr/bin/env python
"""Physics table and plot of the sparse-CNN study (``sc_root`` env).

Reads {MODELS}/summary.csv (train.py) and the Student-S / Student-L rows of the distillation summary
(distill_frozen.py), writes output/sparse_cnn/physics.{md,json,png}.
  /nevis/westside/data/sc5303/conda/envs/sc_root/bin/python summarize.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plotstyle as P  # noqa: E402

BASE = Path("/nevis/riverside/data/sc5303/RAD/E2E4RAD/ubOpenV2/data/anomaly_model")
OUT = HERE.parents[4] / "output" / "sparse_cnn"
REF = {"B_scale_qdeep_w1_d16_best_s0": "Student-S (paper)", "B_scale_qdeep_w1p5_d16_best_s0": "Student-L (paper)"}
COLS = ["r_cosmic", "r_nue", "rho_cosmic", "eff1_bnb", "eff1_nue", "eff0p1_nue", "agree1_nue", "eff1_nue_lowq"]


def family(r):
    if r["kind"] == "dense":
        return "dense, truncated input" if r["dense_nmax"] > 0 else "dense"
    return "sparse, wide fixed bits" if r["beta0"] == 0 else f"sparse, HGQ2 β={r['beta0']:g}"


def gate_a(r, s_ref):
    """Within 0.03 in r (cosmic) and within 2% absolute in the nue and BNB efficiency at 1% of Student-S."""
    return (r["r_cosmic"] >= s_ref["r_cosmic"] - 0.03 and r["eff1_nue"] >= s_ref["eff1_nue"] - 0.02
            and r["eff1_bnb"] >= s_ref["eff1_bnb"] - 0.02)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(BASE / "sparse" / "summary.csv")
    df["size"] = 64 // df["pool"]
    df["n_cut"] = df.apply(lambda r: r["nmax"] if r["kind"] == "sparse" else r["dense_nmax"], axis=1)
    df["family"] = df.apply(family, axis=1)
    ref = pd.read_csv(BASE / "distill" / "summary.csv")
    ref = ref[ref["run"].isin(REF)].drop_duplicates("run", keep="last")

    lines = ["| run | model | input | thr | N_max | cosmic / νe above N_max | weights | EBOPs | r cosmic | r νe | ρ cosmic | "
             "eff BNB @1% | eff νe @1% | eff νe @0.1% | agree νe @1% | eff νe low-q @1% | νe above N_max: eff (teacher) | "
             "gate A |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    s_ref = ref[ref["run"] == "B_scale_qdeep_w1_d16_best_s0"].iloc[0]

    def fmt(r, k):
        return f"{r[k]:.3f}" if k.startswith(("r_", "rho")) else f"{100 * r[k]:.1f}%"

    for _, r in ref.iterrows():
        lines.append(f"| {r['run']} | {REF[r['run']]} | 64×64 | 0 | – | – | {int(r['n_params'])} | | "
                     + " | ".join(fmt(r, k) for k in COLS) + " | | " + ("reference" if r["run"] == s_ref["run"] else "") + " |")
    order = {f: i for i, f in enumerate(["dense", "dense, truncated input", "sparse, wide fixed bits"]
                                        + sorted(f for f in df["family"].unique() if "HGQ2" in f))}
    df = df.sort_values(["family", "size", "thr", "n_cut", "run"], key=lambda s: s.map(order) if s.name == "family" else s,
                        ascending=[True, False, True, True, True])
    df["gate_a"] = df.apply(lambda r: bool(gate_a(r, s_ref)), axis=1)
    for _, r in df.iterrows():
        cut = f"{100 * r['frac_cut_cosmic']:.1f}% / {100 * r['frac_cut_nue']:.1f}%" if r["n_cut"] else "–"
        eb = f"{r['ebops']:,.0f}" if r["ebops"] == r["ebops"] else ""
        cutcol = (f"{100 * r['eff1_nue_cut']:.1f}% ({100 * r['eff1_nue_cut_teacher']:.1f}%)"
                  if r["n_cut"] and r["eff1_nue_cut"] == r["eff1_nue_cut"] else "")
        lines.append(f"| {r['run']} | {r['family']}, convs {r['convs'].replace(',', '/')} | {r['size']}×{r['size']} | "
                     f"{r['thr']:.0f} | {int(r['n_cut']) or '–'} | {cut} | {int(r['n_weights'])} | {eb} | "
                     + " | ".join(fmt(r, k) for k in COLS) + f" | {cutcol} | {'pass' if r['gate_a'] else 'fail'} |")
    # seed spread: runs named <base>_s<seed> next to <base>
    df["base"] = df["run"].str.replace(r"_s\d+$", "", regex=True)
    seeds = []
    for base, g in df.groupby("base"):
        if len(g) > 1:
            seeds.append(f"| {base} | {len(g)} | " + " | ".join(
                (f"{g[k].mean():.3f} ({g[k].min():.3f}–{g[k].max():.3f})" if k.startswith(("r_", "rho")) else
                 f"{100 * g[k].mean():.1f}% ({100 * g[k].min():.1f}–{100 * g[k].max():.1f})")
                for k in ("r_cosmic", "rho_cosmic", "eff1_bnb", "eff1_nue", "eff0p1_nue")) + " |")
    if seeds:
        lines += ["", "Seed spread, mean (min–max):", "",
                  "| run | seeds | r cosmic | ρ cosmic | eff BNB @1% | eff νe @1% | eff νe @0.1% |", "|---|---|---|---|---|---|---|"] + seeds
    (OUT / "physics.md").write_text("\n".join(lines) + "\n")
    (OUT / "physics.json").write_text(json.dumps(
        {"reference": ref.set_index("run")[COLS + ["n_params"]].to_dict("index"),
         "runs": df.set_index("run").drop(columns=["out"]).to_dict("index")}, indent=1, default=str))
    print("\n".join(lines))

    # ---- plot: teacher correlation and nue efficiency against the cell budget, one panel per input size
    plt = P.plt
    fams = [("dense", P.BLUE, "o"), ("dense, truncated input", P.ORANGE, "s"),
            ("sparse, wide fixed bits", P.AQUA, "^"), ("sparse, HGQ2 β=1e-08", P.VIOLET, "D")]
    df = df[df["seed"] == 0]
    sizes = [s for s in (64, 32, 16) if (df["size"] == s).any()]
    metrics = [("r_cosmic", "teacher correlation r, cosmic"), ("eff1_nue", r"$\nu_e$ efficiency at 1% cosmic acceptance")]
    fig, axes = plt.subplots(len(metrics), len(sizes), figsize=(3.6 * len(sizes), 5.6), sharey="row", squeeze=False)
    for i, (key, label) in enumerate(metrics):
        for j, size in enumerate(sizes):
            ax = axes[i][j]
            d = df[(df["size"] == size) & (df["thr"] == 0)]
            ax.axhline(s_ref[key], color=P.MUTED, lw=1, ls=(0, (4, 3)))
            for fam, col, mk in fams:
                g = d[d["family"] == fam]
                if fam == "dense":
                    for v in g[g["convs"] == "4,6,8,8"][key]:
                        ax.axhline(v, color=col, lw=2)
                    continue
                if fam.startswith("sparse"):
                    deep = g[(g["convs"] != "4,8") & (g["convs"] != "6,12")]
                    ax.plot(deep["n_cut"], deep[key], color=col, marker="*", ls="none", markeredgecolor=P.SURFACE,
                            markeredgewidth=0.8, markersize=13)
                    g = g[g["convs"] == "4,8"]
                else:
                    g = g[g["convs"] == "4,6,8,8"]
                g = g.sort_values("n_cut")
                ax.plot(g["n_cut"], g[key], color=col, marker=mk, markeredgecolor=P.SURFACE, markeredgewidth=1,
                        markersize=7)
            ax.set_xscale("log", base=2)
            ticks = sorted(set(int(x) for x in d["n_cut"] if x > 0))
            if ticks:
                ax.set_xticks(ticks, ticks)
                ax.set_xlim(ticks[0] / 1.3, ticks[-1] * 1.3)
            if i == 0:
                ax.set_title(f"{size}×{size} input")
            if i == len(metrics) - 1:
                ax.set_xlabel(r"cell budget $N_\mathrm{max}$")
            if j == 0:
                ax.set_ylabel(label)
    handles = [plt.Line2D([], [], color=P.MUTED, lw=1, ls=(0, (4, 3)), label="Student-S (paper, 64×64)"),
               plt.Line2D([], [], color=P.BLUE, lw=2, label="dense control at this input size")]
    handles += [plt.Line2D([], [], color=c, marker=m, lw=2, label=f + (", 2 convs" if f.startswith("sparse") else ""))
                for f, c, m in fams[1:]]
    handles.append(plt.Line2D([], [], color=P.MUTED, marker="*", ls="none", markersize=11, label="sparse, 3 or 4 convs"))
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("Student quality against input size and cell budget", x=0.01, ha="left", fontsize=11,
                 fontweight="bold", y=1.0)
    fig.tight_layout()
    fig.savefig(OUT / "physics.png")
    print(f"wrote {OUT}/physics.{{md,json,png}}")


if __name__ == "__main__":
    main()
