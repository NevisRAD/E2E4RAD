#!/usr/bin/env python
"""Firmware cost map of the sparse student against the cell budget (``sc_root`` env).

Reads output/sparse_cnn/synth.json (cleo/collect.py), writes output/sparse_cnn/costmap.png.
  /nevis/westside/data/sc5303/conda/envs/sc_root/bin/python costplot.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plotstyle as P  # noqa: E402

OUT = HERE.parents[4] / "output" / "sparse_cnn"
SIZE_COL = {16: P.BLUE, 32: P.ORANGE, 64: P.AQUA}


def main():
    d = json.loads((OUT / "synth.json").read_text())
    ref = d["dense_reference"]
    dense = {v.get("size", 64): v for k, v in ref.items() if "Student-L" not in k}
    cm = {}
    for name, r in d["designs"].items():
        if name.startswith("cm_") and "lut" in r:
            cm.setdefault(64 // r["model"]["fe"]["pool"], []).append(r)
    for v in cm.values():
        v.sort(key=lambda r: r["model"]["n_max"])
    plt = P.plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 4.0))

    # ---- LUTs: the same within 3% for the three input sizes, so one line (32x32 input)
    r32 = cm[32]
    n = [r["model"]["n_max"] for r in r32]
    a.plot(n, [r["lut"] / 1e3 for r in r32], color=P.INK2, marker="o", markeredgecolor=P.SURFACE, markersize=7,
           label="sparse student, all layers")
    a.plot(n, [r["lut_no_dense"] / 1e3 for r in r32], color=P.VIOLET, marker="s", markeredgecolor=P.SURFACE,
           markersize=7, label="sparse layers only (without the dense head)")
    a.axhline(dense[64]["lut"] / 1e3, color=P.MUTED, lw=1.2, ls=(0, (4, 3)))
    a.text(n[-1] * 1.25, dense[64]["lut"] / 1e3 - 8, "dense student, 64k–67k at any input size", ha="right", va="top",
           color=P.INK2, fontsize=8)
    a.axhline(432, color=P.RED, lw=1.2, ls=(0, (1, 2)))
    a.text(n[0] / 1.25, 432 - 8, "one SLR of the U250", ha="left", va="top", color=P.INK2, fontsize=8)
    a.set_xscale("log", base=2)
    a.set_xticks(n, n)
    a.set_xlim(n[0] / 1.3, n[-1] * 1.3)
    a.set_ylim(0, 480)
    a.set_xlabel(r"cell budget $N_\mathrm{max}$")
    a.set_ylabel("LUT [thousands], C synthesis")
    a.set_title("Logic grows in proportion to the cell budget")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)

    # ---- latency, one colour per input size; dashed = dense student on the same input
    for size in sorted(cm):
        rs = cm[size]
        x = [r["model"]["n_max"] for r in rs]
        b.plot(x, [r["latency_max"] for r in rs], color=SIZE_COL[size], marker="o", markeredgecolor=P.SURFACE,
               markersize=7, label=f"sparse, {size}×{size} input")
        b.axhline(dense[size]["latency_max"], color=SIZE_COL[size], lw=1.2, ls=(0, (4, 3)))
        left = size == 64      # the 64x64 sparse line crosses its dense line on the right
        b.text(13 if left else 138, dense[size]["latency_max"] * 1.06, f"dense {size}×{size}",
               ha="left" if left else "right", va="bottom", color=P.INK2, fontsize=8)
    b.set_xscale("log", base=2)
    b.set_yscale("log")
    b.set_xticks(n, n)
    b.set_xlim(n[0] / 1.3, n[-1] * 1.3)
    b.set_xlabel(r"cell budget $N_\mathrm{max}$")
    b.set_ylabel("latency [clock cycles]")
    b.set_title("Latency against the dense student on the same input (dashed)")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
    fig.suptitle("Sparse student in firmware: random weights, serialised design, 5 ns target", x=0.01, ha="left",
                 fontsize=11, fontweight="bold", y=1.0)
    fig.tight_layout()
    fig.savefig(OUT / "costmap.png")
    print(f"wrote {OUT / 'costmap.png'}")


if __name__ == "__main__":
    main()
