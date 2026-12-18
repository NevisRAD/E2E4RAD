#!/usr/bin/env python
"""Active cells per image after the front end, for every pooling and threshold (``sc_root`` env, CPU).

A sparse CNN computes on the first N_max active cells, so this table fixes the N_max needed per input.
Writes output/sparse_cnn/occupancy.{json,md,png}.
  /nevis/westside/data/sc5303/conda/envs/sc_root/bin/python occupancy.py
"""
import json
import os
import sys
from pathlib import Path

os.environ["TF_USE_LEGACY_KERAS"] = "0"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))

import numpy as np

import distill_common as dc
import frontend as F
import plotstyle as P

OUT = HERE.parents[4] / "output" / "sparse_cnn"
NS = (16, 24, 32, 48, 64, 96, 128, 192, 256)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    X = {k: np.asarray(dc.load_split(s, mmap=True)[0]) for k, s in dc.EVAL_SETS.items()}
    res, counts = {}, {}
    for pool in (1, 2, 4, 8):
        for thr in (0, 200, 500):
            fe = F.FrontEnd(pool=pool, thr=thr)
            for k, x in X.items():
                n = np.concatenate([F.n_active(fe.to_v(x[i:i + 8192])) for i in range(0, len(x), 8192)])
                counts[(pool, thr, k)] = n
                res[f"p{pool}_t{thr}_{k}"] = {
                    "pool": pool, "thr": thr, "sample": k, "cells": fe.shape[0] * fe.shape[1], "images": int(len(n)),
                    "median": float(np.median(n)), "p90": float(np.percentile(n, 90)),
                    "p99": float(np.percentile(n, 99)), "max": int(n.max()),
                    "frac_above": {str(N): float((n > N).mean()) for N in NS}}
    (OUT / "occupancy.json").write_text(json.dumps(res, indent=1))

    lines = ["Active cells per image (median / 99% / max) and the fraction of images above N_max.", "",
             "| input | threshold [ADC] | sample | median / 99% / max | occupancy (median) | "
             + " | ".join(f"> {N}" for N in NS) + " |", "|---|---|---|---|---|" + "---|" * len(NS)]
    for r in res.values():
        s = r["cells"] ** 0.5
        lines.append(f"| {s:.0f}×{s:.0f} | {r['thr']} | {r['sample']} | {r['median']:.0f} / {r['p99']:.0f} / {r['max']} | "
                     f"{100 * r['median'] / r['cells']:.1f}% | "
                     + " | ".join(f"{100 * r['frac_above'][str(N)]:.1f}%" for N in NS) + " |")
    (OUT / "occupancy.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    plt = P.plt
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.9), sharey=True)
    for ax, pool in zip(axes, (1, 2, 4, 8)):
        size = F.SIZE // pool
        grid = np.arange(1, min(size * size, 700) + 1)
        for k in X:
            n = np.sort(counts[(pool, 0, k)])
            frac = 1.0 - np.searchsorted(n, grid, side="right") / len(n)
            ax.plot(grid, np.maximum(frac, 1e-5), color=P.SAMPLE[k], label=P.SAMPLE_LABEL[k])
        ax.axhline(0.01, color=P.MUTED, lw=0.8, ls=(0, (4, 3)))
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 1.3)
        ax.set_xlim(4, 700)
        ax.set_xticks([8, 16, 32, 64, 128, 256, 512], [8, 16, 32, 64, 128, 256, 512])
        ax.set_title(f"{size}×{size} input")
        ax.set_xlabel(r"cell budget $N_\mathrm{max}$")
    axes[0].set_ylabel(r"fraction of images above $N_\mathrm{max}$")
    axes[0].text(5, 0.012, "1%", color=P.MUTED, fontsize=8, va="bottom")
    axes[-1].legend(loc="upper right")
    fig.suptitle("Images truncated by the cell budget, per input pooling (no extra threshold)", x=0.01, ha="left",
                 fontsize=11, fontweight="bold", y=1.04)
    fig.savefig(OUT / "occupancy.png")
    print(f"wrote {OUT}/occupancy.{{json,md,png}}")


if __name__ == "__main__":
    main()
