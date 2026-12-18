#!/usr/bin/env python
"""Do the wrapping activation types of a trained sparse student overflow on the evaluation images?  ``sparsepix`` env.

HGQ2 sizes the integer bits of its WRAP quantisers to the range seen in training.  train.py already adds one bit
(--headroom 1).  This script adds further bits to the saved model and reports, per step, the fraction of evaluation
images whose score changes (= images that still overflowed one step before) and the physics metrics.  With
--save N the model with N extra bits is written as {MODELS}/<run>_h<N> (weights, config, scores) for hls.py.

  $SPY headroom_check.py spf_p2_n128_c3 [--max 4] [--save 3]
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ["TF_USE_LEGACY_KERAS"] = "0"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))

import numpy as np  # noqa: E402

import distill_common as dc  # noqa: E402
import frontend as F  # noqa: E402
from model import ModelConfig, build_sparse  # noqa: E402

MODELS = Path("/nevis/riverside/data/sc5303/RAD/E2E4RAD/ubOpenV2/data/anomaly_model/sparse")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--max", type=int, default=4, help="extra integer bits to try")
    ap.add_argument("--save", type=int, default=None, help="write the model with this many extra bits")
    args = ap.parse_args()
    mdir = MODELS / args.run
    cfg = ModelConfig.load(mdir / "config.json")
    model = build_sparse(cfg)
    model.load_weights(mdir / "model.weights.h5")
    fe = cfg.front_end
    sc = np.load(mdir / "scores.npz")
    keys = list(dc.EVAL_SETS)
    t = {k: sc[f"t_{k}"] for k in keys}
    adc = {k: sc[f"adc_{k}"] for k in keys}
    x = {}
    for k, split in dc.EVAL_SETS.items():
        X = dc.load_split(split, mmap=True)[0]
        x[k] = fe.to_x(np.concatenate([fe.to_v(X[i:i + 8192]) for i in range(0, len(X), 8192)]))
    grown = [w for w in model.weights if "_iq/" in w.path and w.path.endswith("/i") and "conv1" not in w.path]
    prev, rows = None, []
    for extra in range(args.max + 1):
        if extra:
            for w in grown:
                w.assign(w + 1)
        s = {k: dc.predict(model, x[k]) for k in keys}
        m = dc.all_metrics(t, s, adc)
        row = {"extra_bits": extra, **{f"changed_{k}": float(np.mean(s[k] != prev[k])) if prev else None for k in keys},
               **{c: float(m[c]) for c in ("r_cosmic", "r_nue", "rho_cosmic", "eff1_bnb", "eff1_nue", "eff0p1_nue")}}
        rows.append(row)
        print(json.dumps(row), flush=True)
        prev = s
        if args.save == extra:
            out = MODELS / f"{args.run}_h{extra}"
            out.mkdir(exist_ok=True)
            model.save_weights(out / "model.weights.h5")
            shutil.copy(mdir / "config.json", out / "config.json")
            np.savez(out / "scores.npz", **{f"t_{k}": t[k] for k in keys}, **{f"s_{k}": s[k] for k in keys},
                     **{f"adc_{k}": adc[k] for k in keys}, **{f"nact_{k}": sc[f"nact_{k}"] for k in keys})
            (out / "headroom.json").write_text(json.dumps({"from": args.run, "extra_bits": extra, **row}, indent=1))
            print(f"saved {out}", flush=True)
    (mdir / "headroom_check.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
