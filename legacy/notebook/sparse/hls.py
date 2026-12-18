#!/usr/bin/env python
"""hls4ml project of a sparse student (Vitis backend, io_parallel) and its C-simulation check.  ``sparsepix`` env.

Two uses:
  trained model     --tag <tag>             rebuilds {MODELS}/<tag> (train.py), C-sim against Keras on the test sets
  cost map          --random --pool 2 --nmax 64 [--convs 4,8 --pools 2,4]   untrained model of that shape; the
                    weights are random and the bit widths are the initial ones (8-bit weights, 12-bit activations),
                    so the numbers bound the cost of a trained model from above.

Writes {DESIGNS}/<name>/ with the hls4ml project, design.json (model config, knobs, C-sim check) and, for a trained
model, tb_v.npy / tb_keras.npy / tb_csim.npy.

Knobs (latency against LUTs; the output does not change).  The defaults are the serialised sequential design that
routed on the U250 in the Genesis work:
  --reduce stream|tree          input reduction: one cell per cycle (default) or a combinational tree
  --ppf / --fpf / --cpf N       PixelParallelFactor (convs, pools), FiltParallelFactor (convs), ChanParallelFactor (pools)
  --flat-pf N                   ParallelFactor of the sparse flatten
  --rf dense1=4,...             ReuseFactor of the dense layers
  --pipeline-style none         layers one after the other, no DATAFLOW (default); dataflow = hls4ml default

  SPY=/nevis/riverside/data/sc5303/conda_environments/envs/sparsepix/bin/python
  $SPY hls.py --random --pool 2 --nmax 64 --name cm_p2_n64
  $SPY hls.py --tag sp_p2_n64 --n-csim 0
C synthesis: cleo/synth.sh <name> ...
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["TF_USE_LEGACY_KERAS"] = "0"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))

import hls4ml  # noqa: E402
import keras  # noqa: E402
import numpy as np  # noqa: E402

import frontend as F  # noqa: E402
from hlsfix import patch_project, set_sequential, widen_pool_accum  # noqa: E402
from model import ModelConfig, build_sparse, register_hls4ml  # noqa: E402

BASE = Path("/nevis/riverside/data/sc5303/RAD/E2E4RAD")
MODELS = BASE / "ubOpenV2/data/anomaly_model/sparse"
DESIGNS = BASE / "scratch/sparse_designs"
PART = "xcu250-figd2104-2L-e"


def kv(s):
    return {k: int(v) for k, v in (p.split("=") for p in s.split(","))} if s else {}


def ints(s):
    return tuple(int(x) for x in s.split(","))


def test_images(n):
    """v (integer) test images are made by the caller's front end; returns the 64x64 normalised images."""
    import distill_common as dc
    xs = []
    for split in dc.EVAL_SETS.values():
        X = dc.load_split(split, mmap=True)[0]
        xs.append(np.asarray(X[:n] if n else X))
    return np.concatenate(xs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default=None, help="trained model in MODELS")
    ap.add_argument("--random", action="store_true", help="untrained model from --pool/--nmax/--convs/--pools")
    ap.add_argument("--name", default=None, help="design name (default: the tag)")
    ap.add_argument("--out", type=Path, default=DESIGNS)
    ap.add_argument("--pool", type=int, default=2)
    ap.add_argument("--nmax", type=int, default=64)
    ap.add_argument("--convs", default="4,8")
    ap.add_argument("--pools", default=None, help="default: 2 after conv1, then down to a 4x4 map")
    ap.add_argument("--fc", type=int, default=16)
    ap.add_argument("--pool-op", default="avg", choices=("avg", "max"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reduce", default="stream", choices=("tree", "stream"))
    ap.add_argument("--ppf", type=int, default=1)
    ap.add_argument("--fpf", type=int, default=1)
    ap.add_argument("--cpf", type=int, default=1)
    ap.add_argument("--flat-pf", type=int, default=1)
    ap.add_argument("--rf", default="")
    ap.add_argument("--pipeline-style", default="none", choices=("dataflow", "pipeline", "auto", "none"))
    ap.add_argument("--clock", type=float, default=5.0, help="ns; the dense students were synthesised at 5 ns")
    ap.add_argument("--n-csim", type=int, default=1000, help="test images per sample in the C-sim check (0: all)")
    args = ap.parse_args()
    assert bool(args.tag) != args.random, "give --tag or --random"

    register_hls4ml()
    if args.random:
        keras.utils.set_random_seed(args.seed)
        convs = ints(args.convs)
        size = F.SIZE // args.pool
        pools = ints(args.pools) if args.pools else (2,) * (len(convs) - 1) + (size // 2 ** (len(convs) - 1) // 4,)
        cfg = ModelConfig(kind="sparse", fe=F.FrontEnd(pool=args.pool).asdict(), n_max=args.nmax, convs=convs,
                          pools=pools, fc=args.fc, pool_op=args.pool_op, beta0=0.0)
        model = build_sparse(cfg)
        for w in model.trainable_weights:        # zero-initialised sparse biases would be optimised away
            if w.path.endswith("sparse_bias"):
                w.assign(np.random.default_rng(args.seed).normal(0, 0.1, w.shape))
    else:
        mdir = MODELS / args.tag
        cfg = ModelConfig.load(mdir / "config.json")
        assert cfg.kind == "sparse", "hls.py converts sparse students only"
        model = build_sparse(cfg)
        model.load_weights(mdir / "model.weights.h5")
    fe = cfg.front_end
    name = args.name or args.tag
    out = args.out / name
    out.mkdir(parents=True, exist_ok=True)

    hc = hls4ml.utils.config_from_keras_model(model, granularity="name", backend="Vitis")
    if args.pipeline_style != "auto":   # "none": written as dataflow, the pragma is removed below
        hc.setdefault("Model", {})["PipelineStyle"] = "dataflow" if args.pipeline_style == "none" else args.pipeline_style
    ln = hc["LayerName"]
    ln.setdefault("input_reduce", {})["Variant"] = args.reduce
    nconv = len(cfg.convs)
    for k in range(1, nconv + 1):
        ln.setdefault(f"conv{k}", {}).update(PixelParallelFactor=min(args.ppf, cfg.n_max),
                                             FiltParallelFactor=min(args.fpf, cfg.convs[k - 1]))
        ln.setdefault(f"pool{k}", {}).update(PixelParallelFactor=min(args.ppf, cfg.n_max),
                                             ChanParallelFactor=min(args.cpf, cfg.convs[k - 1]))
    ln.setdefault("flatten", {})["ParallelFactor"] = args.flat_pf
    for layer, val in kv(args.rf).items():
        ln.setdefault(layer, {})["ReuseFactor"] = val

    t0 = time.time()
    hm = hls4ml.converters.convert_from_keras_model(model, hls_config=hc, output_dir=str(out), backend="Vitis",
                                                    part=PART, io_type="io_parallel", clock_period=args.clock)
    hm.write()
    patched = patch_project(out)     # RTL fix of sparse_input_reduce_stream; compile() would rewrite the project
    widened = widen_pool_accum(out, cfg.pools) if cfg.pool_op == "avg" else 0   # window sum must not wrap
    if args.pipeline_style == "none":
        set_sequential(out)
    hm._compile()
    print(f"converted and compiled in {time.time() - t0:.0f} s -> {out} (stream fix applied: {patched}, "
          f"pool accumulators widened: {widened})", flush=True)

    # ---- C-sim against Keras (integer inputs v, x = v * 2^-bits)
    if args.random:
        v = fe.to_v(test_images(100))
    else:
        v = fe.to_v(test_images(args.n_csim))
    x = fe.to_x(v)
    yk = np.asarray(model.predict(x, batch_size=1024, verbose=0)).reshape(len(x), -1)
    yh = np.asarray(hm.predict(np.ascontiguousarray(x))).reshape(yk.shape)
    d = np.abs(yk - yh)
    na = F.n_active(v)
    check = {"images": int(len(x)), "max_abs_diff": float(d.max()), "images_exact": float((d.max(1) == 0).mean()),
             "images_above_nmax": float((na > cfg.n_max).mean())}
    print("C-sim vs Keras:", json.dumps(check), flush=True)
    if not args.random:
        np.save(out / "tb_v.npy", v)
        np.save(out / "tb_keras.npy", yk)
        np.save(out / "tb_csim.npy", yh)

    types = {n: str(layer.get_output_variable().type.precision) for n, layer in hm.graph.items()}
    (out / "design.json").write_text(json.dumps(
        {"name": name, "tag": args.tag, "random": args.random, "model": json.loads(json.dumps(cfg.__dict__)),
         "n_params": int(model.count_params()),
         "knobs": {"reduce": args.reduce, "ppf": args.ppf, "fpf": args.fpf, "cpf": args.cpf, "flat_pf": args.flat_pf,
                   "rf": kv(args.rf), "pipeline_style": args.pipeline_style, "clock_ns": args.clock},
         "hls4ml": hls4ml.__version__, "pool_accum_widened": widened, "part": PART, "output_types": types, "csim_vs_keras": check}, indent=1))
    print(f"wrote {out / 'design.json'}")


if __name__ == "__main__":
    main()
