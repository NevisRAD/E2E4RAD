#!/usr/bin/env python
"""Table of the C-synthesis reports of the sparse-student hls4ml designs (cleo/synth.sh + cleo/fetch.sh).

Reads <designs>/<name>/reports/myproject_csynth.xml (+ the per-module reports) and design.json, writes
output/sparse_cnn/synth.json and synth.md.  LUT and DSP are compared with one SLR of the U250 (432k LUT, 3,072 DSP)
and with the deployed dense students (C synthesis of the kernel, same 5 ns target; parse_qdeep.txt and
code/parse.py on cleopatra for the pooled-input rows).
Any python with the standard library.

  python cleo/collect.py [--designs cm_p2_n64 ...] [--modules]
"""
import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

DESIGNS = Path("/nevis/riverside/data/sc5303/RAD/E2E4RAD/scratch/sparse_designs")
OUT = Path(__file__).resolve().parents[6] / "output" / "sparse_cnn"
SLR_LUT, SLR_DSP = 432_000, 3_072
DENSE = {   # data/E2E4RAD/logs/fpga_cost/qdeep/parse_qdeep.txt (C synthesis, 64x64 input, io_stream)
    "Student-S (dense 64×64)": dict(lut=66_929, ff=54_687, dsp=350, bram_18k=151, latency_max=13_151, ii_max=13_071),
    "Student-L (dense 64×64)": dict(lut=89_939, ff=85_298, dsp=527, bram_18k=211, latency_max=13_151, ii_max=13_072),
    # Student-S layers and weights on a pooled input (cleo/gen_dense_pooled.py; cost only, the weights are the 64x64 ones)
    "Student-S layers, dense 32×32": dict(lut=65_882, ff=52_708, dsp=350, bram_18k=127, latency_max=3_551, ii_max=3_471,
                                          size=32, weights="Student-S"),
    "Student-S layers, dense 16×16": dict(lut=63_813, ff=52_640, dsp=350, bram_18k=87, latency_max=1_091, ii_max=975,
                                          size=16, weights="Student-S"),
}


def read(xml):
    r = ET.parse(xml).getroot()

    def g(path, cast=float):
        e = r.find(path)
        try:
            return cast(e.text)
        except (AttributeError, ValueError, TypeError):
            return None

    lat = "PerformanceEstimates/SummaryOfOverallLatency/"
    res = "AreaEstimates/Resources/"
    return {"clock_ns": g("PerformanceEstimates/SummaryOfTimingAnalysis/EstimatedClockPeriod"),
            "latency_min": g(lat + "Best-caseLatency", int), "latency_max": g(lat + "Worst-caseLatency", int),
            "ii_min": g(lat + "Interval-min", int), "ii_max": g(lat + "Interval-max", int),
            **{k.lower(): g(res + k, int) for k in ("LUT", "FF", "DSP", "BRAM_18K", "URAM")}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--designs", nargs="*", default=None)
    ap.add_argument("--dir", type=Path, default=DESIGNS)
    ap.add_argument("--modules", action="store_true", help="also print the per-module table of every design")
    args = ap.parse_args()
    names = args.designs or sorted(p.parent.name for p in args.dir.glob("*/synth.done"))   # includes timeouts
    res = {}
    lines = ["| design | input | N_max | convs | weights | knobs | latency [cycles] | µs @ 200 MHz | clock est. [ns] | "
             "LUT (of SLR) | FF | DSP (of SLR) | BRAM18 | LUT / DSP without the dense layers | HLS time |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, d in DENSE.items():
        lines.append(f"| {n} | {d.get('size', 64)}×{d.get('size', 64)} | – | 4 | {d.get('weights', '')} | deployed RF mix | {d['latency_max']:,} | {d['latency_max'] * 5e-3:.1f} | 3.65 | "
                     f"{d['lut']:,} ({100 * d['lut'] / SLR_LUT:.0f}%) | {d['ff']:,} | "
                     f"{d['dsp']} ({100 * d['dsp'] / SLR_DSP:.0f}%) | {d['bram_18k']} | | |")
    for n in names:
        d = args.dir / n
        top = d / "reports" / "myproject_csynth.xml"
        meta = json.loads((d / "design.json").read_text()) if (d / "design.json").exists() else {}
        mc = meta.get("model", {})
        size = 64 // mc.get("fe", {}).get("pool", 1)
        k = meta.get("knobs") or {}
        ks = " ".join(filter(None, [k.get("reduce"), f"ppf {k.get('ppf')}", f"fpf {k.get('fpf')}", f"cpf {k.get('cpf')}",
                                    f"rf {k['rf']}" if k.get("rf") else "",
                                    "sequential" if k.get("pipeline_style") == "none" else k.get("pipeline_style", "")]))
        head = (f"| {n} | {size}×{size} | {mc.get('n_max')} | {'/'.join(str(c) for c in mc.get('convs', []))} | "
                f"{'random' if meta.get('random') else 'trained'} | {ks.replace(chr(39), '')} |")
        done = (d / "synth.done").read_text().split() if (d / "synth.done").exists() else []
        secs = int(done[3]) if len(done) > 3 else None
        if not top.exists():
            why = "timed out" if done[1:2] == ["124"] else "no report (" + " ".join(done[:2]) + ")"
            res[n] = {"failed": " ".join(done), "seconds": secs, "knobs": k, "model": mc}
            lines.append(f"{head} {why} | | | | | | | | > {secs} s |")
            continue
        r = read(top)
        r.update(seconds=secs, knobs=k, model=mc, random=meta.get("random"),
                 modules={p.name[:-len("_csynth.xml")]: read(p) for p in sorted((d / "reports").glob("*_csynth.xml"))
                          if p != top})
        dense = [v for m, v in r["modules"].items() if m.startswith("dense_")]   # dense1 and output
        r["lut_no_dense"] = r["lut"] - sum(v["lut"] or 0 for v in dense)
        r["dsp_no_dense"] = r["dsp"] - sum(v["dsp"] or 0 for v in dense)
        res[n] = r
        lat = r["latency_max"]
        lines.append(f"{head} {lat:,} | {lat * 5e-3:.1f} | {r['clock_ns']} | {r['lut']:,} ({100 * r['lut'] / SLR_LUT:.0f}%) | "
                     f"{r['ff']:,} | {r['dsp']} ({100 * r['dsp'] / SLR_DSP:.0f}%) | {r['bram_18k']} | "
                     f"{r['lut_no_dense']:,} / {r['dsp_no_dense']} | {secs} s |")
        if args.modules:
            print(f"--- {n}")
            for m, v in sorted(r["modules"].items(), key=lambda kv: -(kv[1]["lut"] or 0))[:12]:
                print(f"   {m[:80]:80s} lat {v['latency_max']} LUT {v['lut']} FF {v['ff']} DSP {v['dsp']}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "synth.json").write_text(json.dumps({"dense_reference": DENSE, "designs": res}, indent=1))
    (OUT / "synth.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
