"""Parse Vitis HLS csynth reports of cost-model designs (run on cleopatra host, plain python3).
  python3 parse.py [design ...]   -> prints CSV rows; per-layer DSP/LUT breakdown with -v
"""
import glob, json, os, re, sys

ROOT = "/mnt/storage1/RAD/E2E4RAD/cost_model/designs"


def rpt_dir(d):
    return os.path.join(d, "build_hw_rel/xo/myproject_kernel/kernel_wrapper/kernel_wrapper/solution/syn/report")


def total_row(txt):
    m = re.search(r"\|Total\s*\|\s*(\d+)\|\s*(\d+)\|\s*(\d+)\|\s*(\d+)\|\s*(\d+)\|", txt)
    return dict(zip(["BRAM18", "DSP", "FF", "LUT", "URAM"], map(int, m.groups()))) if m else {}


def parse(d):
    name = os.path.basename(d)
    r = {"design": name}
    try:
        meta = json.load(open(os.path.join(d, "design_meta.json")))
        r["mult"] = meta["multipliers"]
        r["params"] = meta["params"]
    except Exception:
        pass
    rd = rpt_dir(d)
    kw = os.path.join(d, "build_hw_rel/xo/reports/myproject_kernel/hls_reports/kernel_wrapper_csynth.rpt")
    if not os.path.exists(kw):
        kw = os.path.join(rd, "kernel_wrapper_csynth.rpt")  # csynth done, v++ export still running
    if not os.path.exists(kw):
        r["status"] = "no_report"
        return r, {}
    t = open(kw).read()
    r.update({k: v for k, v in total_row(t).items()})
    m = re.search(r"\|ap_clk\s*\|\s*([\d.]+) ns\|\s*([\d.]+) ns\|", t)
    if m:
        r["clk_est_ns"] = float(m.group(2))
    m = re.search(r"\|dataflow_in_loop\S*\s*\|\S+\s*\|\s*(\d+)\|\s*(\d+)\|.*?\|\s*(\d+)\|\s*(\d+)\|\s*dataflow\|", t)
    if m:
        r["latency"] = int(m.group(2))
        r["II"] = int(m.group(4))
    # myproject (NN core only)
    mp = os.path.join(rd, "myproject_csynth.rpt")
    layers = {}
    if os.path.exists(mp):
        t2 = open(mp).read()
        tot = total_row(t2[t2.find("Utilization Estimates"):])
        r["core_DSP"], r["core_LUT"], r["core_FF"], r["core_BRAM18"] = tot.get("DSP"), tot.get("LUT"), tot.get("FF"), tot.get("BRAM18")
        m = re.search(r"Latency \(cycles\).*?\n.*?\n.*?\n\s*\|\s*(\d+)\|\s*(\d+)\|.*?\|\s*(\d+)\|\s*(\d+)\|", t2, re.S)
        if m:
            r["core_latency"], r["core_II"] = int(m.group(2)), int(m.group(4))
        ut = t2[t2.find("== Utilization Estimates"):]
        sec = ut[ut.find("+ Detail:"):]
        sec = sec[:sec.find("* DSP:")]
        for line in sec.splitlines():
            f = [x.strip() for x in line.split("|")]
            if len(f) >= 8 and f[1].endswith("_U0"):
                layers[f[1]] = dict(BRAM18=int(f[3]), DSP=int(f[4]), FF=int(f[5]), LUT=int(f[6]))
        # per-instance latency/II
        lat = t2[t2.find("+ Latency:"):t2.find("== Utilization")]
        for line in lat.splitlines():
            f = [x.strip() for x in line.split("|")]
            if len(f) >= 10 and f[1].endswith("_U0") and f[1] in layers:
                try:
                    layers[f[1]]["lat"] = int(f[4])
                    layers[f[1]]["II"] = int(f[8])
                except ValueError:
                    layers[f[1]]["lat"] = f[4]
                    layers[f[1]]["II"] = f[8]
    r["status"] = "ok" if "DSP" in r else "parse_fail"
    return r, layers


COLS = ["design", "params", "mult", "DSP", "LUT", "FF", "BRAM18", "latency", "II", "clk_est_ns",
        "core_DSP", "core_LUT", "core_FF", "core_BRAM18", "core_latency", "core_II", "status"]

if __name__ == "__main__":
    verbose = "-v" in sys.argv
    args = [a for a in sys.argv[1:] if a != "-v"]
    ds = [os.path.join(ROOT, a) for a in args] if args else sorted(glob.glob(ROOT + "/*"))
    print(",".join(COLS))
    for d in ds:
        r, layers = parse(d)
        print(",".join(str(r.get(c, "")) for c in COLS))
        if verbose:
            for k, v in layers.items():
                if v["DSP"] or v["LUT"] > 1000 or (isinstance(v.get("II"), int) and v["II"] > 500):
                    print("   ", k[:70], v)
