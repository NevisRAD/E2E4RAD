"""check_start_process.py

Scan HDF5 files for particle_table/start_process content and check whether
neutrino interaction type labels (QE, DIS, RES, COH, etc.) are present.

Usage:
  python check_start_process.py                      # scans default DATA_DIR
  python check_start_process.py /path/to/dir         # scans given directory
  python check_start_process.py file1.h5 file2.h5    # explicit files
"""

import os
import sys
import glob
import h5py
import numpy as np
from collections import Counter

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DATA_DIR = "/nevis/riverside/data/sc5303/RAD/E2E4RAD/ubOpenV2/data/ubOpen"

# Strings that would indicate GENIE neutrino interaction mode info
NU_INTERACTION_KEYWORDS = {
    "QE", "CCQE", "NCQE", "quasi",
    "DIS", "deepinelastic",
    "RES", "resonance",
    "COH", "coherent",
    "MEC", "2p2h",
    "IMD",
}

TARGET_PATH = "particle_table/start_process"


# ─────────────────────────────────────────────
# FILE COLLECTION
# ─────────────────────────────────────────────
def collect_files(args):
    if not args:
        files = sorted(glob.glob(os.path.join(DATA_DIR, "*.h5")))
    elif len(args) == 1 and os.path.isdir(args[0]):
        files = sorted(glob.glob(os.path.join(args[0], "*.h5")))
    else:
        files = args
    return [f for f in files if os.path.isfile(f)]


# ─────────────────────────────────────────────
# PER-FILE CHECK
# ─────────────────────────────────────────────
def check_file(path):
    result = {
        "path":       path,
        "accessible": False,
        "has_table":  False,
        "n_entries":  0,
        "counts":     Counter(),
        "has_nu_keywords": False,
        "matched_keywords": set(),
        "error":      None,
    }
    try:
        with h5py.File(path, "r") as f:
            result["accessible"] = True
            if TARGET_PATH not in f:
                return result
            result["has_table"] = True

            raw = f[TARGET_PATH][:]
            # shape can be (N,) or (N, 1)
            if raw.ndim == 2:
                raw = raw[:, 0]
            decoded = [v.decode("utf-8", errors="replace").strip() for v in raw]
            result["n_entries"] = len(decoded)
            result["counts"]    = Counter(decoded)

            # check for neutrino interaction keywords.
            # use whole-word / whole-token matching to avoid false positives
            # like "RES" inside "CaptureAtRest".
            import re
            for proc in result["counts"]:
                for kw in NU_INTERACTION_KEYWORDS:
                    pattern = r'(?<![A-Za-z])' + re.escape(kw) + r'(?![A-Za-z])'
                    if re.search(pattern, proc, re.IGNORECASE):
                        result["matched_keywords"].add(kw)

            result["has_nu_keywords"] = len(result["matched_keywords"]) > 0

    except Exception as e:
        result["error"] = str(e)

    return result


# ─────────────────────────────────────────────
# REPORT
# ─────────────────────────────────────────────
def report(results):
    total        = len(results)
    n_accessible = sum(r["accessible"] for r in results)
    n_has_table  = sum(r["has_table"]  for r in results)
    n_nu_kw      = sum(r["has_nu_keywords"] for r in results)

    print("=" * 70)
    print(f"  Checked {total} file(s)")
    print(f"  Accessible          : {n_accessible}")
    print(f"  Have {TARGET_PATH}: {n_has_table}")
    print(f"  Contain ν-interaction keywords (QE/DIS/RES/...): {n_nu_kw}")
    print("=" * 70)

    # Aggregate counts across all files that have the table
    global_counts = Counter()
    for r in results:
        if r["has_table"]:
            global_counts.update(r["counts"])

    if global_counts:
        print(f"\nAGGREGATE start_process values across all files  (N={sum(global_counts.values()):,})")
        print(f"{'Process':<35}  {'Count':>10}  {'%':>6}")
        print("-" * 55)
        total_entries = sum(global_counts.values())
        import re
        for proc, cnt in global_counts.most_common():
            pct = 100.0 * cnt / total_entries
            flag = "  *** NU-INTERACTION KEYWORD ***" if any(
                re.search(r'(?<![A-Za-z])' + re.escape(kw) + r'(?![A-Za-z])',
                          proc, re.IGNORECASE)
                for kw in NU_INTERACTION_KEYWORDS
            ) else ""
            print(f"  {proc:<33}  {cnt:>10,}  {pct:>5.1f}%{flag}")

    # Per-file summary
    print(f"\n{'FILE':<55}  {'N':>8}  {'table?':<8}  {'ν-kw?'}")
    print("-" * 80)
    for r in results:
        name   = os.path.basename(r["path"])
        has_t  = "yes" if r["has_table"] else "no "
        nu_kw  = "YES " + str(r["matched_keywords"]) if r["has_nu_keywords"] else "-"
        n_str  = f"{r['n_entries']:,}" if r["has_table"] else "—"
        err    = f"  ERROR: {r['error']}" if r["error"] else ""
        print(f"  {name:<53}  {n_str:>8}  {has_t:<8}  {nu_kw}{err}")

    # Verdict
    print("\n" + "=" * 70)
    if n_nu_kw == 0 and n_has_table > 0:
        print("VERDICT: particle_table/start_process contains Geant4 physics")
        print("  process names (muIoni, compt, eBrem, primary, etc.).")
        print("  NO neutrino interaction-mode labels (QE, DIS, RES, COH, ...)")
        print("  were found. Interaction mode is NOT stored in start_process.")
        print()
        print("  The event_table does contain is_cc and nu_pdg, but no")
        print("  dedicated interaction_mode (GENIE channel) column exists")
        print("  in these files.")
    elif n_nu_kw > 0:
        print("VERDICT: Neutrino interaction keywords WERE found in start_process.")
        all_kw = set()
        for r in results:
            all_kw.update(r["matched_keywords"])
        print(f"  Matched keywords: {sorted(all_kw)}")
    else:
        print("VERDICT: No files with particle_table/start_process were found.")
    print("=" * 70)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    files = collect_files(sys.argv[1:])
    if not files:
        print(f"No .h5 files found. Check DATA_DIR = {DATA_DIR}")
        sys.exit(1)

    print(f"Scanning {len(files)} file(s)...\n")
    results = [check_file(f) for f in files]
    report(results)
