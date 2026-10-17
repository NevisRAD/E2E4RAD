"""score_students_v2.py

Python scores of the new distilled students on the paper's test images (same
order as scores_with_fpga.csv: cosmic → BNB → full nu_e), so they can be merged
with the FPGA outputs and fed to make_figures_v2.py.

Run with the `rad` env from ubOpenV2/notebook (TF_USE_LEGACY_KERAS=1):
    cd ubOpenV2/notebook && $RAD_PY ../../E2E4RAD/documents/v2/score_students_v2.py

Output: data/exp_dune/E2E4RAD/data/scores_v2.csv
"""
import json, os, sys
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
sys.path.insert(0, "/nevis/riverside/share/sc5303/RAD/ubOpenV2/notebook")
import numpy as np
import pandas as pd
import distill_common as dc
from models_neutrino import Firefly_uBV2_64

RAD_SCORES = f"{dc.MODEL_DIR}/rad_scores"
PAPER_CSV  = "/nevis/riverside/data/sc5303/RAD/exp_dune/E2E4RAD/data/scores_with_fpga.csv"
OUT        = "/nevis/riverside/data/sc5303/RAD/exp_dune/E2E4RAD/data/scores_v2.csv"
STUDENTS = {  # column -> distill run (seed 0, best recipe)
    "student_qdeep_w1p5": "B_scale_qdeep_w1p5_d16_best_s0",
    "student_qdeep_w1":   "B_scale_qdeep_w1_d16_best_s0",
    "student_s2first":    "A_recipe_s2f_augoe_s0",
}


def load_run(run):
    import importlib
    c = json.load(open(f"{dc.DISTILL_DIR}/{run}/config.json"))
    mod, cls = c["model"].split(":")
    m = getattr(importlib.import_module(mod), cls)(input_shape=dc.INPUT_SHAPE, **json.loads(c["model_kwargs"] or "{}")).get_model()
    m.load_weights(f"{dc.DISTILL_DIR}/{run}/best_student.h5")
    return m


df = pd.read_csv(PAPER_CSV)
X = [np.load(f"{RAD_SCORES}/test_inputs_{k}.npy", mmap_mode="r") for k in ("bg", "bnb", "nue")]
assert sum(len(x) for x in X) == len(df)

old = Firefly_uBV2_64(dc.INPUT_SHAPE).get_model()
old.load_weights(dc.OLD_STUDENT)
chk = np.concatenate([dc.predict(old, x) for x in X])
print(f"old student vs paper CSV: max|diff| = {np.abs(chk - df.student_score.values).max():.2e}")

for col, run in STUDENTS.items():
    df[col] = np.concatenate([dc.predict(load_run(run), x) for x in X])
    print(f"scored {col} ({run})", flush=True)
df.to_csv(OUT, index=False, float_format="%.7g")
print("wrote", OUT)
