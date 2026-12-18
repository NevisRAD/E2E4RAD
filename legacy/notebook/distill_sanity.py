"""Phase 0 sanity: cached teacher targets reproduce scores_with_fpga.csv; old student reproduces r=0.75 / AUC 0.937."""
import json
import numpy as np
import pandas as pd
import distill_common as dc
from models_neutrino import Firefly_uBV2_64

t, s, adc = {}, {}, {}
for k, split in dc.EVAL_SETS.items():
    _, t[k], adc[k] = dc.load_split(split)

paper = pd.read_csv("/nevis/riverside/data/sc5303/RAD/E2E4RAD/data/scores_with_fpga.csv")
for k, lbl in (("cosmic", 0), ("bnb", 1)):
    ref = dc.to_target(paper[paper.label == lbl].teacher_score.values)
    print(f"teacher {k}: n={len(t[k])} paper n={len(ref)} max|diff|={np.abs(ref - t[k]).max():.2e}")

student = Firefly_uBV2_64(dc.INPUT_SHAPE).get_model()
student.load_weights(dc.OLD_STUDENT)
for k, split in dc.EVAL_SETS.items():
    s[k] = dc.predict(student, dc.load_split(split, mmap=True)[0])
for k, lbl in (("cosmic", 0), ("bnb", 1)):
    ref = paper[paper.label == lbl].student_score.values
    print(f"old student {k}: max|diff| vs paper = {np.abs(ref - s[k]).max():.2e}")

m = dc.all_metrics(t, s, adc)
print(json.dumps({k: round(v, 4) for k, v in m.items()}, indent=1))
