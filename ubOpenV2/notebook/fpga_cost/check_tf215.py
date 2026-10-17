"""Check a students_scale run loads in cleopatra hls_RAD (TF 2.15): python check_tf215.py <weights_dir>"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, tensorflow as tf
import students_scale
d = sys.argv[1]
c = json.load(open(f"{d}/config.json"))
m = getattr(students_scale, c["model"].split(":")[1])(input_shape=(64, 64, 1), **json.loads(c["model_kwargs"])).get_model()
m.load_weights(f"{d}/best_student.h5")
X = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/X_test_1000.npy"))[:200]
y = m.predict(X, verbose=0).ravel()
tag = "qdeep_w" + str(json.loads(c["model_kwargs"])["w"]).replace(".", "p")
ref = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"../data/s_cosmic_{tag}.npy"))[:200]
print("TF", tf.__version__, c["run"], "params", m.count_params(), "max|y-ref|", float(np.abs(y - ref).max()))
