"""
Teacher-assistant distillation (M12): train a student on the predictions of an already-distilled
(float) assistant instead of the frozen-teacher targets.

Only the TRAINING targets (train + oe_train) are replaced; checkpoint selection (val / oe_val) and the
final evaluation (finish_run → summary.csv) stay against the TRUE teacher target.
All distill_frozen CLI options are accepted; extra options:
  --assistant <run>     distill run dir name (under DISTILL_DIR) holding config.json + best_student.h5
  --ta-alpha a          target = a * assistant + (1-a) * teacher   (default 1.0 = pure assistant)

Example:
  python scale_ta.py --assistant B_scale_float_ceiling --run B_scale_ta_qdeep_w2 \
      --model students_scale:QDeep --model-kwargs '{"w": 2}'
Note: --aug recomputes targets with the true teacher online, so do not combine it with TA.
"""

import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

import argparse
import json
import sys

import numpy as np

import distill_common as dc
import distill_frozen as df


def assistant_targets(run):
    rd = f"{dc.DISTILL_DIR}/{run}"
    cfg = json.load(open(f"{rd}/config.json"))
    model = df.build_model(cfg["model"], json.loads(cfg["model_kwargs"]))
    model.load_weights(f"{rd}/best_student.h5")
    out = {}
    for split in ("train", "oe_train"):
        X, _, _ = dc.load_split(split, mmap=True)
        out[split] = dc.predict(model, X)
    return out


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--assistant", required=True)
    p.add_argument("--ta-alpha", type=float, default=1.0)
    ta, rest = p.parse_known_args()

    y_ta = assistant_targets(ta.assistant)
    orig = dc.load_split

    def patched(name, mmap=False):
        X, y, adc = orig(name, mmap)
        if name in y_ta:
            y = (ta.ta_alpha * y_ta[name] + (1 - ta.ta_alpha) * y).astype(np.float32)
        return X, y, adc

    dc.load_split = patched          # Batcher reads train/oe_train through dc.load_split
    for split in y_ta:
        _, y_t, _ = orig(split, mmap=True)
        print(f"[TA] {split}: assistant vs teacher r={np.corrcoef(y_t, y_ta[split])[0, 1]:.4f}", flush=True)

    # distill_frozen.main writes config.json/summary via finish_run; tag the TA settings in the run row
    orig_finish = df.finish_run

    def finish(model, args_dict, out_dir, extra=None):
        dc.load_split = orig          # evaluation strictly vs the true teacher
        return orig_finish(model, args_dict, out_dir,
                           {**(extra or {}), "assistant": ta.assistant, "ta_alpha": ta.ta_alpha})

    df.finish_run = finish
    return df.main(rest)


if __name__ == "__main__":
    main()
