# Legacy

Scripts and outputs of earlier studies. They are **not used for the paper**
and are kept for reference only. The paper pipeline is described in the
top-level `README.md`.

These scripts were moved here from `ubOpenV2/notebook/`,
`ubOpenV2/notebook/fpga_cost/` and `documents/`. They import
`models_neutrino.py`, `utils.py`, `distill_common.py`, `distill_frozen.py`,
`students_arch.py` and `QDenseBatchnorm.py` from `ubOpenV2/notebook/`, so run
them with:

    PYTHONPATH=ubOpenV2/notebook python legacy/notebook/<script>.py

Paths inside the scripts were not updated after the move.

------------------------------------------------------------------------

## `notebook/`

| File | Content |
|---|---|
| `train_teacher.py` | Teacher training alone, with outlier exposure (the paper trains the Teacher with `train_student_qkeras.py`). |
| `train_student.py` | Student training against a saved Teacher, without co-learning. |
| `collect_scores.py` | Score collection for the models of `train_teacher.py` / `train_student.py`. |
| `plot_efficiency_purity.py`, `plot_efficiency_purity_oe.py` | Efficiency--purity curves from a score table. |
| `plot_patches.py` | Viewer for the preprocessed image files. |
| `save_evds.py` | Saves example images from three score regions (output in `evds/`). |
| `check_start_process.py` | Checks which truth labels the open-data files contain. |
| `distill_sanity.py` | Consistency check of the cached Teacher targets. |
| `recipe_extra.py` | Distillation recipe study: float pre-training, post-training quantization, then quantization-aware fine-tuning. |
| `scale_ta.py` | Distillation through a teacher assistant. |
| `numuCC/`, `numuNC/` | Training, scoring and plots with muon-neutrino CC or NC images as outlier exposure. |
| `sparse/` | Study of a sparse-convolution Student (SparsePixels). |

## `fpga_cost/`

| File | Content |
|---|---|
| `gen.py`, `gen_all.sh`, `specs/` | Resource scan of hls4ml settings (reuse factor, strategy, precision, width) with Vitis HLS synthesis. |
| `gen_arch.py`, `trace_arch.py` | hls4ml conversion and layer-by-layer comparison for the models of `students_arch.py`. |

## `documents/`

| File | Content |
|---|---|
| `make_frontiers_figures.py`, `plot_*.py` | Earlier figure scripts, replaced by `documents/v2/make_figures_paper_v2.py`. |
| `measure_latency_gpu.py`, `measure_latency_csim.py`, `measure_power.py`, `*.log` | Earlier latency and power measurements, replaced by `documents/v2/measure_latency_v2.py` and `measure_power_v2.py`. |
| `get_training_counts_for_methods.py` | Counts of images per data set and split. |
| `v2/table_values_v2.md` | Working notes with table values. |

## `evds/`

Example images written by `notebook/save_evds.py`.
