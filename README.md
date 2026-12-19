# E2E4RAD: Code for the FIREFLY Paper

<!-- When the arXiv ID exists, replace the next line with:
[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg?style=flat-square)](https://arxiv.org/abs/XXXX.XXXXX) -->
[![arXiv](https://img.shields.io/badge/arXiv-coming%20soon-b31b1b.svg?style=flat-square)](#citation)

Code for the paper *"FIREFLY: An End-to-End Framework for Benchmarking Real-time
Anomaly Detection in Particle Imaging Detectors and Example Application on LArTPC
Open Data"* (S. Chung and G. Karagiorgi).

The pipeline has two parts:

-   **Part 1 (specific to the detector and the task):** prepare detector images
    and train a large network, the **Teacher**, that produces an anomaly score
    (Steps 1--2).
-   **Part 2 (largely independent of the application):** distill the Teacher
    into a small quantized network, the **Student**, convert it to firmware
    with hls4ml, run it on an FPGA, and benchmark every stage (Steps 3--5).

The example application is anomaly detection on MicroBooNE open data, deployed
on a Xilinx Alveo U250.

The paper comes with two repositories:

-   **This repository** (https://github.com/NevisRAD/E2E4RAD): the code that
    produced the results of the paper.
-   **FIREFLY** (https://github.com/NevisRAD/FIREFLY): a guide to each stage
    of the pipeline (Appendix A of the paper) with a small example that runs
    on toy images. Start there to apply the pipeline to other data.

------------------------------------------------------------------------

## 1. Input Data & Preprocessing

**Source:** MicroBooNE open samples, HDF5 files `WithWire`
(https://github.com/uboone/OpenSamples)

-   Inclusive BNB: https://doi.org/10.5281/zenodo.7262009
    (`bnb_WithWire_*.h5`)
-   Electron neutrino: https://doi.org/10.5281/zenodo.7262140
    (`nue_WithWire_*.h5`)

Script (uses `utils.py`):

    ubOpenV2/notebook/preprocess_plane2.py

Use the `rad` conda environment for Steps 1--3.

### Data Description

-   Plane used: **plane 2 (collection plane)**, 3456 wires x 6400 time ticks
-   Time ticks are summed in groups of **6**
-   One **signal window** per event (the window with the most
    neutrino-labeled pixels) and up to **5 cosmic-background windows** (no
    neutrino-labeled pixels)
-   Each window is sum-pooled by **4** in time and **8** in wire; pooled
    pixels below **50 ADC** are set to zero

Single-event image:

    (Timetick, Wire) = (6400, 3456)

After time downsampling:

    (1066, 3456)

One window:

    (256, 512)

After pooling (network input):

    (64, 64)

### Output

Written to `ubOpenV2/data/ubOpen/`:

    neutrino_plane2_bg.h5              cosmic background (training, validation, test)
    neutrino_plane2_sig_cc_numu.h5     BNB signal windows by interaction type
    neutrino_plane2_sig_cc_nue.h5
    neutrino_plane2_sig_nc_numu.h5
    neutrino_plane2_sig_nc_nue.h5

**Note:** Steps 2--5 read two more files, which the current script does not
write. They are the pooled signal windows of each sample, made by an earlier
revision of the script with the same pooling:

    neutrino_plane2_sig_nue.h5         all signal windows of the electron-neutrino sample
    neutrino_plane2_sig_bnb.h5         all signal windows of the inclusive BNB sample

**Note:** `utils.py` has its own `BASE_DIR` for the raw files. Set it to the
same folder as `BASE_DIR` in `preprocess_plane2.py`.

The activity filter (at least 50 non-zero pixels) and the normalization
`x = min[ln(1 + q) / q99, 1]` are applied when the images are loaded for
training.

------------------------------------------------------------------------

## 2. Train Teacher Model

Script:

    ubOpenV2/notebook/train_student_qkeras.py

**Function:**

-   Trains the Teacher, a convolutional autoencoder, on cosmic-background
    images
-   Uses electron-neutrino images as **outlier exposure** (half of the
    sample; the other half is held out for evaluation)
-   The Teacher is trained together with a small auxiliary Student
    (co-learning, following CICADA)
-   Anomaly score: reconstruction MSE over the non-zero pixels of the input

Output is saved in `ubOpenV2/data/anomaly_model/student_qkeras/`:

    best_teacher.h5       Teacher weights (used in all later steps)
    norm_params.npy       normalization constants
    training.log          loss history

------------------------------------------------------------------------

## 3. Train Student Models

Scripts:

    ubOpenV2/notebook/distill_common.py
    ubOpenV2/notebook/distill_frozen.py

**Requirements:**

-   A trained Teacher model from Step 2

Build the cache of images and Teacher targets once:

    cd ubOpenV2/notebook
    python distill_common.py

Then distill each Student from the frozen Teacher.

Student-S (1,614 parameters):

    python distill_frozen.py --run B_scale_qdeep_w1_d16_best_s0 \
        --model students_scale:QDeep \
        --model-kwargs '{"w": 1, "dense_kq": [16, 6], "dense_bq": [16, 6]}' \
        --epochs 600 --patience 600 --lr 3e-3 --tail-gamma 0.5 --oe-frac 0.25 \
        --aug flip,overlay --overlay-p 0.3 --seed 0

Student-L (3,530 parameters):

    python distill_frozen.py --run B_scale_qdeep_w1p5_d16_best_s0 \
        --model students_scale:QDeep \
        --model-kwargs '{"w": 1.5, "dense_kq": [16, 6], "dense_bq": [16, 6]}' \
        --epochs 600 --patience 600 --lr 3e-3 --tail-gamma 0.5 --oe-frac 0.25 \
        --aug flip,overlay --overlay-p 0.3 --seed 0

Each run is saved in `ubOpenV2/data/anomaly_model/distill/<run>/`:

    best_student.h5       Student weights (best checkpoint)
    config.json           all options, number of parameters, best epoch
    history.csv           loss and validation metrics per epoch
    scores.npz            Teacher targets and Student outputs on the evaluation sets

------------------------------------------------------------------------

## 4. Firmware Generation & FPGA Deployment

Scripts are in:

    ubOpenV2/notebook/fpga_cost/

Steps 4b and 4e need the hls4ml Python environment
(`conda_envs/hls4ml_venv.txt`); Steps 4c, 4d, 4f and 4g need Vitis 2023.1 and
XRT. The paths at the top of each script point to our FPGA server and must be
edited.

**Requirements:**

-   `best_student.h5` and `config.json` of each Student from Step 3, copied
    to `cost_model/weights/<run>/`
-   `students_scale.py`, `models_neutrino.py` and `QDenseBatchnorm.py` next to
    the scripts

| Step | Script | Function |
|---|---|---|
| 4a | `prep_scale.py <run_dir> <tag>` | Checks the model against its training-time scores, prints the range of every layer output (used to choose the fixed-point widths), and stages test images and reference scores. Run in the `rad` environment. |
| 4b | `gen_scale.py <run> <tag> <rf> <prec>` | Converts the Student with hls4ml (`VitisAccelerator` backend, `io_stream`, part `xcu250-figd2104-2L-e`) and compares the C emulation with Keras. Writes `designs/<tag>_<rf>_<prec>/`. |
| 4c | `run_hls.sh <design>` | Vitis HLS C synthesis. `parse.py` collects the synthesis reports; `queue.sh` runs several designs. |
| 4d | `build.sh <design>` | Links the kernel (`.xclbin`) and builds the host application. |
| 4e | `csim_full.py <run> <tag> <rf> <prec>` | Bit-accurate C emulation on the full test set (`csim_all.sh` runs both Students). Writes `tb_data/csim_full.npz`. |
| 4f | `run_card.sh <design> small\|full` | Runs the kernel on the U250 and writes `tb_data/all_hw_results.dat`. `load_shell.sh` reloads the card shell after a reboot. |
| 4g | `profile_card.sh <design dir> <repeats>` | Throughput and board power (`xbutil`) while the host loops over the input. The paper uses 50 repeats. |

Configurations used in the paper:

    gen_scale.py B_scale_qdeep_w1_d16_best_s0   qdeep_w1   mix8c2   widec1d2    # Student-S
    gen_scale.py B_scale_qdeep_w1p5_d16_best_s0 qdeep_w1p5 mix8c2r4 widec1d2    # Student-L

The input file of the card, `tb_data/all_inputs.dat` (cosmic, BNB and
electron-neutrino test images, in this order), is written by:

    documents/prepare_fpga_inputs.py

### Important Configuration

The following settings must be present in the generated project before the
build:

-   `hls_config.tcl`: `config_dataflow -scalar_fifo_depth 32 -start_fifo_depth 32`
    (without it the kernel stalls when it processes more than a few images
    per call)
-   `accelerator_card.cfg`: one kernel in `SLR0`, input and output on `DDR[0]`,
    platform `xilinx_u250_gen3x16_xdma_4_1_202210_1`

------------------------------------------------------------------------

## 5. Evaluate Anomaly Scores & Benchmark

Scripts are in `ubOpenV2/notebook/` and `documents/`. Steps 5a, 5c and the
latency and power measurements need the `rad` environment; the others need
only numpy, pandas, scipy, scikit-learn, matplotlib and h5py.

| Step | Script | Function |
|---|---|---|
| 5a | `ubOpenV2/notebook/collect_scores_oe.py` | Teacher scores, ADC-sum baselines and normalized test inputs (`rad_scores/scores.csv`, `rad_scores/test_inputs_*.npy`). |
| 5b | `documents/collect_fpga_scores.py` | Adds FPGA outputs to the score table (`scores_with_fpga.csv`). |
| 5c | `documents/v2/score_students_v2.py` | Python scores of Student-S and Student-L on the test images (`scores_v2.csv`). |
| 5d | `documents/v2/merge_fpga_v2.py` | Adds the C-emulation and U250 outputs of Step 4 (`scores_v2_fpga.csv`). |
| 5e | `documents/v2/label_bnb_interactions_v2.py` | Adds the true interaction type of each BNB image (`scores_v2_fpga_interaction.csv`). |
| 5f | `documents/v2/make_figures_paper_v2.py` | All data figures of the paper. `make_figures_v2.py` makes the same figures for one Student. |
| 5g | `documents/v2/paper_numbers_v2.py` | Prints the numbers quoted in the text and tables. |
| 5h | `documents/v2/measure_latency_v2.py` | GPU and C-emulation latency of the Teacher and the Students (`latency_v2.json`). |
| 5i | `documents/v2/measure_power_v2.py` | GPU and CPU power during inference (added to `latency_v2.json`). |
| -- | `documents/latency_from_fpga.py` | Reads the FPGA throughput from the log of the host application. |
| -- | `documents/v2/make_pipeline_figure.py` | Pipeline schematic (Figure 1). No data needed. |

**Function:**

-   The score table has one row per test image: label, raw and normalized ADC
    sum, Teacher score, and the Python, C-emulation and FPGA score of each
    Student
-   Labels: `0` = cosmic test set, `1` = BNB, `2` = electron neutrino
-   The electron-neutrino evaluation uses only the held-out half. The split
    is reproduced in the figure scripts (`train_test_split`, `random_state=42`)

**Note:** The current `collect_scores_oe.py` writes the BNB sample divided
into four interaction classes. The three-class inputs used in Steps 4--5
(`test_inputs_bg.npy`, `test_inputs_bnb.npy`, `test_inputs_nue.npy`) and the
first score table were made by an earlier revision of the same script.

------------------------------------------------------------------------

## 6. Dependencies

Environments are provided in:

    conda_envs/

-   `rad.yml`: training, distillation, scoring and GPU measurements
    (Python 3.11, TensorFlow 2.21, QKeras 0.9)
-   `hls4ml_venv.txt`: hls4ml conversion and C emulation (Python 3.10,
    TensorFlow 2.21, QKeras 0.9, hls4ml 1.2.0.dev)

QKeras needs Keras 2. Always set:

    export TF_USE_LEGACY_KERAS=1

Models are saved as `.h5` weight files and are loaded by building the model
class first (see `load_run` in `documents/v2/score_students_v2.py`).

### External Files

From QKeras (custom branch):

-   `QDenseBatchnorm.py`\
    https://github.com/google/qkeras/pull/74 \
    Installed QKeras: https://github.com/julesmuhizi/qkeras (branch
    `qdense_batchnorm`)

hls4ml:

-   https://github.com/NevisRAD/hls4ml (branch `firefly`)

FPGA tools:

-   Vitis / Vitis HLS 2023.1, XRT, platform
    `xilinx_u250_gen3x16_xdma_4_1_202210_1`

------------------------------------------------------------------------

## 7. Models

Base implementation:

https://github.com/Princeton-AD/cicada/blob/main/models.py

Local definitions:

    ubOpenV2/notebook/models_neutrino.py     Teacher and auxiliary Student
    ubOpenV2/notebook/students_scale.py      Student-S and Student-L (QDeep)
    ubOpenV2/notebook/students_arch.py       other Student topologies

| Model | Class | Parameters |
|---|---|---|
| Teacher | `models_neutrino:FireflyT_ubV2_64_tight` | 59,375 |
| Auxiliary Student (Step 2 only) | `models_neutrino:Firefly_uBV2_64` | -- |
| Student-S | `students_scale:QDeep`, `w = 1` | 1,614 |
| Student-L | `students_scale:QDeep`, `w = 1.5` | 3,530 |

### Important Configuration

-   All models take a `(64, 64, 1)` input. A different image size needs new
    pooling and reshape sizes in the Teacher and a new pooling depth in the
    Students
-   `dense_kq` and `dense_bq` must be `[16, 6]`: the first dense layer has
    batch normalization folded into its weights, and a narrower quantizer
    clips them
-   The Student output is `ln(1 + 100 * s_T)`, where `s_T` is the Teacher
    score. `Y_SCALE = 100` must be the same in Steps 2, 3 and 5

------------------------------------------------------------------------

## 8. Repository Layout

    ubOpenV2/notebook/          preprocessing, models, training, distillation
    ubOpenV2/notebook/fpga_cost/  hls4ml conversion, synthesis, card scripts
    documents/                  FPGA input/output handling
    documents/v2/               scoring, benchmarks and figures
    conda_envs/                 environments
    legacy/                     earlier studies, not used for the paper (see legacy/README.md)

-   Data, models and logs are not in the repository. `data`, `logs`,
    `scratch` and `ubOpenV2/data` are links to a data disk
-   Every script has its paths in a block at the top (`BASE_DIR`, `D`,
    `ROOT`, ...). Edit them for your system
-   Run the scripts in `ubOpenV2/notebook/` from that folder, because they
    import `models_neutrino.py`, `QDenseBatchnorm.py` and each other
-   The paper source is a separate repository and is ignored here
    (`documents/manuscript/`)

------------------------------------------------------------------------

## Acknowledgements

The preprocessing was largely inspired from the SparsePixels [example](https://github.com/hftsoi/sparse-pixels).

## Contact

Seokju Chung (seokju.chung@columbia.edu)
