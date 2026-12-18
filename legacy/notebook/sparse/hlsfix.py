"""Fixes of the hls4ml SparsePixels firmware, applied to a written hls4ml project (hls.py).
Copied from Genesis/code/jwa/jwasparse/hlsfix.py (2026-11-17, hls4ml main 863a4e9, Vitis HLS 2023.1).

1. patch_project: RTL fix of the streaming input reduction.
``sparse_input_reduce_stream`` zeroes its outputs and then overwrites them in the pipelined scan loop.  Vitis HLS
2023.1 folds the zeroing into the loop pipeline and gates it with ap_start, so in RTL every output register is
cleared in each cycle in which it is not written and the CNN sees an empty image.  C simulation is unaffected;
C/RTL co-simulation shows it.  The replacement collects the cells in local registers and writes every output once
after the scan.  Same C behaviour.

2. set_sequential: the top function without ``#pragma HLS DATAFLOW``.
With io_parallel every layer array is fully partitioned, and under DATAFLOW Vitis HLS turns each element into its
own FIFO between the layer processes (half of the Genesis kernel, which then could not be routed on the U250).
Without the pragma the layers run one after the other and the arrays are plain registers.  Same C behaviour.

3. widen_pool_accum (RAD, 2026-11-17): accumulator of the sparse average pooling.
``sparse_pooling_avg`` adds the cells of a pooling window in ``accum_T`` and multiplies by 1/area afterwards.
hls4ml's bit-exact pass (``_produce_kif`` of SparsePooling2D) gives ``accum_T`` the type of the *average*: the
integer bits of the input and log2(area) more fractional bits.  A window whose sum exceeds the input range wraps
(Keras does not), in C simulation and in RTL.  Here 5% of the test images differed, up to 0.57 in the score.  The
fix moves the accumulator to log2(area) more integer bits.  Changes the C behaviour (to that of Keras).
"""
import math
import re
from pathlib import Path

HEADER = "firmware/nnet_utils/nnet_sparsepixels.h"
BEGIN = "void sparse_input_reduce_stream("
END = "template <class data_T, class accum_T, class w_T, int n_chan, int n_filt, int N_sparse, int ker_size>"
MARK = "// sparse.hlsfix"
TOP = "firmware/myproject.cpp"
DATAFLOW = "#pragma HLS DATAFLOW"

FIXED = MARK + r""": outputs written once after the scan (see notebook/sparse/hlsfix.py)
void sparse_input_reduce_stream(data_T input_arr[N_h * N_w * N_c], data_T threshold, res_T sparse_arr_feat[N_sparse * N_c],
                                hash_T sparse_arr_hash[N_sparse * 2]) {
    constexpr int NP = N_h * N_w;

    res_T feat[N_sparse * N_c];
    hash_T hash[N_sparse * 2];
    #pragma HLS ARRAY_PARTITION variable = feat type = complete dim = 0
    #pragma HLS ARRAY_PARTITION variable = hash type = complete dim = 0

    int cnt = 0;
ScanLoop:
    for (int j = 0; j < NP; j++) {
        #pragma HLS PIPELINE
        if (cnt < N_sparse && input_arr[N_c * j] > threshold) {
            for (int c = 0; c < N_c; c++) {
                #pragma HLS UNROLL
                feat[N_c * cnt + c] = (res_T)input_arr[N_c * j + c];
            }
            hash[2 * cnt] = j / N_w + 1;
            hash[2 * cnt + 1] = j % N_w + 1;
            cnt++;
        }
    }

OutLoop:
    for (int s = 0; s < N_sparse; s++) {
        #pragma HLS UNROLL
        const bool used = s < cnt;
        for (int c = 0; c < N_c; c++) {
            #pragma HLS UNROLL
            res_T f = 0;
            if (used) {
                f = feat[N_c * s + c];
            }
            sparse_arr_feat[N_c * s + c] = f;
        }
        hash_T h = 0, w = 0;
        if (used) {
            h = hash[2 * s];
            w = hash[2 * s + 1];
        }
        sparse_arr_hash[2 * s] = h;
        sparse_arr_hash[2 * s + 1] = w;
    }
}

"""


def set_sequential(project_dir) -> bool:
    """Remove the DATAFLOW pragma of the top function (firmware/myproject.cpp).  Returns False if already done."""
    path = Path(project_dir) / TOP
    src = path.read_text()
    if DATAFLOW not in src:
        return False
    assert src.count(DATAFLOW) == 1, "more than one DATAFLOW pragma in the top function: check by hand"
    path.write_text(src.replace(DATAFLOW, MARK + ": sequential top, no DATAFLOW (see notebook/sparse/hlsfix.py)"))
    return True


def patch_project(project_dir) -> bool:
    """Replace sparse_input_reduce_stream in the project's nnet_sparsepixels.h.  Returns False if already done."""
    path = Path(project_dir) / HEADER
    src = path.read_text()
    if MARK in src:
        return False
    a, b = src.index(BEGIN), src.index(END)
    assert a < b, "nnet_sparsepixels.h layout changed: check sparse_input_reduce_stream by hand"
    path.write_text(src[:a] + FIXED + src[b:])
    return True


def widen_pool_accum(project_dir, pools) -> int:
    """Give ``pool<k>_accum_t`` ceil(log2(pool^2)) more integer bits; returns the number of types changed."""
    path = Path(project_dir) / "firmware" / "defines.h"
    src, n = path.read_text(), 0
    for k, pool in enumerate(pools, 1):
        add = math.ceil(math.log2(pool * pool)) if pool > 1 else 0
        m = re.search(rf"typedef ap_(u?)fixed<(\d+),(-?\d+)((?:,[^>]*)?)> pool{k}_accum_t;(?!.*{re.escape(MARK)})", src)
        if not m or not add:
            continue
        u, w, i, rest = m.groups()
        src = src.replace(m.group(0), f"typedef ap_{u}fixed<{int(w) + add},{int(i) + add}{rest}> pool{k}_accum_t; "
                                      f"{MARK}: holds the window sum (was <{w},{i}>)")
        n += 1
    path.write_text(src)
    return n
