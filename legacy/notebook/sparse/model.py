"""Keras 3 models of the sparse-CNN study (``sparsepix`` env: Keras 3, HGQ2, sparsepixels).

build_sparse(cfg)   x_in (H, W, 1) = frontend.FrontEnd integer image * 2^-bits
                    InputReduce(n_max)                    first n_max active cells in raster order
                    [QConv2DSparseNZ 3x3 + ReLU, sparse pool] x len(convs)
                    Flatten, QDense(fc) + ReLU, QDense(1)  student score (regression on the teacher target)
build_dense(cfg)    float control on the same input: [Conv 3x3 + ReLU, avg-pool 2] x len(convs), GAP || GMP,
                    Dense(fc) + BN + ReLU, Dense(1) + ReLU (the students_scale.QDeep topology).  With
                    cfg.dense_nmax > 0 the input is first cut to the first n_max active cells (truncation only).

The three choices that make hls4ml (nnet_sparsepixels.h) reproduce the Keras model bit for bit are those of the
Genesis sparse CNN (Genesis/code/jwa/jwasparse/model.py, 2026-11-17):
  * one input type per channel in the sparse convs (HGQ2 default: one per pixel position);
  * conv1's input type fixed to the front-end format (unsigned, all fractional bits, not trained);
  * QConv2DSparseNZ: a cell whose quantised input is zero in every channel is inactive, as in the firmware.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import keras
from keras import ops
from hgq.config import LayerConfigScope, QuantizerConfigScope
from hgq.layers import QDense
from hgq.quantizer.config import QuantizerConfig
from sparsepixels.layers import AveragePooling2DSparse, InputReduce, MaxPooling2DSparse, QConv2DSparse

from frontend import FrontEnd


class QConv2DSparseNZ(QConv2DSparse):
    """QConv2DSparse with the active-cell rule of the HLS kernel (sparse_conv): a cell is computed only if its
    quantised input is non-zero in at least one channel."""

    def call(self, inputs, training=None, **kwargs):
        x, keep_mask = inputs
        x = self.masker((x, keep_mask))
        xq = self.conv.iq(x, training=training) if self.conv.enable_iq else x
        alive = ops.cast(ops.any(ops.stop_gradient(xq) != 0, axis=-1, keepdims=True), x.dtype)
        y = self.conv(x, training=training)
        if self._use_bias:
            b = ops.reshape(self._bq(self.sparse_bias), (1, 1, 1, -1))
            y = y + b * ops.cast(y != 0, y.dtype)
        if self._activation is not None:
            y = self._activation(y)
        return self.masker((y, ops.cast(keep_mask, y.dtype) * alive))


def register_hls4ml():
    """hls4ml converts QConv2DSparseNZ exactly like QConv2DSparse (the kernel already has the rule)."""
    from hls4ml.converters.keras_v3.sparsepixels import QConv2DSparseHandler

    class QConv2DSparseNZHandler(QConv2DSparseHandler):
        handles = (f"{QConv2DSparseNZ.__module__}.QConv2DSparseNZ",)

    return QConv2DSparseNZHandler


@dataclass
class ModelConfig:
    kind: str = "sparse"                 # sparse | dense
    fe: dict = field(default_factory=lambda: FrontEnd().asdict())
    n_max: int = 64                      # sparse: cell budget
    convs: tuple = (4, 8)
    pools: tuple = (2, 4)                # pooling after each conv (square); the map must end as an integer grid
    kernel: int = 3
    fc: int = 16
    pool_op: str = "avg"                 # sparse pooling: avg | max
    beta0: float = 1e-6                  # EBOPs regulariser (0: bit widths stay at their initial value)
    w_bits: int = 8                      # initial weight bits
    a_int: int = 4                       # initial activation integer bits
    a_frac: int = 8                      # initial activation fractional bits
    dense_nmax: int = 0                  # dense control: truncate the input to the first n cells (0: no cut)

    @property
    def front_end(self) -> FrontEnd:
        return FrontEnd(**self.fe)

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        d["convs"], d["pools"] = tuple(d["convs"]), tuple(d["pools"])
        return cls(**d)


def build_sparse(cfg: ModelConfig) -> keras.Model:
    fe = cfg.front_end
    h, w = fe.shape
    hh = h
    for p in cfg.pools:
        assert hh % p == 0, f"pool {p} does not divide {hh}"
        hh //= p
    pool_cls = MaxPooling2DSparse if cfg.pool_op == "max" else AveragePooling2DSparse
    with (
        QuantizerConfigScope(place="all", default_q_type="kbi", overflow_mode="SAT_SYM", b0=cfg.w_bits, i0=0),
        QuantizerConfigScope(place="datalane", default_q_type="kif", overflow_mode="WRAP", i0=cfg.a_int, f0=cfg.a_frac),
        LayerConfigScope(enable_ebops=True, enable_iq=True, beta0=cfg.beta0),
    ):
        x_in = keras.Input(shape=(h, w, 1), name="x_in")
        x, mask = InputReduce(n=cfg.n_max, threshold=0.0, learn_n=False, learn_threshold=False,
                              beta_n=0.0, beta_maskedE=0.0, name="input_reduce")(x_in)
        for k, (filt, pool) in enumerate(zip(cfg.convs, cfg.pools), 1):
            if k == 1:   # the front-end format, not trained
                iq = QuantizerConfig(place="datalane", q_type="kif", overflow_mode="WRAP", k0=False,
                                     i0=0, f0=fe.bits, homogeneous_axis=(0, 1, 2), trainable=False)
            else:
                iq = QuantizerConfig(place="datalane", q_type="kif", overflow_mode="WRAP", i0=cfg.a_int,
                                     f0=cfg.a_frac, homogeneous_axis=(0, 1, 2))
            x = QConv2DSparseNZ(filters=filt, kernel_size=cfg.kernel, padding="same", strides=1, activation="relu",
                                iq_conf=iq, name=f"conv{k}")([x, mask])
            x, mask = pool_cls((pool, pool), name=f"pool{k}")([x, mask])
        x = keras.layers.Flatten(name="flatten")(x)
        x = QDense(cfg.fc, activation="relu", name="dense1")(x)
        x = QDense(1, name="output")(x)
    return keras.Model(x_in, x, name="sparse_student")


def build_dense(cfg: ModelConfig) -> keras.Model:
    h, w = cfg.front_end.shape
    L = keras.layers
    x_in = keras.Input(shape=(h, w, 1), name="x_in")
    x = x_in
    if cfg.dense_nmax > 0:
        x, _ = InputReduce(n=cfg.dense_nmax, threshold=0.0, learn_n=False, learn_threshold=False,
                           beta_n=0.0, beta_maskedE=0.0, name="input_reduce")(x)
    for k, (filt, pool) in enumerate(zip(cfg.convs, cfg.pools), 1):
        x = L.Conv2D(filt, cfg.kernel, padding="same", use_bias=False, name=f"conv{k}")(x)
        x = L.Activation("relu", name=f"relu{k}")(x)
        if pool > 1:
            x = L.AveragePooling2D(pool, name=f"pool{k}")(x)
    x = L.Concatenate(name="pool_concat")([L.GlobalAveragePooling2D(name="gap")(x),
                                           L.GlobalMaxPooling2D(name="gmp")(x)])
    x = L.Dense(cfg.fc, name="dense1")(x)
    x = L.BatchNormalization(name="bn_d1")(x)
    x = L.Activation("relu", name="relu_d1")(x)
    x = L.Dense(1, name="dense2")(x)
    x = L.Activation("relu", name="outputs")(x)
    return keras.Model(x_in, x, name="dense_control")


def build(cfg: ModelConfig) -> keras.Model:
    return build_sparse(cfg) if cfg.kind == "sparse" else build_dense(cfg)
