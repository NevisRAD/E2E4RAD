"""
Resolution-preserving / occupancy-aware tiny students (~same size as Firefly_uBV2_64).

All layers are hls4ml-compatible: QConv2D (no bias unless stated), QActivation,
Max/AveragePooling2D, GlobalAverage/MaxPooling2D, Concatenate, QDenseBatchnorm, Dense.

ArchStudent is a generic builder; named subclasses fix the configurations that were
trained (run names A_arch_*). Train with e.g.
  python distill_frozen.py --run A_arch_x --model students_arch:ArchStudent \
      --model-kwargs '{"convs": [[4,3,1,2],[6,3,1,2],[8,3,1,2]], "pool": "max"}'

convs: list of [filters, kernel, stride, pool]; pool = 0/1 (none) or pooling factor after the relu.
pool:  "max" or "avg" pooling type for the in-stream pooling.
readout: "gapgmp" (GAP+GMP of the last conv) or "gap" / "gmp".
occ:   add occupancy features from the input to the head:
         "mask"  : QActivation(quantized_relu(1,0)) on the input -> 0.5*(x>0) -> GAP (= N_nonzero/8192)
         "in"    : GAP and GMP of the input itself (sum / max of normalised charge)
         "hist<k>": 1x1 QConv(k, with bias) on the input -> quantized_relu -> GAP
                   (k learnable soft "counts above threshold" features)
       combinations as a list, e.g. ["mask", "in"].
head: width of the QDenseBatchnorm hidden layer.
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Activation, AveragePooling2D, Concatenate, Dense, GlobalAveragePooling2D,
    GlobalMaxPooling2D, Input, MaxPooling2D,
)
from qkeras import QActivation, QConv2D, quantized_bits
from QDenseBatchnorm import QDenseBatchnorm

KQ = "quantized_bits(16, 6, alpha=1.0)"
AQ = "quantized_relu(16, 6)"


def _kq():
    return quantized_bits(16, 6, alpha=1.0)


class ArchStudent:
    def __init__(self, input_shape=(64, 64, 1), convs=((4, 3, 1, 2), (6, 3, 1, 2), (8, 3, 1, 2)),
                 pool="max", readout="gapgmp", occ=(), head=16, name="ArchStudent"):
        self.input_shape = tuple(input_shape)
        self.convs = [tuple(c) for c in convs]
        self.pool = pool
        self.readout = readout
        self.occ = list(occ) if not isinstance(occ, str) else [occ]
        self.head = head
        self.name = name

    def get_model(self):
        inp = Input(shape=self.input_shape, name="inputs_")
        x = inp
        P = MaxPooling2D if self.pool == "max" else AveragePooling2D
        for i, (f, k, s, p) in enumerate(self.convs, 1):
            x = QConv2D(f, (k, k), strides=s, padding="same", use_bias=False,
                        kernel_quantizer=_kq(), name=f"conv{i}")(x)
            x = QActivation(AQ, name=f"relu_c{i}")(x)
            if p and p > 1:
                x = P((p, p), name=f"pool{i}")(x)
        feats = []
        if self.readout in ("gapgmp", "gap"):
            feats.append(GlobalAveragePooling2D(name="gap")(x))
        if self.readout in ("gapgmp", "gmp"):
            feats.append(GlobalMaxPooling2D(name="gmp")(x))
        for o in self.occ:
            if o == "mask":
                m = QActivation("quantized_relu(1, 0)", name="occ_mask")(inp)   # 0.5 * (x > 0.25)
                feats.append(GlobalAveragePooling2D(name="occ_gap")(m))
            elif o == "in":
                feats.append(GlobalAveragePooling2D(name="in_gap")(inp))
                feats.append(GlobalMaxPooling2D(name="in_gmp")(inp))
            elif o.startswith("hist"):
                kh = int(o[4:] or 4)
                h = QConv2D(kh, (1, 1), use_bias=True, kernel_quantizer=_kq(),
                            bias_quantizer=_kq(), name="hist_conv")(inp)
                h = QActivation(AQ, name="hist_relu")(h)
                feats.append(GlobalAveragePooling2D(name="hist_gap")(h))
            else:
                raise ValueError(o)
        x = Concatenate(name="pool_concat")(feats) if len(feats) > 1 else feats[0]
        x = QDenseBatchnorm(self.head,
                            kernel_quantizer=quantized_bits(8, 1, 1, alpha=1.0),
                            bias_quantizer=quantized_bits(8, 3, 1, alpha=1.0),
                            name="dense1")(x)
        x = QActivation(AQ, name="relu_d1")(x)
        x = Dense(1, use_bias=True, name="dense2")(x)
        out = Activation("relu", name="outputs")(x)
        return Model(inp, out, name=self.name)


def multipliers(model):
    """Sum over conv layers of k*k*Cin*Cout + dense weights (no bias / BN)."""
    n = 0
    for l in model.layers:
        if hasattr(l, "kernel") and l.kernel is not None:
            n += int(l.kernel.shape.num_elements())
    return n


# ── Named configurations (trained as A_arch_*) ──────────────────────────────────
class S2FirstMax(ArchStudent):
    """A_arch_s2first: QConv 2x2 s2 (4) -> [QConv3x3(4) -> MaxPool2] -> [QConv3x3(6) -> MaxPool2]
    -> QConv3x3(8) @8x8 -> GAP+GMP -> QDenseBatchnorm(16) -> Dense(1). 1162 params, 1080 multipliers."""
    def __init__(self, input_shape=(64, 64, 1), **kw):
        super().__init__(input_shape, convs=[[4, 2, 2, 0], [4, 3, 1, 2], [6, 3, 1, 2], [8, 3, 1, 0]],
                         pool="max", name="S2FirstMax", **kw)


class R3MaxOccIn(ArchStudent):
    """A_arch_r3max_occin: full-res QConv3x3(3) -> MaxPool2 -> QConv3x3(4) -> MaxPool2 -> QConv3x3(6)
    -> MaxPool2 -> QConv3x3(8) @8x8 -> GAP+GMP, plus input occupancy GAP(quantized_relu(1,0)(x)) and
    GAP/GMP of the input -> QDenseBatchnorm(16) -> Dense(1). 1185 params, 1103 multipliers."""
    def __init__(self, input_shape=(64, 64, 1), **kw):
        super().__init__(input_shape, convs=[[3, 3, 1, 2], [4, 3, 1, 2], [6, 3, 1, 2], [8, 3, 1, 0]],
                         pool="max", occ=["mask", "in"], name="R3MaxOccIn", **kw)


class R3MaxHist4In(ArchStudent):
    """A_arch_r3max_hist4in: as R3MaxOccIn but occupancy = 1x1 QConv(4, bias) -> qrelu -> GAP
    (learnable charge-threshold counts) + input GAP/GMP. 1241 params, 1155 multipliers."""
    def __init__(self, input_shape=(64, 64, 1), **kw):
        super().__init__(input_shape, convs=[[3, 3, 1, 2], [4, 3, 1, 2], [6, 3, 1, 2], [8, 3, 1, 0]],
                         pool="max", occ=["hist4", "in"], name="R3MaxHist4In", **kw)
