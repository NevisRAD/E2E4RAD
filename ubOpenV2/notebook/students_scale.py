"""
Students for the capacity study (Track B): ablation ladder + scaling curve.

All classes: __init__(self, input_shape, **kwargs), get_model() -> Keras Model.
Train with:
  python distill_frozen.py --run B_scale_x --model students_scale:QFirefly --model-kwargs '{"w": 2}'

ScaleCNN is the generic builder; the named classes are thin presets.
  quant=True  : QConv2D(kernel quantized_bits(16,6)) + QActivation(quantized_relu(16,6)),
                QDenseBatchnorm(kernel qbits(8,1,1), bias qbits(8,3,1)), final float Dense(1)+relu
                (identical layer types / quantizers to models_neutrino.Firefly_uBV2_64; hls4ml-compatible).
  quant=False : float twin (Conv2D [+BN] + ReLU, Dense + BN + ReLU, Dense(1)+relu).

count_multipliers(model) = sum over conv/dense kernels of k*k*Cin*Cout (= number of kernel weights);
at hls4ml reuse factor 1 the DSP count is roughly proportional to it.
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Activation, AveragePooling2D, BatchNormalization, Concatenate, Conv2D, Dense,
    GlobalAveragePooling2D, GlobalMaxPooling2D, Input, MaxPooling2D,
)
from qkeras import QActivation, QConv2D, quantized_bits
from QDenseBatchnorm import QDenseBatchnorm


def _r(x):
    return max(1, int(round(x)))


class ScaleCNN:
    """
    Generic conv scorer:  [conv(k,s) -> relu -> pool(p)] x N -> GAP||GMP -> [dense+BN+relu] x M -> Dense(1) -> relu

    filters, kernels, strides, pools: per-conv lists (pool 1 = no pooling; pool_type avg|max)
    dense: list of hidden dense widths
    quant: QKeras layers (see module doc) or plain float layers
    conv_bn: BatchNorm after each float conv (float only)
    conv_bias: conv bias (quantized students follow the paper student: no bias)
    dense_kq, dense_bq: (bits, integer) of the QDenseBatchnorm kernel / bias quantizers (paper: (8,1), (8,3))
    """

    def __init__(self, input_shape=(64, 64, 1), filters=(4, 4, 8), kernels=(4, 4, 3), strides=(4, 2, 1),
                 pools=(1, 1, 1), dense=(16,), quant=True, conv_bn=False, conv_bias=False,
                 pool_type="avg", name="ScaleCNN", dense_kq=(8, 1), dense_bq=(8, 3)):
        self.input_shape = tuple(input_shape)
        self.filters, self.kernels, self.strides, self.pools = list(filters), list(kernels), list(strides), list(pools)
        assert len(self.filters) == len(self.kernels) == len(self.strides) == len(self.pools)
        self.dense = list(dense)
        self.quant, self.conv_bn, self.conv_bias = quant, conv_bn, conv_bias
        self.pool_type, self.name = pool_type, name
        # QDenseBatchnorm quantizers (bits, integer): paper default (8,1)/(8,3) clips the BN-folded kernel at +-2;
        # (16,6)/(16,6) matches the conv kernels and removes the clipping.
        self.dense_kq, self.dense_bq = tuple(dense_kq), tuple(dense_bq)

    def get_model(self):
        Pool = AveragePooling2D if self.pool_type == "avg" else MaxPooling2D
        inputs = Input(shape=self.input_shape, name="inputs_")
        x = inputs
        for i, (f, k, s, p) in enumerate(zip(self.filters, self.kernels, self.strides, self.pools)):
            if self.quant:
                x = QConv2D(f, (k, k), strides=s, padding="same", use_bias=self.conv_bias,
                            kernel_quantizer=quantized_bits(16, 6, alpha=1.0),
                            bias_quantizer=quantized_bits(16, 6, alpha=1.0) if self.conv_bias else None,
                            name=f"conv{i + 1}")(x)
                x = QActivation("quantized_relu(16, 6)", name=f"relu{i}")(x)
            else:
                x = Conv2D(f, (k, k), strides=s, padding="same", use_bias=self.conv_bias and not self.conv_bn,
                           name=f"conv{i + 1}")(x)
                if self.conv_bn:
                    x = BatchNormalization(name=f"bn_conv{i + 1}")(x)
                x = Activation("relu", name=f"relu{i}")(x)
            if p > 1:
                x = Pool((p, p), name=f"pool{i + 1}")(x)

        gap = GlobalAveragePooling2D(name="gap")(x)
        gmp = GlobalMaxPooling2D(name="gmp")(x)
        x = Concatenate(name="pool_concat")([gap, gmp])

        for j, u in enumerate(self.dense):
            if self.quant:
                x = QDenseBatchnorm(u, kernel_quantizer=quantized_bits(*self.dense_kq, 1, alpha=1.0),
                                    bias_quantizer=quantized_bits(*self.dense_bq, 1, alpha=1.0), name=f"dense{j + 1}")(x)
                x = QActivation("quantized_relu(16, 6)", name=f"relu_d{j + 1}")(x)
            else:
                x = Dense(u, use_bias=True, name=f"dense{j + 1}")(x)
                x = BatchNormalization(name=f"bn_d{j + 1}")(x)
                x = Activation("relu", name=f"relu_d{j + 1}")(x)

        x = Dense(1, use_bias=True, name=f"dense{len(self.dense) + 1}")(x)
        outputs = Activation("relu", name="outputs")(x)
        return Model(inputs, outputs, name=self.name)


class QFirefly(ScaleCNN):
    """Firefly_uBV2_64 topology with width multiplier w: QConv 4w(4x4,s4) / 4w(4x4,s2) / 8w(3x3,s1), QDenseBN 16w.
    w=1 reproduces models_neutrino.Firefly_uBV2_64. Optional extra 3x3 stride-1 convs at 8w (depth)."""

    def __init__(self, input_shape=(64, 64, 1), w=1.0, extra=0, quant=True, dense_w=None, **kw):
        f = [_r(4 * w), _r(4 * w), _r(8 * w)] + [_r(8 * w)] * extra
        super().__init__(input_shape, filters=f, kernels=[4, 4] + [3] * (1 + extra), strides=[4, 2] + [1] * (1 + extra),
                         pools=[1] * len(f), dense=[_r(16 * (dense_w or w))], quant=quant,
                         name=f"QFirefly_w{w}_x{extra}" if quant else f"FFirefly_w{w}_x{extra}", **kw)


class FFirefly(QFirefly):
    """Float twin of QFirefly (plain Conv2D / Dense+BN; no conv bias, same as the quantized student)."""

    def __init__(self, input_shape=(64, 64, 1), w=1.0, extra=0, **kw):
        super().__init__(input_shape, w=w, extra=extra, quant=False, **kw)


class QRes(ScaleCNN):
    """Resolution-preserving quantized student: 3x3 stride-1 convs + 2x2 avg pooling instead of strided 4x4.
      (64,64,1) -> QConv(c1,3x3)->pool4 -> (16,16) -> QConv(c2,3x3)->pool2 -> (8,8) -> QConv(c3,3x3) -> GAP||GMP -> QDBN(16w)
    c = (4w, 4w, 8w). first_pool=4 keeps the 64x64 stride-1 first conv but pools 4x4 (as fast as possible downstream)."""

    def __init__(self, input_shape=(64, 64, 1), w=1.0, first_pool=4, pool_type="avg", **kw):
        f = [_r(4 * w), _r(4 * w), _r(8 * w)]
        pools = [first_pool, 8 // first_pool if first_pool < 8 else 1, 1]
        super().__init__(input_shape, filters=f, kernels=[3, 3, 3], strides=[1, 1, 1], pools=pools,
                         dense=[_r(16 * w)], quant=True, pool_type=pool_type, name=f"QRes_w{w}", **kw)


class FloatCeiling(ScaleCNN):
    """Float CNN regressor ceiling: teacher-encoder widths 20/30/40/40 (3x3, stride 1) + 2x2 avg pool, BN,
    GAP||GMP -> Dense(64)+BN+relu -> Dense(1)+relu.  ~37k params."""

    def __init__(self, input_shape=(64, 64, 1), filters=(20, 30, 40, 40), dense=(64,), conv_bn=True, **kw):
        super().__init__(input_shape, filters=filters, kernels=[3] * len(filters), strides=[1] * len(filters),
                         pools=[2] * len(filters), dense=dense, quant=False, conv_bn=conv_bn, conv_bias=True,
                         name="FloatCeiling", **kw)


class QDeep(ScaleCNN):
    """Quantized version of the FloatCeiling topology (resolution-preserving, 4 stages):
    QConv(3x3,s1) -> pool2, x4 with filters (f1,f2,f3,f4) = round(w*(4,6,8,8)), then GAP||GMP -> QDBN(16w).
    Spatial: 64 -> 32 -> 16 -> 8 -> 4.  w=5 = 20/30/40/40 (the teacher-encoder widths, quantized)."""

    def __init__(self, input_shape=(64, 64, 1), w=1.0, filters=None, dense_w=None, **kw):
        f = list(filters) if filters else [_r(4 * w), _r(6 * w), _r(8 * w), _r(8 * w)]
        super().__init__(input_shape, filters=f, kernels=[3] * len(f), strides=[1] * len(f), pools=[2] * len(f),
                         dense=[_r(16 * (dense_w or w))], quant=True, name=f"QDeep_w{w}", **kw)


class FDeep(ScaleCNN):
    """Float twin of QDeep (no conv BN, no conv bias), used as a ~10-20k float teacher assistant."""

    def __init__(self, input_shape=(64, 64, 1), w=1.0, conv_bn=False, **kw):
        f = [_r(4 * w), _r(6 * w), _r(8 * w), _r(8 * w)]
        super().__init__(input_shape, filters=f, kernels=[3] * 4, strides=[1] * 4, pools=[2] * 4,
                         dense=[_r(16 * w)], quant=False, conv_bn=conv_bn, name=f"FDeep_w{w}", **kw)


class QS2Max(ScaleCNN):
    """Width-multiplied students_arch.S2FirstMax (architecture-agent stem):
      QConv(4w, 2x2, s2) -> QConv(4w, 3x3) -> MaxPool2 -> QConv(6w, 3x3) -> MaxPool2 -> QConv(8w, 3x3) @8x8
      -> GAP||GMP -> QDenseBatchnorm(16w) -> Dense(1) -> relu.
    w=1 is layer-for-layer S2FirstMax (1162 params). dense_kq/dense_bq=(16,6) removes the +-2 folded-kernel clip."""

    def __init__(self, input_shape=(64, 64, 1), w=1.0, dense_w=None, pool_type="max", **kw):
        f = [_r(4 * w), _r(4 * w), _r(6 * w), _r(8 * w)]
        super().__init__(input_shape, filters=f, kernels=[2, 3, 3, 3], strides=[2, 1, 1, 1], pools=[1, 2, 2, 1],
                         dense=[_r(16 * (dense_w or w))], quant=True, pool_type=pool_type, name=f"QS2Max_w{w}", **kw)


def count_multipliers(model):
    """Sum of k*k*Cin*Cout over conv kernels + Cin*Cout over dense kernels (incl. final Dense(1))."""
    n = 0
    for l in model.layers:
        k = getattr(l, "kernel", None)
        if k is not None:
            n += int(k.shape.num_elements())
    return n


if __name__ == "__main__":
    import json
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
    specs = [("QFirefly", {"w": w}) for w in (1, 1.5, 2, 3, 4, 5)] + \
            [("QFirefly", {"w": 2, "extra": 1}), ("QFirefly", {"w": 3, "extra": 1}),
             ("QRes", {"w": 1}), ("QRes", {"w": 2}), ("QRes", {"w": 3}), ("QDeep", {"w": 1}), ("QDeep", {"w": 1.5}), ("QDeep", {"w": 2}), ("QDeep", {"w": 3}), ("QDeep", {"w": 5}), ("FDeep", {"w": 3}), ("FDeep", {"w": 5}),
             ("FFirefly", {"w": 1}), ("FFirefly", {"w": 4}), ("FloatCeiling", {})]
    for cls, kw in specs:
        m = globals()[cls]((64, 64, 1), **kw).get_model()
        tr = int(sum(v.shape.num_elements() for v in m.trainable_weights))
        print(f"{cls:13s} {json.dumps(kw):24s} params={m.count_params():6d} trainable={tr:6d} mult={count_multipliers(m):6d}")
    import models_neutrino as mn
    for c in ("Firefly_uBV2_64", "Firefly_uBV2_64_5k"):
        m = getattr(mn, c)((64, 64, 1)).get_model()
        print(f"{c:22s} params={m.count_params():6d} mult={count_multipliers(m):6d}")
