"""
Neutrino plane-2 models — 64x64 input variants of LArTPC_RAD architectures.

FireflyT_ubV2_64  — teacher autoencoder, adapted from FireflyT_v1 (LArTPC_RAD/models.py)
                    Encoder: 4x AveragePooling(2,2) to 4x4 bottleneck (32x compression)
                    Decoder: 4x Conv2DTranspose(stride=2) back to 64x64

Firefly_uBV2_64   — student scorer, adapted from FireflyV3 (ICEBERG_RAD/models.py)
                    for 64x64 input.  Key features:
                      - conv1 (4x4, s=4) + conv2 (4x4, s=4) + conv3 (3x3, s=1)
                      - Dual GlobalAveragePooling2D + GlobalMaxPooling2D → Concatenate(16)
                        GAP captures global energy; GMP captures localized peaks.
                      - QDenseBatchnorm(16) → QDense(1, qbits(16,6)) + relu
                    Output: log1p(teacher_MSE × Y_SCALE) — invert with expm1 at inference.

Dimension trace (FireflyT_ubV2_64):
  (64, 64,  1) → Conv(20) → Pool → (32, 32, 20)
               → Conv(30) → Pool → (16, 16, 30)
               → Conv(40) → Pool → (8,   8, 40)
               → Conv(40) → Pool → (4,   4, 40)   ← 4th pool: 32x compression
               → Bottleneck Conv(8)  → (4, 4,  8)  = 128 values
               → Deconv(40, s=2)  → (8,   8, 40)
               → Deconv(40, s=2)  → (16, 16, 40)
               → Deconv(30, s=2)  → (32, 32, 30)
               → Deconv(20, s=2)  → (64, 64, 20)
               → Conv(1, relu)    → (64, 64,  1)

FireflyT_ubV2_128 — teacher autoencoder for 128x128 input (Option B).
                    Raw 256x512 patches pooled 2x4 → 128x128 instead of 4x8 → 64x64.
                    Encoder: 4x AveragePooling(2,2) to 8x8 bottleneck (512 values, 32x compression).
                    4x more spatial detail than FireflyT_ubV2_64 → better topology discrimination.

Dimension trace (FireflyT_ubV2_128):
  (128, 128, 1) → Conv(20) → Pool → (64, 64, 20)
                → Conv(30) → Pool → (32, 32, 30)
                → Conv(40) → Pool → (16, 16, 40)
                → Conv(40) → Pool → (8,   8, 40)
                → Bottleneck Conv(8)  → (8, 8,  8)  = 512 values (32x compression)
                → Deconv(40, s=2)  → (16, 16, 40)
                → Deconv(40, s=2)  → (32, 32, 40)
                → Deconv(30, s=2)  → (64, 64, 30)
                → Deconv(20, s=2)  → (128, 128, 20)
                → Conv(1, relu)    → (128, 128,  1)

Dimension trace (Firefly_uBV2_64):
  (64, 64, 1)
  → QConv2D(4, 4x4, stride=4, valid) → (16, 16, 4)
  → QConv2D(4, 4x4, stride=4, valid) → (4,   4, 4)
  → QConv2D(8, 3x3, stride=1, same)  → (4,   4, 8)
  → GAP → (8,)  GMP → (8,)  Concatenate → (16,)
  → QDenseBatchnorm(16) → QDense(1, qbits(16,6)) + relu
  Output: relu scalar
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Activation, AveragePooling2D, Concatenate, Conv2D, Conv2DTranspose,
    Flatten, GlobalAveragePooling2D, GlobalMaxPooling2D, Input,
)
from qkeras import QActivation, QConv2D, QDense, quantized_bits
from QDenseBatchnorm import QDenseBatchnorm


class FireflyT_ubV2_64:
    """
    Teacher autoencoder for 64x64 input.
    Adapted from FireflyT_v1 in LArTPC_RAD/models.py with an extra pooling stage.

    4 AveragePooling(2,2) stages compress 64x64 → 4x4 bottleneck (128 values, 32x
    compression vs the original 8x). This forces a much harder reconstruction task
    than the 3-pool version (512-value bottleneck, 8x compression), so signal events
    with unusual spatial topology incur distinctly higher reconstruction error.

    Compression comparison:
      3-pool (old): bottleneck 8x8x8  = 512  values from 4096 px → 8x  compression
      4-pool (new): bottleneck 4x4x8  = 128  values from 4096 px → 32x compression
    """

    def __init__(self, input_shape: tuple = (64, 64, 1)):
        self.input_shape = input_shape

    def get_model(self):
        inputs = Input(shape=self.input_shape, name="teacher_inputs_")

        # Encoder
        x = Conv2D(20, (3, 3), strides=1, padding="same", name="teacher_conv2d_1")(inputs)
        x = Activation("relu", name="teacher_relu_1")(x)
        x = AveragePooling2D((2, 2), name="teacher_pool_1")(x)          # → 32x32x20

        x = Conv2D(30, (3, 3), strides=1, padding="same", name="teacher_conv2d_2")(x)
        x = Activation("relu", name="teacher_relu_2")(x)
        x = AveragePooling2D((2, 2), name="teacher_pool_2")(x)          # → 16x16x30

        x = Conv2D(40, (3, 3), strides=1, padding="same", name="teacher_conv2d_3")(x)
        x = Activation("relu", name="teacher_relu_3")(x)
        x = AveragePooling2D((2, 2), name="teacher_pool_3")(x)          # → 8x8x40

        x = Conv2D(40, (3, 3), strides=1, padding="same", name="teacher_conv2d_4")(x)
        x = Activation("relu", name="teacher_relu_4")(x)
        x = AveragePooling2D((2, 2), name="teacher_pool_4")(x)          # → 4x4x40

        # Bottleneck: 4x4x8 = 128 values (32x compression)
        x = Conv2D(8, (3, 3), strides=1, padding="same", name="teacher_bottleneck")(x)
        x = Activation("relu", name="teacher_bottleneck_relu")(x)       # → 4x4x8

        # Decoder
        x = Conv2DTranspose(40, (3, 3), strides=2, padding="same", name="teacher_deconv_1")(x)
        x = Activation("relu", name="teacher_relu_5")(x)                # → 8x8x40

        x = Conv2DTranspose(40, (3, 3), strides=2, padding="same", name="teacher_deconv_2")(x)
        x = Activation("relu", name="teacher_relu_6")(x)                # → 16x16x40

        x = Conv2DTranspose(30, (3, 3), strides=2, padding="same", name="teacher_deconv_3")(x)
        x = Activation("relu", name="teacher_relu_7")(x)                # → 32x32x30

        x = Conv2DTranspose(20, (3, 3), strides=2, padding="same", name="teacher_deconv_4")(x)
        x = Activation("relu", name="teacher_relu_8")(x)                # → 64x64x20

        outputs = Conv2D(1, (3, 3), activation="relu", strides=1,
                         padding="same", name="teacher_outputs")(x)     # → 64x64x1

        return Model(inputs, outputs, name="FireflyT-ubV2-64")


class FireflyT_ubV2_128:
    """
    Teacher autoencoder for 128x128 input (Option B: higher-resolution teacher).
    Requires preprocessing with POOL_T=2, POOL_W=4 (neutrino_plane2_{sig,bg}_128.h5).

    Same compression ratio as FireflyT_ubV2_64 (32x), but operates on 4x more pixels
    at 4x finer spatial resolution — vertex topology, track angles, and cluster extent
    are preserved, giving the autoencoder a meaningful reconstruction challenge for
    signal events that the 64x64 teacher cannot see.

    Student still uses 64x64 input; it learns to predict scores from this teacher
    at train time, then runs independently at inference on 64x64 patches.
    """

    def __init__(self, input_shape: tuple = (128, 128, 1)):
        self.input_shape = input_shape

    def get_model(self):
        inputs = Input(shape=self.input_shape, name="teacher_inputs_")

        # Encoder
        x = Conv2D(20, (3, 3), strides=1, padding="same", name="teacher_conv2d_1")(inputs)
        x = Activation("relu", name="teacher_relu_1")(x)
        x = AveragePooling2D((2, 2), name="teacher_pool_1")(x)          # → 64x64x20

        x = Conv2D(30, (3, 3), strides=1, padding="same", name="teacher_conv2d_2")(x)
        x = Activation("relu", name="teacher_relu_2")(x)
        x = AveragePooling2D((2, 2), name="teacher_pool_2")(x)          # → 32x32x30

        x = Conv2D(40, (3, 3), strides=1, padding="same", name="teacher_conv2d_3")(x)
        x = Activation("relu", name="teacher_relu_3")(x)
        x = AveragePooling2D((2, 2), name="teacher_pool_3")(x)          # → 16x16x40

        x = Conv2D(40, (3, 3), strides=1, padding="same", name="teacher_conv2d_4")(x)
        x = Activation("relu", name="teacher_relu_4")(x)
        x = AveragePooling2D((2, 2), name="teacher_pool_4")(x)          # → 8x8x40

        # Bottleneck: 8x8x8 = 512 values (32x compression from 16,384 px)
        x = Conv2D(8, (3, 3), strides=1, padding="same", name="teacher_bottleneck")(x)
        x = Activation("relu", name="teacher_bottleneck_relu")(x)       # → 8x8x8

        # Decoder
        x = Conv2DTranspose(40, (3, 3), strides=2, padding="same", name="teacher_deconv_1")(x)
        x = Activation("relu", name="teacher_relu_5")(x)                # → 16x16x40

        x = Conv2DTranspose(40, (3, 3), strides=2, padding="same", name="teacher_deconv_2")(x)
        x = Activation("relu", name="teacher_relu_6")(x)                # → 32x32x40

        x = Conv2DTranspose(30, (3, 3), strides=2, padding="same", name="teacher_deconv_3")(x)
        x = Activation("relu", name="teacher_relu_7")(x)                # → 64x64x30

        x = Conv2DTranspose(20, (3, 3), strides=2, padding="same", name="teacher_deconv_4")(x)
        x = Activation("relu", name="teacher_relu_8")(x)                # → 128x128x20

        outputs = Conv2D(1, (3, 3), activation="relu", strides=1,
                         padding="same", name="teacher_outputs")(x)     # → 128x128x1

        return Model(inputs, outputs, name="FireflyT-ubV2-128")


class Firefly_uBV2_64:
    """
    Student scorer for 64x64 input.
    Adapted from FireflyV3 (ICEBERG_RAD/models.py) for 64x64 input.

    Key differences from old FireflyV1-style architecture that caused mean-collapse:
      - Adds conv3 (8 filters, 3x3) to build richer features before pooling.
      - Replaces AveragePooling2D → Flatten with dual GAP + GMP → Concatenate.
        GAP captures global energy (overall noise level); GMP captures peak
        activations (localised anomalies). Together they span the full dynamic
        range of the teacher score, preventing mean-collapse.
      - Output QDense uses quantized_bits(16, 6): 10 fractional bits, range [0, 64).
        Old (16, 16) = 0 fractional bits → weights are integers → output collapses.

    Output: log1p(teacher_MSE × Y_SCALE); invert with expm1 at inference.
    """

    def __init__(self, input_shape: tuple = (64, 64, 1)):
        self.input_shape = input_shape

    def get_model(self):
        inputs = Input(shape=self.input_shape, name="inputs_")

        x = QConv2D(
            4, (4, 4), strides=4, padding="valid",
            use_bias=False,
            kernel_quantizer=quantized_bits(16, 6, alpha=1.0),
            name="conv1",
        )(inputs)
        x = QActivation("quantized_relu(16, 6)", name="relu0")(x)       # → 16x16x4

        x = QConv2D(
            4, (4, 4), strides=4, padding="valid",
            use_bias=False,
            kernel_quantizer=quantized_bits(16, 6, alpha=1.0),
            name="conv2",
        )(x)
        x = QActivation("quantized_relu(16, 6)", name="relu1")(x)       # → 4x4x4

        x = QConv2D(
            8, (3, 3), strides=1, padding="same",
            use_bias=False,
            kernel_quantizer=quantized_bits(16, 6, alpha=1.0),
            name="conv3",
        )(x)
        x = QActivation("quantized_relu(16, 6)", name="relu2")(x)       # → 4x4x8

        # Dual pooling: GAP = global energy level, GMP = peak/localised response
        gap = GlobalAveragePooling2D(name="gap")(x)                     # → (8,)
        gmp = GlobalMaxPooling2D(name="gmp")(x)                         # → (8,)
        x = Concatenate(name="pool_concat")([gap, gmp])                 # → (16,)

        x = QDenseBatchnorm(
            16,
            kernel_quantizer=quantized_bits(8, 1, 1, alpha=1.0),
            bias_quantizer=quantized_bits(8, 3, 1, alpha=1.0),
            name="dense1",
        )(x)
        x = QActivation("quantized_relu(16, 6)", name="relu3")(x)

        x = QDense(
            1,
            kernel_quantizer=quantized_bits(16, 6, alpha=1.0),
            bias_quantizer=quantized_bits(16, 6, alpha=1.0),
            use_bias=True,
            name="dense2",
        )(x)
        outputs = Activation("relu", name="outputs")(x)

        return Model(inputs, outputs, name="Firefly_uBV2-64")
