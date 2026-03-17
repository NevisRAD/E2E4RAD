"""
Neutrino plane-2 models — 64x64 input variants of LArTPC_RAD architectures.

FireflyT_v1_64   — teacher autoencoder, adapted from FireflyT_v1 (LArTPC_RAD/models.py)
                   Encoder: 3x AveragePooling(2,2) to 8x8 bottleneck
                   Decoder: 3x Conv2DTranspose(stride=2) back to 64x64

FireflyV1_64     — student scorer, adapted from FireflyV1 (LArTPC_RAD/models.py)
                   Two strided QConv2D(4x4, stride=4) + AvgPool + Flatten + QDense
                   Output: log1p(teacher_MSE) — non-negative float

Dimension trace (FireflyT_v1_64):
  (64, 64,  1) → Conv(20) → Pool → (32, 32, 20)
               → Conv(30) → Pool → (16, 16, 30)
               → Conv(40) → Pool → (8,   8, 40)
               → Bottleneck Conv(8)  → (8, 8,  8)
               → Deconv(40, s=2)  → (16, 16, 40)
               → Deconv(30, s=2)  → (32, 32, 30)
               → Deconv(20, s=2)  → (64, 64, 20)
               → Conv(1, relu)    → (64, 64,  1)

Dimension trace (FireflyV1_64):
  (64, 64, 1)
  → QConv2D(4, 4x4, stride=4, valid) → (16, 16, 4)
  → QConv2D(4, 4x4, stride=4, valid) → (4,   4, 4)
  → AveragePooling2D(2,2)            → (2,   2, 4)
  → Flatten                          → 16
  → QDenseBatchnorm(16) → QDense(1, bias)
  Output: relu scalar
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Activation, AveragePooling2D, Conv2D, Conv2DTranspose,
    Flatten, Input,
)
from qkeras import QActivation, QConv2D, QDense, quantized_bits
from QDenseBatchnorm import QDenseBatchnorm


class FireflyT_ubV2_64:
    """
    Teacher autoencoder for 64x64 input.
    Adapted from FireflyT_v1 in LArTPC_RAD/models.py — hardcoded 240x256 Reshape
    replaced by a general (H, W, 1) input; filter counts and pooling depth kept the same.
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

        # Bottleneck
        x = Conv2D(8, (3, 3), strides=1, padding="same", name="teacher_bottleneck")(x)
        x = Activation("relu", name="teacher_bottleneck_relu")(x)       # → 8x8x8

        # Decoder
        x = Conv2DTranspose(40, (3, 3), strides=2, padding="same", name="teacher_deconv_1")(x)
        x = Activation("relu", name="teacher_relu_4")(x)                # → 16x16x40

        x = Conv2DTranspose(30, (3, 3), strides=2, padding="same", name="teacher_deconv_2")(x)
        x = Activation("relu", name="teacher_relu_5")(x)                # → 32x32x30

        x = Conv2DTranspose(20, (3, 3), strides=2, padding="same", name="teacher_deconv_3")(x)
        x = Activation("relu", name="teacher_relu_6")(x)                # → 64x64x20

        outputs = Conv2D(1, (3, 3), activation="relu", strides=1,
                         padding="same", name="teacher_outputs")(x)     # → 64x64x1

        return Model(inputs, outputs, name="FireflyT-ubV2-64")


class Firefly_uBV2_64:
    """
    Student scorer for 64x64 input.
    Adapted from FireflyV1 in LArTPC_RAD/models.py — input changed from (64, 32, 1)
    to (64, 64, 1); all quantisation settings and topology kept identical.

    Output: log1p(teacher_MSE) — non-negative float; invert with expm1 at inference.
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

        x = AveragePooling2D((2, 2), name="pool")(x)                    # → 2x2x4
        x = Flatten(name="flatten")(x)                                  # → 16
        x = QDenseBatchnorm(
            16,
            kernel_quantizer=quantized_bits(8, 1, 1, alpha=1.0),
            bias_quantizer=quantized_bits(8, 3, 1, alpha=1.0),
            name="dense1",
        )(x)
        x = QActivation("quantized_relu(16, 6)", name="relu2")(x)

        outputs = QDense(
            1,
            kernel_quantizer=quantized_bits(16, 16, alpha=1.0),
            bias_quantizer=quantized_bits(16, 16, alpha=1.0),
            use_bias=True,
            name="dense2",
        )(x)
        outputs = Activation("relu", name="outputs")(outputs)

        return Model(inputs, outputs, name="Firefly_uBV2-64")
