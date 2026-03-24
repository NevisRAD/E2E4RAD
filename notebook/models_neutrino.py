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
                      - conv2 stride=2 (not 4) keeps 8x8 feature map for GAP/GMP
                      - QDense(16) + BatchNorm + relu → QDense(1, qbits(16,6)) + relu
                    Output: log1p(teacher_MSE × Y_SCALE) — invert with expm1 at inference.

Dimension trace (FireflyT_ubV2_64):
  (64, 64,  1) → Conv(20) → Pool → (32, 32, 20)
               → Conv(30) → Pool → (16, 16, 30)
               → Conv(40) → Pool → (8,   8, 40)
               → Conv(8)          → (8,   8,  8)  = 512 values  ← conv bottleneck
               → Deconv(40, s=2) → (16, 16, 40)
               → Deconv(30, s=2) → (32, 32, 30)
               → Deconv(1,  s=2, relu) → (64, 64,  1)

               
Dimension trace (Firefly_uBV2_64):
  (64, 64, 1)
  → QConv2D(4, 4x4, stride=4, same) → (16, 16, 4)
  → QConv2D(4, 4x4, stride=2, same) → (8,   8, 4)   stride=2 keeps 8x8 for pooling
  → QConv2D(8, 3x3, stride=1, same) → (8,   8, 8)
  → GAP → (8,)  GMP → (8,)  Concatenate → (16,)
  → QDense(16) + BN + relu → QDense(1, qbits(16,6)) + relu
  Output: relu scalar
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Activation, AveragePooling2D, Concatenate, Conv2D, Conv2DTranspose,
    Dense, Flatten, GlobalAveragePooling2D, GlobalMaxPooling2D, Input,
    LeakyReLU,
)
from qkeras import QActivation, QConv2D, QDense, quantized_bits
from QDenseBatchnorm import QDenseBatchnorm


class FireflyT_ubV2_64:
    """
    Teacher autoencoder for 64x64 input — mirrors FireflyT_v1 (ICEBERG) architecture.

    Encoder: Conv→Pool ×3  →  Conv bottleneck (8 filters, no Dense/Flatten)
    Decoder: DeConv ×3  →  Conv(1, relu)

    Dimension trace:
      (64,64,1) → Conv(20)→Pool → (32,32,20)
                → Conv(30)→Pool → (16,16,30)
                → Conv(40)→Pool → (8,8,40)
                → Conv(8)       → (8,8,8)    ← convolutional bottleneck (512 values)
                → DeConv(40,s=2) → (16,16,40)
                → DeConv(30,s=2) → (32,32,30)
                → DeConv(1,s=2,relu) → (64,64,1)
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

        # Convolutional bottleneck: 8x8x40 → 8x8x8 (512 values)
        x = Conv2D(8, (3, 3), strides=1, padding="same", name="teacher_bottleneck")(x)
        x = Activation("relu", name="teacher_bottleneck_relu")(x)

        # Decoder
        x = Conv2DTranspose(40, (3, 3), strides=2, padding="same", name="teacher_deconv_1")(x)
        x = Activation("relu", name="teacher_relu_4")(x)                # → 16x16x40

        x = Conv2DTranspose(30, (3, 3), strides=2, padding="same", name="teacher_deconv_2")(x)
        x = Activation("relu", name="teacher_relu_5")(x)                # → 32x32x30

        outputs = Conv2DTranspose(1, (3, 3), strides=2, activation="relu",
                                  padding="same", name="teacher_outputs")(x)  # → 64x64x1

        return Model(inputs, outputs, name="FireflyT-ubV2-64")


class FireflyT_ubV2_64_tight:
    """
    Tighter teacher autoencoder for 64x64 input.

    4 conv+pool stages compress to a 4x4 spatial map before the bottleneck,
    giving 64 bottleneck values (vs 512 in FireflyT_ubV2_64).  The aggressive
    compression forces the model to discard fine detail — background noise
    averages out and reconstructs well; neutrino topology (tracks, vertices)
    does not, producing higher per-hit MSE on signal.

    Dimension trace:
      (64,64,1) → Conv(20)→Pool → (32,32,20)
                → Conv(30)→Pool → (16,16,30)
                → Conv(40)→Pool → (8,8,40)
                → Conv(40)→Pool → (4,4,40)
                → Conv(4)       → (4,4,4)    ← 64-value bottleneck
                → DeConv(40,s=2) → (8,8,40)
                → DeConv(40,s=2) → (16,16,40)
                → DeConv(30,s=2) → (32,32,30)
                → DeConv(1,s=2,relu) → (64,64,1)
    """

    def __init__(self, input_shape: tuple = (64, 64, 1)):
        self.input_shape = input_shape

    def get_model(self):
        inputs = Input(shape=self.input_shape, name="teacher_inputs_")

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

        # Convolutional bottleneck: 4x4x40 → 4x4x4 (64 values, 8× tighter than base)
        x = Conv2D(4, (3, 3), strides=1, padding="same", name="teacher_bottleneck")(x)
        x = Activation("relu", name="teacher_bottleneck_relu")(x)

        x = Conv2DTranspose(40, (3, 3), strides=2, padding="same", name="teacher_deconv_1")(x)
        x = Activation("relu", name="teacher_relu_5")(x)                # → 8x8x40

        x = Conv2DTranspose(40, (3, 3), strides=2, padding="same", name="teacher_deconv_2")(x)
        x = Activation("relu", name="teacher_relu_6")(x)                # → 16x16x40

        x = Conv2DTranspose(30, (3, 3), strides=2, padding="same", name="teacher_deconv_3")(x)
        x = Activation("relu", name="teacher_relu_7")(x)                # → 32x32x30

        outputs = Conv2DTranspose(1, (3, 3), strides=2, activation="relu",
                                  padding="same", name="teacher_outputs")(x)   # → 64x64x1

        return Model(inputs, outputs, name="FireflyT-ubV2-64-tight")


class Firefly_uBV2_64:
    """
    Student scorer for 64x64 input.
    Mirrors FireflyV3 (ICEBERG_RAD/models.py) scaled to 64x64.
    Requires Keras 2 / TF 2.x environment for QDenseBatchnorm to work correctly.

    Architecture:
      QConv2D(4, 4x4, s=4) → QConv2D(4, 4x4, s=2) → QConv2D(8, 3x3, s=1)
      → dual GAP+GMP → QDenseBatchnorm(16) + relu → Dense(1, float) + relu
      ~1200 trainable parameters; float output head for unbounded score range

    conv2 uses stride=2 (not 4) to keep 8x8 feature map before pooling,
    matching the 8x8 spatial map in ICEBERG FireflyV3.

    Output: log1p(teacher_MSE × Y_SCALE); invert with expm1 at inference.
    """

    def __init__(self, input_shape: tuple = (64, 64, 1)):
        self.input_shape = input_shape

    def get_model(self):
        inputs = Input(shape=self.input_shape, name="inputs_")

        x = QConv2D(
            4, (4, 4), strides=4, padding="same",
            use_bias=False,
            kernel_quantizer=quantized_bits(16, 6, alpha=1.0),
            name="conv1",
        )(inputs)
        x = QActivation("quantized_relu(16, 6)", name="relu0")(x)       # → 16x16x4

        x = QConv2D(
            4, (4, 4), strides=2, padding="same",
            use_bias=False,
            kernel_quantizer=quantized_bits(16, 6, alpha=1.0),
            name="conv2",
        )(x)
        x = QActivation("quantized_relu(16, 6)", name="relu1")(x)       # → 8x8x4

        x = QConv2D(
            8, (3, 3), strides=1, padding="same",
            use_bias=False,
            kernel_quantizer=quantized_bits(16, 6, alpha=1.0),
            name="conv3",
        )(x)
        x = QActivation("quantized_relu(16, 6)", name="relu2")(x)       # → 8x8x8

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

        x = Dense(1, use_bias=True, name="dense2")(x)
        outputs = Activation("relu", name="outputs")(x)

        return Model(inputs, outputs, name="Firefly_uBV2-64")


class Firefly_uBV2_64_5k:
    """
    Larger student scorer for 64x64 input — ~5600 trainable parameters.
    Same structural pattern as Firefly_uBV2_64 but with more filters and a
    float-precision output head to allow unbounded score range.

    Key change vs Firefly_uBV2_64: the final Dense(1)+relu layer is standard
    float (not QDense) so the output is not quantization-limited.  All upstream
    conv/dense layers remain quantized for HLS compatibility.

    Dimension trace:
      (64, 64, 1)
      → QConv2D(8,  4x4, s=4) → (16, 16,  8)
      → QConv2D(16, 4x4, s=2) → (8,   8, 16)
      → QConv2D(16, 3x3, s=1) → (8,   8, 16)
      → GAP → (16,)  GMP → (16,)  Concat → (32,)
      → QDenseBatchnorm(32) + relu → Dense(1, float) + relu
      ≈ 5600 params
    """

    def __init__(self, input_shape: tuple = (64, 64, 1)):
        self.input_shape = input_shape

    def get_model(self):
        inputs = Input(shape=self.input_shape, name="inputs_")

        x = QConv2D(
            8, (4, 4), strides=4, padding="same",
            use_bias=False,
            kernel_quantizer=quantized_bits(16, 6, alpha=1.0),
            name="conv1",
        )(inputs)
        x = QActivation("quantized_relu(16, 6)", name="relu0")(x)       # → 16x16x8

        x = QConv2D(
            16, (4, 4), strides=2, padding="same",
            use_bias=False,
            kernel_quantizer=quantized_bits(16, 6, alpha=1.0),
            name="conv2",
        )(x)
        x = QActivation("quantized_relu(16, 6)", name="relu1")(x)       # → 8x8x16

        x = QConv2D(
            16, (3, 3), strides=1, padding="same",
            use_bias=False,
            kernel_quantizer=quantized_bits(16, 6, alpha=1.0),
            name="conv3",
        )(x)
        x = QActivation("quantized_relu(16, 6)", name="relu2")(x)       # → 8x8x16

        gap = GlobalAveragePooling2D(name="gap")(x)                     # → (16,)
        gmp = GlobalMaxPooling2D(name="gmp")(x)                         # → (16,)
        x = Concatenate(name="pool_concat")([gap, gmp])                 # → (32,)

        x = QDenseBatchnorm(
            32,
            kernel_quantizer=quantized_bits(8, 1, 1, alpha=1.0),
            bias_quantizer=quantized_bits(8, 3, 1, alpha=1.0),
            name="dense1",
        )(x)
        x = QActivation("quantized_relu(16, 6)", name="relu3")(x)

        # Float-precision final layer: allows unbounded output range so the
        # student can produce high scores for extreme signal patches.
        # All upstream layers remain quantized.
        x = Dense(1, use_bias=True, name="dense2")(x)
        outputs = Activation("relu", name="outputs")(x)

        return Model(inputs, outputs, name="Firefly_uBV2-64-5k")


class Firefly_uBV2_64_kd:
    """
    kd4ad-inspired student scorer for 64x64 input — ~970 trainable parameters.

    Key differences from Firefly_uBV2_64:
      - Flatten → Dense(1) instead of GAP+GMP → Dense: preserves ALL spatial
        topology information (vertices, tracks, multi-hit clusters) — the
        features that distinguish neutrino signal from background.
      - LeakyReLU(0.3) instead of quantized_relu: negative values flow back
        during training; improves gradient signal for the rare high-score patches.
      - No relu on output: unbounded scalar allows confident "normal" predictions
        to go negative, sharpening bg/sig separation.
      - padding="valid" + AveragePooling2D: mirrors kd4ad StudentC architecture.
      - Quantized conv layers kept for HLS compatibility; float output head.

    Dimension trace (input 64x64x1):
      → QConv2D(8,  3x3, valid) → LeakyReLU → (62, 62,  8)
      → AveragePooling2D(2)     →             (31, 31,  8)
      → QConv2D(8,  3x3, valid) → LeakyReLU → (29, 29,  8)
      → AveragePooling2D(2)     →             (14, 14,  8)
      → QConv2D(4,  3x3, s=4, valid) → LeakyReLU → (3, 3, 4)  = 36 values
      → Flatten → (36,)
      → Dense(1, float)  — no output activation
      ≈ 970 params
    """

    def __init__(self, input_shape: tuple = (64, 64, 1)):
        self.input_shape = input_shape

    def get_model(self):
        inputs = Input(shape=self.input_shape, name="inputs_")

        x = QConv2D(
            8, (3, 3), strides=1, padding="valid",
            use_bias=False,
            kernel_quantizer=quantized_bits(16, 6, alpha=1.0),
            name="conv1",
        )(inputs)
        x = LeakyReLU(alpha=0.3, name="lrelu0")(x)             # → 62x62x8

        x = AveragePooling2D((2, 2), name="pool1")(x)                   # → 31x31x8

        x = QConv2D(
            8, (3, 3), strides=1, padding="valid",
            use_bias=False,
            kernel_quantizer=quantized_bits(16, 6, alpha=1.0),
            name="conv2",
        )(x)
        x = LeakyReLU(alpha=0.3, name="lrelu1")(x)             # → 29x29x8

        x = AveragePooling2D((2, 2), name="pool2")(x)                   # → 14x14x8

        x = QConv2D(
            4, (3, 3), strides=4, padding="valid",
            use_bias=False,
            kernel_quantizer=quantized_bits(16, 6, alpha=1.0),
            name="conv3",
        )(x)
        x = LeakyReLU(alpha=0.3, name="lrelu2")(x)             # → 3x3x4

        x = Flatten(name="flatten")(x)                                  # → 36

        outputs = Dense(1, use_bias=True, name="output")(x)             # unbounded scalar

        return Model(inputs, outputs, name="Firefly_uBV2-64-kd")


class Firefly_uBV2_64_stud:
    """
    Student scorer for 64x64 input — ~960 trainable parameters.
    Designed for co-learning with a non-stationary teacher target (hls4ml-compatible).

    Problem with Firefly_uBV2_64 / _kd:
      QDenseBatchnorm uses quantized_bits(8,1,1) weights — only 1 integer bit,
      leaving 7 fractional bits.  Gradients through such a tightly quantized dense
      layer are extremely noisy, preventing convergence when the teacher target
      distribution is shifting (co-learning).

    Solution:
      Keep QConv2D for all conv layers (FPGA critical path, hls4ml-compatible).
      Replace QDenseBatchnorm with standard Dense + BatchNormalization.
      Standard float Dense has smooth gradients; BN stabilises activations as
      the teacher target distribution evolves.  The dense head is still
      synthesisable by hls4ml as-is (integer arithmetic with ap_fixed types).

    Other changes vs Firefly_uBV2_64:
      - LeakyReLU(0.1) instead of quantized_relu: gradient flows for negative
        pre-activations during early co-learning epochs.
      - No output activation: unbounded scalar matches log1p regression target.
      - GAP + GMP preserved: dual pooling is the key discriminator for neutrino
        topology (GAP = global energy, GMP = localised peak / vertex).

    Dimension trace (input 64x64x1):
      → QConv2D(4, 4x4, s=4, same, no bias) → LeakyReLU → (16, 16, 4)   [ 64]
      → QConv2D(4, 4x4, s=2, same, no bias) → LeakyReLU → ( 8,  8, 4)   [256]
      → QConv2D(8, 3x3, s=1, same, no bias) → LeakyReLU → ( 8,  8, 8)   [288]
      → GAP → (8,)  GMP → (8,)  Concat → (16,)
      → Dense(16) + BatchNorm + LeakyReLU                                 [272+64]
      → Dense(1)  — no output activation                                  [ 17]
      ≈ 961 params
    """

    def __init__(self, input_shape: tuple = (64, 64, 1)):
        self.input_shape = input_shape

    def get_model(self):
        from tensorflow.keras.layers import BatchNormalization

        inputs = Input(shape=self.input_shape, name="inputs_")

        x = QConv2D(
            4, (4, 4), strides=4, padding="same",
            use_bias=False,
            kernel_quantizer=quantized_bits(16, 6, alpha=1.0),
            name="conv1",
        )(inputs)
        x = LeakyReLU(alpha=0.1, name="lrelu0")(x)                      # → 16x16x4

        x = QConv2D(
            4, (4, 4), strides=2, padding="same",
            use_bias=False,
            kernel_quantizer=quantized_bits(16, 6, alpha=1.0),
            name="conv2",
        )(x)
        x = LeakyReLU(alpha=0.1, name="lrelu1")(x)                      # → 8x8x4

        x = QConv2D(
            8, (3, 3), strides=1, padding="same",
            use_bias=False,
            kernel_quantizer=quantized_bits(16, 6, alpha=1.0),
            name="conv3",
        )(x)
        x = LeakyReLU(alpha=0.1, name="lrelu2")(x)                      # → 8x8x8

        gap = GlobalAveragePooling2D(name="gap")(x)                      # → (8,)
        gmp = GlobalMaxPooling2D(name="gmp")(x)                          # → (8,)
        x   = Concatenate(name="pool_concat")([gap, gmp])                # → (16,)

        x = Dense(16, use_bias=True, name="dense1")(x)
        x = BatchNormalization(name="bn1")(x)
        x = LeakyReLU(alpha=0.1, name="lrelu3")(x)

        outputs = Dense(1, use_bias=True, name="output")(x)             # unbounded scalar

        return Model(inputs, outputs, name="Firefly_uBV2-64-stud")
