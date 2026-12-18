"""Front end of the sparse / pooled students: 64x64 normalised image -> pooled unsigned fixed-point image.

The distillation cache holds X = clip(log1p(q) / DMAX, 0, 1) on the 64x64 grid (q: pooled ADC, pixels below 50 ADC
are zero).  The front end undoes the log, sum-pools the charge over pool x pool pixels, zeroes cells at or below
``thr`` ADC, takes the log again and quantises to ``bits`` unsigned fractional bits:

    q = expm1(X * DMAX);  Q = sum over pool x pool;  Q <= thr -> 0
    x = log1p(Q) / log1p(pool^2 * expm1(DMAX));      v = min(rint(x * 2^bits), 2^bits - 1);   input = v * 2^-bits

``v`` (integer) is the reference for the firmware input: a cell is active when v > 0, and the sparse CNN keeps the
first N_max active cells in raster order (row, then column), as hls4ml's sparse_input_reduce does.
NumPy only; train.py has the same arithmetic in TensorFlow for the augmented training batches.
"""
from dataclasses import asdict, dataclass

import numpy as np

DMAX = 7.7534297          # norm_params.npy[1] of the student_qkeras model dir (log1p of the 99th percentile charge)
SIZE = 64


@dataclass
class FrontEnd:
    pool: int = 2          # sum-pooling factor on the 64x64 image (1, 2, 4, 8)
    thr: float = 0.0       # cells with pooled charge <= thr ADC are zeroed
    bits: int = 10         # unsigned input format ufixed<bits, 0>

    def asdict(self):
        return asdict(self)

    @property
    def shape(self):
        return (SIZE // self.pool, SIZE // self.pool)

    @property
    def scale(self):
        return 2.0 ** -self.bits

    @property
    def lognorm(self):
        return float(np.log1p(self.pool ** 2 * np.expm1(DMAX)))

    def to_v(self, X):
        """X: (N, 64, 64[, 1]) normalised float -> v: (N, H, W) uint16."""
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 4:
            X = X[..., 0]
        n, p = len(X), self.pool
        h, w = self.shape
        q = np.expm1(X.astype(np.float64) * DMAX).reshape(n, h, p, w, p).sum(axis=(2, 4))
        q[q <= max(self.thr, 1e-6)] = 0.0
        v = np.minimum(np.rint(np.log1p(q) / self.lognorm * 2 ** self.bits), 2 ** self.bits - 1)
        return v.astype(np.uint16)

    def to_x(self, v):
        """Integer image -> model input (N, H, W, 1) float32."""
        return (np.asarray(v, dtype=np.float32) * self.scale)[..., None]

    def __call__(self, X, batch=8192):
        return np.concatenate([self.to_x(self.to_v(X[i:i + batch])) for i in range(0, len(X), batch)])


def n_active(v):
    return (np.asarray(v).reshape(len(v), -1) > 0).sum(axis=1)


def truncate(v, n_max):
    """Keep the first n_max active cells in raster order, zero the rest (what InputReduce / the firmware keep)."""
    v = np.asarray(v)
    flat = v.reshape(len(v), -1)
    keep = np.cumsum(flat > 0, axis=1) <= n_max
    return (flat * keep).reshape(v.shape)
