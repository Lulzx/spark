"""Fuse bias, scaling and ReLU6 after a NumPy matrix multiplication."""
import numpy as np

from .runtime import execute


def activate(x, bias, scale):
    return ((x + bias) * scale).clip(0, 6),


def run(compiler, cp):
    rng = np.random.default_rng(4)
    x = rng.standard_normal((1025, 32), dtype=np.float32)
    weights = rng.standard_normal((32, 64), dtype=np.float32)
    values = x @ weights
    bias = rng.standard_normal(64, dtype=np.float32)
    scale = rng.uniform(0.1, 2, 64).astype(np.float32)
    expected = np.clip((values + bias) * scale, 0, 6)
    # Spark's arrays ABI needs fully expanded inputs, including per-channel terms.
    inputs = (values, np.broadcast_to(bias, values.shape), np.broadcast_to(scale, values.shape))
    execute(compiler, "NumPy post-processing", activate, inputs, [expected], cp)
