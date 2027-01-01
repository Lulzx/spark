"""Score a synthetic series using a moving average and lagged differences."""
import numpy as np

from .runtime import execute


def signal(price, average, momentum, volume):
    return (price - average) * momentum + volume * 0.125,


def run(compiler, cp):
    rng = np.random.default_rng(5)
    prices = rng.integers(100, 1000, 16400).astype(np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(prices, 16)
    average = windows.mean(axis=1)
    momentum = windows[:, -1] - windows[:, 0]
    volume = rng.integers(1, 100, len(windows)).astype(np.float32)
    expected = (prices[15:] - average) * momentum + volume / 8
    execute(compiler, "Rolling signal", signal,
            (prices[15:], average, momentum, volume), [expected], cp)
