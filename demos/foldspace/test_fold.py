"""Check the emitted fold against an independent vector implementation."""
import unittest

import numpy as np

from demos.runtime import compare, evaluate, inspect
from spark import Compiler
from . import build, PRESETS


def reference(points, params):
    scale, twist, tilt, a, b, c = params

    def turn(u, v, angle):
        theta = np.deg2rad(angle)
        co, si = np.float32(np.cos(theta)), np.float32(np.sin(theta))
        return co * u - si * v, si * u + co * v

    x, y, z = points
    x, z = turn(x, z, twist)
    z, y, x = np.sort(np.abs([x, y, z]), axis=0)
    y, z = turn(y, z, tilt)
    half = np.float32(c * (scale - 1) / 2)
    return x * scale - np.float32(a * (scale - 1)), y * scale - np.float32(b * (scale - 1)), half - abs(z * scale - half)


class FoldTests(unittest.TestCase):
    def test_folds(self):
        rng = np.random.default_rng(17)
        points = rng.uniform(-2, 2, (3, 1025)).astype("f4")
        axes = dict(zip("xyz", points))
        with Compiler("packs/sm89.pack") as compiler:
            for params in [*PRESETS.values(), (2.49, -113, 147, 0.8, 0.25, 1.12)]:
                with self.subTest(params=params):
                    result, binary = build(compiler, params)
                    terms, stores = inspect(binary, result["ir"])
                    inputs = [axes[key] for key in result["inputs"]]
                    compare(evaluate(terms, stores, inputs), reference(points, params))
                    self.assertIn("return vec3(", result["glsl"])

    def test_invalid_parameters(self):
        for wrong in (None, [2], [2, 0, 0, 1, 1, False], [2, 0, np.nan, 1, 0, 0],
                      [2, "text", 0, 1, 1, 0], [0, 0, 0, 1, 1, 1]):
            with self.assertRaises(ValueError):
                build(None, wrong)
