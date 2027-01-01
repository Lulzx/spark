"""Offline and optional GPU tests for Curve Lab."""
from pathlib import Path
import unittest

import numpy as np

import spark
from demos.curve import X, fit, rank
from tools.bootstrap import section


def cases():
    return (np.sin(4.85 * X) * 0.64, X**3, X*0,
            np.random.default_rng(2027).uniform(-1, 1, len(X)))


class CurveTests(unittest.TestCase):
    def test_outputs(self):
        for sm in (80, 89, 90):
            with spark.Compiler(f"packs/sm{sm}.pack") as compiler:
                for i, y in enumerate(cases()):
                    r, image = fit(compiler, y)
                    self.assertEqual(r["sm"], sm)
                    self.assertFalse(r["gpu"])
                    self.assertEqual(np.shape(r["curves"]), (8, 257))
                    self.assertTrue(section(image, ".text.kernel_0000")[2])
                    if i == 1:
                        self.assertEqual(r["best"], 2)
                    if i == 2:
                        self.assertEqual(r["best"], 0)

    @unittest.skipUnless(Path("build/curve.dylib").exists(), "Metal bridge unavailable")
    def test_metal(self):
        from .metal import Metal
        metal = Metal()
        with spark.Compiler("packs/sm89.pack") as compiler:
            for y in cases():
                r, _ = fit(compiler, y, metal=metal)
                self.assertEqual(r["metal"], metal.name)
                self.assertGreaterEqual(r["gpu_us"], 0)

    def test_prefer_simpler_fit(self):
        self.assertEqual(rank(np.zeros(2), [[0.2]*2, [0.009]*2, [0]*2])[1], 1)

    def test_invalid_samples(self):
        for data in ([], [0]*256, [[0]*257], [np.nan]*257, [1.5]*257):
            with self.assertRaises(ValueError):
                fit(None, data)


if __name__ == "__main__":
    unittest.main()
