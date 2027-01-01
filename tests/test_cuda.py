"""Optional expression tests on a CUDA machine with CuPy installed."""
import unittest

import spark

try:
    import cupy as cp
except ImportError:
    cp = None


@unittest.skipIf(cp is None, "CuPy unavailable")
class CudaTests(unittest.TestCase):
    def setUp(self):
        self.sm = int(cp.cuda.Device().compute_capability)
        self.pack = f"packs/sm{self.sm}.pack"
        self.x, self.y = spark.input("x"), spark.input("y")

    def test_curve_lab(self):
        from demos.curve import fit
        from demos.curve.test_curve import cases
        with spark.Compiler(self.pack) as compiler:
            for y in cases():
                response, _ = fit(compiler, y, cp)
                self.assertTrue(response["gpu"])
                self.assertEqual(len(response["curves"]), 8)

    def test_clip_and_cache(self):
        kernel = spark.compile((self.x**2 + self.y**2).clip(0, 100), pack=self.pack)
        with cp.cuda.Stream(non_blocking=True) as stream:
            for n in (0, 1, 255, 256, 257, 1025):
                x = cp.arange(n * 2, dtype=cp.float32).reshape(n, 2)
                y = cp.full_like(x, 2)
                actual = kernel(x, y)
                expected = cp.clip(x * x + y * y, 0, 100)
                stream.synchronize()
                cp.testing.assert_array_equal(actual, expected)
        self.assertEqual(len(kernel._functions), 1)

    def test_fma_and_multiple_outputs(self):
        x = cp.asarray([1 + 2**-23], dtype=cp.float32)
        kernel = spark.compile((spark.fma(self.x, self.x, -(1 + 2**-22)), -self.x),
                               pack=self.pack)
        residual, negative = kernel(x)
        self.assertEqual(residual.item(), 2**-46)
        cp.testing.assert_array_equal(negative, -x)

    def test_reject_invalid_inputs(self):
        kernel = spark.compile(self.x + self.y, pack=self.pack)
        x = cp.ones(8, dtype=cp.float32)
        with self.assertRaises(TypeError):
            kernel(x)
        with self.assertRaises(TypeError):
            kernel(x, x.astype(cp.float64))
        with self.assertRaises(ValueError):
            kernel(x, x[:1])
        with self.assertRaises(ValueError):
            kernel(x[::2], x[::2])
        other = 80 if self.sm != 80 else 89
        with self.assertRaisesRegex(ValueError, "active device"):
            spark.compile(self.x, pack=f"packs/sm{other}.pack")(x)


if __name__ == "__main__":
    unittest.main()
