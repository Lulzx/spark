"""Regression checks for the demo harness. Run with make demos."""
import unittest

import numpy as np

from spark import Compiler, lower
from .runtime import compare, execute, inspect, expressions
from .sql import project


class RuntimeTests(unittest.TestCase):
    def test_shared_intermediate(self):
        source, _ = lower(expressions(project, 3))
        self.assertEqual(source.count("sub "), 1)
        self.assertEqual(source.count("store "), 3)

    def test_wrong_binary(self):
        source, _ = lower(expressions(project, 3))
        with Compiler("packs/sm80.pack") as compiler:
            image = compiler.compile(source.replace("sub ", "add "))
        with self.assertRaisesRegex(ValueError, "disagree"):
            inspect(image, source)

    def test_wrong_sign_of_zero(self):
        with self.assertRaises(AssertionError):
            compare([np.array([0], dtype="f4")], [np.array([-0.0], dtype="f4")])

    def test_mismatched_lengths(self):
        with self.assertRaisesRegex(ValueError, "equally sized"):
            execute(None, "bad", project, [[1], [1, 2], [1]], [])


if __name__ == "__main__":
    unittest.main()
