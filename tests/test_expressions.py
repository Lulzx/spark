"""Check Python expressions against hand-written IR and decoded GPU instructions."""
import unittest

import spark
from tools import sass


class ExpressionTests(unittest.TestCase):
    def check_kernel(self, expr, names, reference, sm=80):
        pack = f"packs/sm{sm}.pack"
        kernel = spark.compile(expr, pack=pack)
        self.assertEqual(kernel.inputs, names)
        self.assertEqual(kernel.sm, sm)
        shape = sass.shape(reference)
        self.assertEqual((len(names), kernel.outputs), shape)
        self.assertEqual(sass.shape(kernel.source), shape)
        with spark.Compiler(pack) as compiler:
            self.assertEqual(kernel.image, compiler.compile(kernel.source))
        terms = sass.Terms()
        instructions = sass.decode(kernel.image, "kernel_0000")
        stores, _, _ = sass.check(instructions, terms, arrays=shape,
                                  base=0x210 if sm >= 90 else 0x160)
        self.assertEqual(stores, sass.expected(reference, terms))
        return kernel

    def test_clipped_norm(self):
        x, y = spark.input("x"), spark.input("y")
        expr = (x**2 + y * y).clip(0, 100)
        reference = """arrays
load 0
load 1
mul 0 0
mul 1 1
add 2 3
const 0
max 4 5
const 100
min 6 7
store 0 8
"""
        for sm in (80, 89, 90):
            with self.subTest(sm=sm):
                self.check_kernel(expr, ("x", "y"), reference, sm)

    def test_input_order_and_shared_outputs(self):
        z, a = spark.input("z"), spark.input("a")
        margin = z - a
        expr = (margin, 2 * margin, spark.fma(margin, spark.input("z"), 0.5))
        reference = """arrays
load 0
load 1
sub 0 1
const 2
mul 2 3
const 0.5
fma 2 0 5
store 0 2
store 1 4
store 2 6
"""
        kernel = self.check_kernel(expr, ("z", "a"), reference)
        self.assertEqual(kernel.source.count("sub "), 1)
        self.assertEqual(kernel.source.count("load "), 2)

    def test_reverse_operators_and_bounds(self):
        x = spark.input("x")
        value = 3 - (1.5 + x)
        expr = (spark.clip(value, -1, 1), spark.minimum(1, spark.maximum(value, -1)))
        self.check_kernel(expr, ("x",), """arrays
load 0
const 1.5
add 1 0
const 3
sub 3 2
const -1
max 4 5
const 1
min 6 7
store 0 8
store 1 8
""")

    def test_negation_and_power(self):
        x = spark.input("x")
        self.check_kernel(-x**3, ("x",), """arrays
load 0
mul 0 0
mul 1 0
const -1
mul 2 3
store 0 4
""")

    def test_reuse_compiler(self):
        x = spark.input("x")
        with spark.Compiler("packs/sm89.pack") as compiler:
            for expr in (x, [x, x + 1]):
                source, names = spark.lower(expr)
                kernel = spark.compile(expr, pack=compiler)
                self.assertEqual(names, ("x",))
                self.assertEqual(kernel.source, source)
                self.assertEqual(kernel.image, compiler.compile(source))

    def test_invalid_expressions(self):
        x = spark.input("x")
        with self.assertRaises(ValueError):
            spark.input("  ")
        with self.assertRaises(TypeError):
            bool(x)
        with self.assertRaises(ValueError):
            spark.compile([])
        with self.assertRaises(TypeError):
            spark.compile(42)
        with self.assertRaises(ValueError):
            spark.lower(x + float("inf"))
        with self.assertRaises(TypeError):
            x ** 0.5
        with self.assertRaises(ValueError):
            x ** -1


if __name__ == "__main__":
    unittest.main()
