"""Compare in-memory compilation against the CLI, including mixed layouts."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from spark import Compiler, SparkError
from examples.calibrate import calibration, check_image, coefficient, reference

FIXED = Path("examples/example.ir").read_text()
ARRAYS = "arrays load 0 const 2.5 mul 0 1 store 0 2"


class ApiTests(unittest.TestCase):
    def test_cli_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.cubin"
            # Relative names also work when the temporary directory contains spaces.
            for sm in (80, 89, 90):
                pack = Path(f"packs/sm{sm}.pack").resolve()
                with self.subTest(sm=sm), Compiler(pack) as compiler:
                    for sources in ([FIXED], [ARRAYS], [ARRAYS, FIXED, ARRAYS]):
                        names = []
                        for i, source in enumerate(sources):
                            names.append(f"{i}.ir")
                            (Path(tmp) / names[-1]).write_text(source)
                        cmd = [Path("build/spark").resolve(), pack]
                        if len(names) == 1:
                            subprocess.run(cmd + [names[0], out], cwd=tmp, check=True,
                                           stdout=subprocess.DEVNULL)
                            self.assertEqual(compiler.compile(sources[0]), out.read_bytes())
                        subprocess.run(cmd + ["--link", out], input="\n".join(names),
                                       cwd=tmp, text=True, check=True, stdout=subprocess.DEVNULL)
                        self.assertEqual(compiler.link(iter(sources)), out.read_bytes())

    def test_calibration(self):
        sources = [calibration(coefficient("0.98"), coefficient("0.02")),
                   calibration(-1.0, 0.5)]
        for sm in (80, 89, 90):
            with self.subTest(sm=sm), Compiler(f"packs/sm{sm}.pack") as compiler:
                image = compiler.link(sources)
                self.assertEqual(check_image(image, sources), sm)
                with self.assertRaisesRegex(ValueError, "does not match"):
                    check_image(image, sources[::-1])

    def test_cpu_reference(self):
        self.assertEqual(list(reference([-1, 0, 0.5, 1], 2, -0.25)), [0, 0, 0.75, 1])
        # Rounding the multiply separately loses the entire residual.
        x = 1 + 2**-23
        self.assertEqual(reference([x], x, -(1 + 2**-22))[0], 2**-46)

    def test_recovery(self):
        with self.assertRaises(SparkError):
            Compiler("nonexistent.pack")
        with Compiler("packs/sm80.pack") as compiler:
            with self.assertRaisesRegex(SparkError, "undefined SSA"):
                compiler.compile("store 0 1")
            with self.assertRaisesRegex(SparkError, "missing store"):
                compiler.link([FIXED, "load 0"])
            with self.assertRaises(SparkError):
                compiler.link([])
            with self.assertRaises(ValueError):
                compiler.compile(FIXED + "\0junk")
            with self.assertRaises(TypeError):
                compiler.link(FIXED)
            self.assertTrue(compiler.compile(ARRAYS).startswith(b"\x7fELF"))
        compiler.close()
        with self.assertRaisesRegex(ValueError, "closed"):
            compiler.compile(FIXED)


if __name__ == "__main__":
    unittest.main()
