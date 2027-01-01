"""Compare eight separate Spark launches, one fused launch and vectorized CuPy."""
import csv
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np

import spark
from demos.runtime import compare

PAIRS = [(a, b) for a in (-2, -1, 1, 2) for b in (-1, 1)]


def predictions(x):
    return tuple((x * a + b) * x + 0.5 for a, b in PAIRS)


def main():
    import cupy as cp

    exprs = predictions(spark.input("x"))
    with spark.Compiler(f"packs/sm{cp.cuda.Device().compute_capability}.pack") as compiler:
        single = [spark.compile(expr, compiler) for expr in exprs]
        fused = spark.compile(exprs, compiler)
    a, b = cp.asarray(PAIRS, dtype=cp.float32).T[:, :, None]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["samples", "method", "median_us", "winner", "mse"])
    for n in (4097, 65537, 1048577):
        host = np.linspace(-1, 1, n, dtype="f4")
        x = cp.asarray(host)
        target = cp.asarray(2 * host * host - host + 0.5)

        def search(fn):
            errors = ((fn() - target)**2).mean(axis=1)
            return int(errors.argmin().item())

        methods = {
            "cupy_broadcast": lambda: (x * a + b) * x + 0.5,
            "spark_separate": lambda: cp.stack([kernel(x) for kernel in single]),
            "spark_fused": lambda: cp.stack(fused(x)),
        }
        expected = predictions(host)
        times = {name: [] for name in methods}
        for name, fn in methods.items():
            compare(tuple(cp.asnumpy(fn())), expected)
            if search(fn) != PAIRS.index((2, -1)):
                raise AssertionError(f"Wrong candidate from {name}")

        # Rotate order. Reading the winning index synchronizes each search.
        order = list(methods)
        for _ in range(33):
            for name in order:
                start = perf_counter_ns()
                winner = search(methods[name])
                elapsed = (perf_counter_ns() - start) / 1000
                if PAIRS[winner] != (2, -1):
                    raise AssertionError("Unexpected winner")
                times[name].append(elapsed)
            order = order[1:] + order[:1]
        for name, samples in times.items():
            writer.writerow([n, name, f"{median(samples):.2f}", winner,
                             float(np.mean((expected[winner] - target.get())**2))])


if __name__ == "__main__":
    main()
