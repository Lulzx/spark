"""Trace a small arithmetic expression, compile it, and check the resulting cubin."""
from statistics import median
from time import perf_counter_ns

import numpy as np

import spark
from tools import sass


def expressions(formula, count):
    return formula(*(spark.input(f"x{i}") for i in range(count)))


def inspect(image, source):
    sm = image[48]
    terms = sass.Terms()
    instructions = sass.decode(image, "kernel_0000")
    stores, _, _ = sass.check(instructions, terms, arrays=sass.shape(source),
                              base=0x210 if sm >= 90 else 0x160)
    if stores != sass.expected(source, terms):
        raise ValueError("Generated instructions disagree with the source")
    return terms, stores


def evaluate(terms, stores, inputs):
    """Evaluate the expressions recovered from SASS, independently of the IR."""
    ops = {"FADD": np.add, "FMUL": np.multiply, "FMIN": np.fmin, "FMAX": np.fmax}
    values = []
    for op, *args in terms.ids:
        if op == "in":
            result = inputs[args[0]]
        elif op == "const":
            result = np.uint32(args[0]).view(np.float32)
        elif op == "neg":
            result = -values[args[0]]
        else:
            result = ops[op](*(values[i] for i in args))
        values.append(result)
    return tuple(values[stores[32 + i]] for i in range(len(stores)))


def compare(actual, expected):
    if len(actual) != len(expected):
        raise ValueError("Unexpected output count")
    for i, (got, want) in enumerate(zip(actual, expected)):
        np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32),
                                      err_msg=f"FP32 mismatch in output {i}", strict=True)


def run_gpu(cp, kernel, inputs, formula, expected, order):
    """Compare resident arrays on the same CUDA stream, excluding compilation."""
    args = tuple(cp.asarray(x) for x in inputs)
    ordered = tuple(args[i] for i in order)

    def fused():
        result = kernel(*ordered)
        return (result,) if kernel.outputs == 1 else result

    def eager():
        return formula(*args)

    for fn in (eager, fused):
        compare(tuple(cp.asnumpy(x) for x in fn()), expected)
    stream = cp.cuda.get_current_stream()
    timings = {eager: [], fused: []}
    for i in range(22):
        for fn in ((eager, fused) if i % 2 else (fused, eager)):
            stream.synchronize()
            start = perf_counter_ns()
            result = fn()
            stream.synchronize()
            timings[fn].append((perf_counter_ns() - start) / 1000)
            del result
    baseline, elapsed = (median(timings[f]) for f in (eager, fused))
    print(f"  GPU CuPy eager {baseline:.2f} µs, Spark {elapsed:.2f} µs, ratio {baseline/elapsed:.2f}x")
    return tuple(cp.asnumpy(x) for x in fused())


def execute(compiler, name, formula, inputs, expected, cp=None):
    arrays = tuple(np.ascontiguousarray(x, dtype=np.float32).ravel() for x in inputs)
    n = arrays[0].size
    if not 0 < n <= 2**32 - 256 or any(x.size != n for x in arrays):
        raise ValueError("Expected equally sized, nonempty FP32 inputs within launch limits")
    expected = tuple(np.ascontiguousarray(x, dtype=np.float32).ravel() for x in expected)
    expr = expressions(formula, len(arrays))
    kernel = spark.compile(expr, pack=compiler)
    # Expression inputs follow first use, which can differ from function signature order.
    order = [int(name[1:]) for name in kernel.inputs]
    samples = []
    for _ in range(51):
        start = perf_counter_ns()
        spark.compile(expr, pack=compiler)
        samples.append((perf_counter_ns() - start) / 1000)
    terms, stores = inspect(kernel.image, kernel.source)
    result = evaluate(terms, stores, [arrays[i] for i in order])
    compare(result, expected)
    print(f"  {name:<20} {n:>7} × {len(result)} checked, compile {median(samples):.2f} µs")
    if cp is not None:
        return run_gpu(cp, kernel, arrays, formula, expected, order)
    return result
