"""Fit eight polynomials and evaluate them with one Spark kernel."""
from time import perf_counter_ns

import numpy as np

import spark
from demos.runtime import compare, evaluate, inspect
from tools import sass

X = np.linspace(-1, 1, 257, dtype=np.float32)


def candidates(y):
    # Estimate coefficients in FP64, then define the actual search in FP32.
    coeffs = [np.polynomial.polynomial.polyfit(X.astype('f8'), y, d).astype('f4')
              for d in range(1, 9)]
    return coeffs, polynomials(spark.input("x"), [c.tolist() for c in coeffs])


def polynomials(x, coeffs):
    exprs = []
    for c in coeffs:
        value = x * c[-1] + c[-2]
        for a in c[-3::-1]:
            value = value * x + a
        exprs.append(value)
    return exprs


def rank(y, curves):
    errors = np.sqrt(np.mean((np.asarray(curves, dtype='f8') - y)**2, axis=1))
    # Prefer the simplest model within half a percent of the plot height.
    best = next(i for i, error in enumerate(errors) if error <= errors.min() + 0.01)
    return errors, best


def fit(compiler, samples, cp=None, metal=None):
    y = np.asarray(samples, dtype="f4")
    if y.shape != X.shape or not np.all(np.abs(y) <= 1):
        raise ValueError("Expected 257 finite samples in [-1, 1]")
    coeffs, exprs = candidates(y)
    start = perf_counter_ns()
    kernel = spark.compile(exprs, pack=compiler)
    compile_us = (perf_counter_ns() - start) / 1000
    terms, stores = inspect(kernel.image, kernel.source)
    reference = [np.polynomial.polynomial.polyval(X, c) for c in coeffs]
    device = {}
    if metal is not None:
        curves, duration = metal.predict(coeffs)
        device = dict(metal=metal.name, shader=metal.source, gpu_us=duration)
    elif cp is None:
        curves = evaluate(terms, stores, [X])
    else:
        curves = tuple(cp.asnumpy(out) for out in kernel(cp.asarray(X)))
    compare(curves, reference)
    errors, best = rank(y, curves)
    ins = sass.decode(kernel.image, 'kernel_0000')
    return dict(sm=kernel.sm, gpu=cp is not None or metal is not None, compile_us=compile_us,
                best=best, errors=errors.tolist(), curves=[v.tolist() for v in curves],
                coefficients=[c.tolist() for c in coeffs], ir=kernel.source,
                instructions=[sass.text(i) for i in ins], **device), kernel.image
