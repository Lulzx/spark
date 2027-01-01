"""Lower Curve Lab's Spark graph to one Metal shader with runtime coefficients."""
import ctypes as C
from pathlib import Path

import numpy as np

import spark
from . import X, polynomials


def shader():
    columns = []
    offsets = {}
    for d in range(1, 9):
        names = [f"c{d}_{i}" for i in range(d + 1)]
        for name in names:
            offsets[name] = len(offsets)
        columns.append([spark.input(name) for name in names])
    source, names = spark.lower(polynomials(spark.input("x"), columns))
    lines = [
        "#include <metal_stdlib>", "using namespace metal;", "#pragma clang fp contract(off)",
        "kernel void curves(constant float *x [[buffer(0)]],",
        "                   constant float *c [[buffer(1)]],",
        "                   device float *out [[buffer(2)]],",
        "                   uint i [[thread_position_in_grid]]) {",
    ]
    for idx, row in enumerate(source.splitlines()[1:]):
        op, *args = row.split()
        if op == "store":
            lines.append(f"    out[{int(args[0]) * len(X)} + i] = v{args[1]};")
            continue
        if op == "load":
            name = names[int(args[0])]
            expr = "x[i]" if name == "x" else f"c[{offsets[name]}]"
        else:
            operator = {"mul": "*", "add": "+"}[op]
            expr = f"v{args[0]} {operator} v{args[1]}"
        lines.append(f"    float v{idx} = {expr};")
    return "\n".join(lines + ["}"])


class Metal:
    def __init__(self):
        self.source = shader()
        self.lib = C.CDLL(str(Path("build/curve.dylib").resolve()))
        self.lib.curve_init.argtypes = [C.c_char_p, C.c_uint]
        self.lib.curve_init.restype = C.c_char_p
        self.lib.curve_device.restype = C.c_char_p
        array = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        self.lib.curve_run.argtypes = [array, array, array, C.POINTER(C.c_double)]
        self.lib.curve_run.restype = C.c_char_p
        error = self.lib.curve_init(self.source.encode(), len(X))
        if error:
            raise RuntimeError(error.decode())
        self.name = self.lib.curve_device().decode()

    def predict(self, coefficients):
        params = np.concatenate(coefficients).astype("f4", copy=False)
        if params.shape != (44,):
            raise ValueError("Expected 44 polynomial coefficients")
        outputs = np.empty((8, len(X)), dtype="f4")
        elapsed = C.c_double()
        error = self.lib.curve_run(X, params, outputs, C.byref(elapsed))
        if error:
            raise RuntimeError(error.decode())
        return outputs, elapsed.value
