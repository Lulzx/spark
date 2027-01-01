"""Turn a native Spark fold kernel into a WebGL distance-estimator step."""
import math
import struct
from time import perf_counter_ns

import spark
from tools import sass

# Scale, pre-fold twist, post-fold tilt and the three fixed-point coordinates.
PRESETS = {
    "Citadel": (2.74, 0, 0, 1, 1, 1),
    "Orchid": (1.92, 28, 63, 1, 0.42, 0.38),
    "Reef": (2.24, 12, -26, 1, 0.82, 0.16),
    "Vault": (2, 0, 0, 1, 0, 0),
}


def absolute(a):
    return spark.maximum(a, -a)


def rotate(x, y, degrees):
    theta = math.radians(degrees)
    c, s = math.cos(theta), math.sin(theta)
    return x * c - y * s, x * s + y * c


def fold(scale, twist, tilt, a, b, c):
    x, y, z = map(spark.input, "xyz")
    x, z = rotate(x, z, twist)
    x, y, z = map(absolute, (x, y, z))
    # Reflect into x >= y >= z >= 0. Each reflection preserves distances.
    x, y = x.maximum(y), x.minimum(y)
    x, z = x.maximum(z), x.minimum(z)
    y, z = y.maximum(z), y.minimum(z)
    y, z = rotate(y, z, tilt)
    x = x * scale - a * (scale - 1)
    y = y * scale - b * (scale - 1)
    dz = c * (scale - 1)
    z = dz * 0.5 - absolute(z * scale - dz * 0.5)
    return x, y, z


def translate(terms, stores, inputs):
    """Emit only the decoded expression DAG. No user text is injected into GLSL."""
    rows = ["vec3 foldPoint(vec3 p) {"]
    for idx, (op, *args) in enumerate(terms.ids):
        if op == "in":
            expr = "p." + inputs[args[0]]
        elif op == "const":
            expr = repr(struct.unpack("<f", struct.pack("<I", args[0]))[0])
        elif op == "neg":
            expr = f"-v{args[0]}"
        else:
            a, b = (f"v{i}" for i in args)
            expr = {"FADD": f"{a}+{b}", "FMUL": f"{a}*{b}",
                    "FMIN": f"min({a},{b})", "FMAX": f"max({a},{b})"}[op]
        rows.append(f"  float v{idx} = {expr};")
    outputs = ", ".join(f"v{stores[32+i]}" for i in range(3))
    return "\n".join([*rows, f"  return vec3({outputs});", "}"])


def build(compiler, params):
    bounds = [(1.65, 3.4), (-180, 180), (-180, 180), (0.6, 1.3), (0, 1.25), (0, 1.25)]
    if not isinstance(params, (list, tuple)) or len(params) != len(bounds) or not all(
        type(v) in (float, int) and lo <= v <= hi for v, (lo, hi) in zip(params, bounds)
    ):
        raise ValueError("Invalid fold parameters")
    expr = fold(*params)
    start = perf_counter_ns()
    kernel = spark.compile(expr, pack=compiler)
    elapsed = (perf_counter_ns() - start) / 1000
    instructions = sass.decode(kernel.image, "kernel_0000")
    terms = sass.Terms()
    outputs, _, _ = sass.check(instructions, terms, arrays=(3, 3), base=0x210 if kernel.sm == 90 else 0x160)
    if outputs != sass.expected(kernel.source, terms):
        raise ValueError("Decoded fold disagrees with Spark IR")
    return dict(glsl=translate(terms, outputs, kernel.inputs), ir=kernel.source, us=elapsed,
                sass=[sass.text(i) for i in instructions], inputs=kernel.inputs), kernel.image
