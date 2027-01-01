"""Compile per-sensor calibration kernels and optionally verify them on a GPU."""
import argparse
from array import array
import ctypes as C
import math
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from spark import Compiler


def coefficient(text):
    value = C.c_float(float(text)).value
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError("expected a finite FP32 coefficient")
    return value


def calibration(gain, offset):
    # Clamp gain * sample + offset to [0, 1].
    return f"""arrays
load 0
const {gain}
const {offset}
fma 1 0 2
const 0
max 3 4
const 1
min 5 6
store 0 7
"""


def check_image(image, sources):
    """Check each linked entry against the IR without a GPU."""
    from tools import sass

    sm = image[48]  # low byte of ELF e_flags
    for i, source in enumerate(sources):
        instructions = sass.decode(image, f"kernel_{i:04}")
        terms = sass.Terms()
        out, _, _ = sass.check(instructions, terms, arrays=sass.shape(source),
                               base=0x210 if sm >= 90 else 0x160)
        if out != sass.expected(source, terms):
            raise ValueError(f"kernel_{i:04} does not match its IR")
    return sm


def reference(samples, gain, offset):
    # Use one FP32 rounding, including when gain * sample nearly cancels offset.
    fma = C.CDLL(None).fmaf
    fma.argtypes = (C.c_float,) * 3
    fma.restype = C.c_float
    return array("f", (min(1.0, max(0.0, fma(gain, x, offset))) for x in samples))


def run_gpu(path, sm, sensors):
    try:
        import cupy as cp
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("--run needs CuPy and NumPy on a CUDA host") from exc

    actual = cp.cuda.Device().compute_capability
    if int(actual) != sm:
        raise ValueError(f"SM{sm} pack does not match active SM{actual} device")

    # Include both clamp regions and a partial last block.
    samples = np.linspace(-0.5, 1.5, 65537, dtype=np.float32)
    n = samples.size
    block = 256
    grid = ((n + block - 1) // block,)
    x = cp.asarray(samples)
    y = cp.empty_like(x)
    module = cp.RawModule(path=str(path.resolve()))
    start, stop = cp.cuda.Event(), cp.cuda.Event()
    for i, (gain, offset) in enumerate(sensors):
        name = f"kernel_{i:04}"
        kernel = module.get_function(name)
        args = (x, y, np.uint32(n))
        y.fill(np.nan)
        kernel(grid, (block,), args)
        got = cp.asnumpy(y)
        want = np.asarray(reference(samples, gain, offset))
        mismatch = np.flatnonzero(got.view(np.uint32) != want.view(np.uint32))
        if mismatch.size:
            j = mismatch[0]
            raise RuntimeError(f"{name} sample {j}: got {got[j]!r}, expected {want[j]!r}")

        times = []
        for _ in range(21):
            start.record()
            kernel(grid, (block,), args)
            stop.record()
            stop.synchronize()
            times.append(cp.cuda.get_elapsed_time(start, stop) * 1000)
        print(f"{name} matched {n} samples bit for bit, median GPU time {median(times):.2f} µs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sensor", type=coefficient, nargs=2, metavar=("GAIN", "OFFSET"),
                        action="append", required=True)
    parser.add_argument("--check", action="store_true", help="check emitted instructions offline")
    parser.add_argument("--run", action="store_true", help="check, run and time on the active GPU")
    args = parser.parse_args()
    sources = [calibration(*pair) for pair in args.sensor]
    try:
        with Compiler(args.pack) as compiler:
            start = perf_counter_ns()
            image = compiler.link(sources)
            elapsed = perf_counter_ns() - start
        args.output.write_bytes(image)
        print(f"Compiled and linked {len(sources)} kernels in {elapsed / 1000:.1f} µs")
        for i, (gain, offset) in enumerate(args.sensor):
            print(f"kernel_{i:04}: gain={gain:.8g}, offset={offset:.8g}")
        if args.check or args.run:
            sm = check_image(image, sources)
            print(f"SM{sm} offline instruction checks passed")
        if args.run:
            run_gpu(args.output, sm, args.sensor)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
