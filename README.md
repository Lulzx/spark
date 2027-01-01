# Spark

Spark is an experimental compiler for elementwise FP32 math on NVIDIA GPUs.
It turns a small intermediate representation (IR) into native CUDA binaries
(`.cubin`) that the NVIDIA driver can load directly.

Spark copies machine instructions from an architecture-specific pack and
patches registers, addresses and instruction waits. With the included packs,
compilation requires only Make and a C++17 compiler. You can build kernels
without a GPU or the CUDA toolkit.

## Try Foldspace

Fly through a 3D fractal in your browser. Press **M** to generate a new
world, **D** to orbit it, or open **Remix** to change the geometry and
inspect the instructions. Requires Python 3 and WebGL 2.

```sh
make foldspace
```

[![Foldspace flying through Citadel](demos/foldspace/preview.jpg)](demos/foldspace/README.md)

Spark compiles a 3D fold into an NVIDIA cubin. The demo decodes its
arithmetic into a WebGL shader so you can explore it without an NVIDIA GPU.

[How Foldspace works](demos/foldspace/README.md) ·
[Curve Lab](demos/curve/README.md) · [Integration demos](demos/README.md)

## Use cases

Spark is most useful when an application learns the formula at runtime.
For example, the [normalization kernel](benchmarks/inputs/normalize.ir)
computes `clamp((x − mean) × scale + bias, 0, 6)` in one pass. Each thread
keeps intermediate values in registers, avoiding separate GPU launches and
temporary arrays for each operation.

| Application | Example |
| --- | --- |
| Databases and dataframes | Fuse arithmetic on several columns into one computed column |
| Symbolic regression and feature engineering | [Evaluate candidate formulas](demos/search.py) against the same dataset |
| Scientific and financial computing | Evaluate a user-defined formula for each sample or scenario |
| Sensors and imaging | Apply per-sensor calibration or adjust pixel contrast and brightness |
| Machine learning and LLM inference | Apply bias, scaling and clamping to the output of a matrix multiplication |

The host application supplies Spark IR and launches the kernel. Operations
such as computing a mean or multiplying matrices run separately.

Run the [integration demos](demos/README.md) with SQLite, NumPy and Pillow.
They check generated instructions offline and optionally compare GPU execution
with eager CuPy.

## Quick start

From the repository root, compile the [vector addition example](benchmarks/inputs/add.ir) for an A100.

```sh
make spark
./build/spark packs/sm80.pack benchmarks/inputs/add.ir add.cubin
```

The CLI writes `add.cubin` and prints the input path, run number, compile time
in nanoseconds and output size in bytes. Use a trusted pack matching your GPU.

| Pack | Architecture | Tested GPU |
| --- | --- | --- |
| `packs/sm80.pack` | Ampere | A100 |
| `packs/sm89.pack` | Ada | RTX 4090 |
| `packs/sm90.pack` | Hopper | H100 |

The example computes `out[i] = a[i] + b[i]` for each element.

```text
arrays
load 0
load 1
add 0 1
store 0 2
```

The loads define values 0 and 1. The addition produces value 2, which
`store` writes to output array 0. Launch `kernel_0000` with three device
pointers (`a`, `b`, `out`) followed by a 32-bit unsigned element count.
See the [CUDA launch example](docs/USAGE.md#launching-a-kernel).

## Python and C

Run `make lib` to build the shared library. Reuse a compiler instance to
compile kernels in memory or link several into one module.

```python
from spark import Compiler

with Compiler("packs/sm80.pack") as compiler:
    add = "arrays load 0 load 1 add 0 1 store 0 2"
    square = "arrays load 0 mul 0 0 store 0 1"
    image = compiler.compile(add)
    batch = compiler.link([add, square])
```

Both calls return cubin bytes. The [usage guide](docs/USAGE.md) covers the
IR, kernel arguments, batch compilation and [C API](include/spark.h).
[calibrate.py](examples/calibrate.py) demonstrates runtime specialization and optional
GPU verification.

### Python expressions

Use `spark.input` to build an expression and `spark.compile` to turn it into a
callable kernel. This example requires CuPy and a supported NVIDIA GPU.

```python
import cupy as cp
import spark

x = spark.input("x")
y = spark.input("y")
pack = f"packs/sm{cp.cuda.Device().compute_capability}.pack"
kernel = spark.compile((x**2 + y**2).clip(0, 100), pack=pack)

a = cp.asarray([3, 8], dtype=cp.float32)
b = cp.asarray([4, 9], dtype=cp.float32)
print(kernel(a, b).get())  # [ 25. 100.]
```

[Expression API](docs/USAGE.md#python-expressions) ·
[Five demos and RTX 4090 measurements](demos/README.md#gpu-comparison)

## Performance

Across six programs, Spark compiled kernels in **7–27 µs**. Each comparison
used the same host and GPU for Spark and NVIDIA's PTX compiler library.

| GPU | Spark compile time | NVIDIA compile time | Compile speedup | Speedup to first result |
| --- | ---: | ---: | ---: | ---: |
| A100 | 7–20 µs | 5.1–6.4 ms | 310–683× | 96–115× |
| RTX 4090 | 7–20 µs | 5.0–6.6 ms | 313–699× | 114–148× |
| H100 | 13–27 µs | 6.4–8.7 ms | 258–497× | 106–151× |

Time to first result includes compilation, module loading and a synchronized
launch on 4,096 elements. On 16,777,216 elements, outputs matched bit for bit
and kernel execution times were within 3.4% of NVIDIA's.

Spark starts from a smaller IR than PTX. Five of the six programs are
primarily memory-bandwidth limited. See the [methodology and per-program
results](docs/DETAILS.md#hardware-results) and [raw measurements](results/speed).

### What the speedups mean

**When formulas change frequently, compilation time matters.** On the RTX 4090
host, compiling the [polynomial benchmark](benchmarks/inputs/polynomial.ir)
took 16.55 µs with Spark and 5.19 ms with NVIDIA's PTX compiler. At those
rates, compiling 100,000 similarly sized candidates sequentially with no cache
hits would take about **1.66 seconds versus 8.6 minutes**. This estimate
excludes generating formulas, loading modules and evaluating candidates.

**When kernels are reused, fusion matters.** In the [RTX 4090 demos](demos/README.md#gpu-comparison),
Spark ran each formula in one kernel. Eager CuPy launched several. The table
shows measured warm calls and projects the time saved over one million
sequential calls at the same input size.

| Expression | Elements | Eager CuPy | Spark | Speedup | Estimated time saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three-column projection | 8,193 | 13.57 µs | 11.27 µs | 1.20× | 2.30 s |
| Image contrast | 131,841 | 26.79 µs | 8.84 µs | 3.03× | 17.95 s |
| Bias, scale and ReLU6 | 65,600 | 16.17 µs | 9.39 µs | 1.72× | 6.78 s |
| Rolling signal | 16,385 | 19.86 µs | 9.61 µs | 2.07× | 10.25 s |
| Polynomial evaluation | 4,097 | 24.475 µs | 8.455 µs | 2.89× | 16.02 s |

Inputs were already on the GPU. These [measurements](results/demos/rtx4090.csv)
exclude compilation, module loading, transfers and surrounding application
work. For a single call, setup can outweigh the time saved.

**Whole-application savings depend on where time goes.** If an expression
accounts for 15 minutes of a one-hour job and runs 3× faster, the job takes
50 minutes. At a hypothetical $100,000 per month for that workload, this
would save about $16,667 per month if billing scales directly with runtime.
On a fixed GPU budget, the same time savings could instead let you run 20%
more jobs.

## Scope and validation

Spark supports straight-line FP32 arithmetic, including fused multiply-add,
minimum and maximum. It accepts Spark IR only. Branches, loops, reductions,
shared memory and custom indexing are unsupported. Spark rejects schedules
that need more than 58 simultaneous values.

Run `make -j4 test` with C99, C++17 and Python 3. The offline suite checks
generated instructions and timing, reconstructs reference cubins byte for byte
and tests the C and Python interfaces.

## Related work

Spark applies [copy-and-patch compilation](https://fredrikbk.com/publications/copy-and-patch.pdf)
to NVIDIA machine instructions (SASS). It assigns registers, schedules
instructions and emits a loadable cubin directly from prebuilt templates.

- [GASS](https://www.cse.ust.hk/~weiwa/papers/gass-ppopp22-poster.pdf) compiles LLVM IR to SASS.
- [CuAssembler](https://github.com/cloudcores/CuAssembler) assembles and modifies NVIDIA GPU binaries.
- [Dr.Jit](https://github.com/mitsuba-renderer/drjit-core) builds kernels from PTX templates and caches the compiled machine code.

[Compiler design](docs/DETAILS.md#design) ·
[Hardware tests](docs/DETAILS.md#run-the-hardware-tests) ·
[Apache License 2.0](LICENSE)
