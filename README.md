# Spark

Spark is an experimental compiler for elementwise FP32 math on NVIDIA GPUs.
It turns a small intermediate representation (IR) into native CUDA binaries
(`.cubin`) that the NVIDIA driver can load directly.

Spark copies machine instructions from an architecture-specific pack and
patches registers, addresses and instruction waits. With the included packs,
compilation requires only Make and a C++17 compiler. You can build kernels
without a GPU or the CUDA toolkit.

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

## Scope and validation

Spark supports straight-line FP32 arithmetic, including fused multiply-add,
minimum and maximum. It accepts Spark IR only. Branches, loops, reductions,
shared memory and custom indexing are unsupported. Spark rejects schedules
that need more than 58 simultaneous values.

Run `make -j4 test` with C99, C++17 and Python 3. The offline suite checks
generated instructions and timing, reconstructs reference cubins byte for byte
and tests the C and Python interfaces.

[Compiler design](docs/DETAILS.md#design) ·
[Hardware tests](docs/DETAILS.md#run-the-hardware-tests) ·
[Apache License 2.0](LICENSE)
