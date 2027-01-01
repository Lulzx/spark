# Spark usage guide

Run the commands below from the repository root. Make places binaries and shared libraries in `build/`.

## Kernel language

Start with `arrays` to pass each input and output as a separate device pointer.
Each `load`, `const` or arithmetic instruction defines the next value, starting
at zero. Operands refer to earlier values. Array indices are independent of
value numbers.

| Operation | What it does |
|---|---|
| `load i` | Read input array `i` |
| `const x` | A number such as `1.5`, or raw bits such as `0x7f800000` |
| `add a b` · `sub a b` · `mul a b` | Basic arithmetic |
| `fma a b c` | `a × b + c`, rounded once |
| `min a b` · `max a b` | If one side is NaN, returns the other |
| `store i v` | Write value `v` to output array `i` |

Every operation rounds to 32-bit float on its own, and very small (subnormal) numbers are kept. Stores come last, and each output can be written once. Separate words with spaces or new lines. Comments aren't supported.

The [normalization example](../benchmarks/inputs/normalize.ir) computes
`clamp((x − mean) × scale + bias, 0, 6)` with inputs 0 through 3.

## Launching a kernel

Compile [vector addition](../benchmarks/inputs/add.ir) with
`./build/spark packs/sm80.pack benchmarks/inputs/add.ir add.cubin`. In an active CUDA context,
pass the two input pointers, the output pointer and an unsigned 32-bit count.
This example assumes a positive count and omits driver error handling.

```cpp
CUmodule module;
CUfunction kernel;
cuModuleLoad(&module, "add.cubin");
cuModuleGetFunction(&kernel, module, "kernel_0000");

// CUdeviceptr a, b, out;  unsigned n;
void* args[] = {&a, &b, &out, &n};
unsigned block = 256, blocks = 1 + (n - 1) / block;
cuLaunchKernel(kernel, blocks, 1, 1, block, 1, 1, 0, stream, args, nullptr);
```

Threads beyond the count exit before accessing memory. Keep the total number
of launched threads below 2³². An output may reuse an input array exactly.
Partial overlap gives undefined results.

Input and output pointer counts each equal the highest index used plus one.
Loading only input 5 still requires pointers 0 through 5. The combined limit
is 4,095 pointers, including gaps. Large argument lists require a driver
that supports expanded kernel parameters.

### Fixed layout

Without `arrays` on the first line, a separately compiled kernel is named `kernel` and takes one pointer to 40 back-to-back planes of 1,024 floats. Planes 0–31 are inputs and planes 32–39 are outputs. Launch exactly one block of up to 1,024 threads. Thread `t` handles element `t` of each plane, and there is no bounds check. [example.ir](../examples/example.ir) uses this layout.

## Linking and batch compilation

```sh
printf '%s\n' tests/fixtures/80/k*.ir | ./build/spark packs/sm80.pack --link batch.cubin
```

A linked module holds up to 21,756 kernels. Entry points are named
`kernel_0000`, `kernel_0001` and so on in input order, including fixed-layout
kernels. The CLI reads whitespace-separated paths.

To write separate files from one process, send input and output path pairs to `./build/spark packs/sm80.pack --batch -`. Paths can't contain spaces.

## Python API

Run `make lib` to build `libspark.so` on Linux or `libspark.dylib` on macOS.
[spark.py](../spark.py) loads the library from `build/` using the standard library's
`ctypes`. You can compile in memory without a GPU, CUDA toolkit or subprocess.

```python
from spark import Compiler

with Compiler("packs/sm80.pack") as compiler:
    add = "arrays load 0 load 1 add 0 1 store 0 2"
    square = "arrays load 0 mul 0 0 store 0 1"
    image = compiler.compile(add)
    batch = compiler.link([add, square])
```

Both calls return cubin `bytes` that stay valid after the compiler closes.
Reuse the compiler to avoid reading the pack for every call. A failed compilation
raises `spark.SparkError` and leaves the compiler usable. Only open trusted packs.

### Python expressions

Build expressions with named inputs, finite FP32 constants, `+`, `-`, `*`,
unary negation, positive integer powers, `spark.minimum`, `spark.maximum`,
`spark.clip` and `spark.fma`. Explicit `fma` rounds once. Ordinary multiplication
and addition round separately. Powers use repeated squaring.

```python
import spark

price, cost, quantity = map(spark.input, ("price", "cost", "quantity"))
margin = price - cost
with spark.Compiler("packs/sm89.pack") as compiler:
    kernel = spark.compile((margin, margin * quantity), pack=compiler)
print(kernel.inputs)  # ('price', 'cost', 'quantity')
print(kernel.source)
```

The compiler shares repeated expressions across outputs. Inputs are positional
in order of first use, with identical names referring to one array. Inspect
`kernel.inputs` before calling. `spark.lower(expr)` returns the IR and input names.
`spark.compile` accepts an open compiler or a trusted pack path (default
`packs/sm80.pack`). The compiled `kernel.image` contains cubin bytes.

Building a kernel works offline. To launch, call `kernel(prices, costs, quantities)`
with C-contiguous CuPy FP32 arrays of identical shape on the active device.
Use a matching pack. The first call loads the cubin from memory, and subsequent
calls reuse the function in the same CUDA context. Calls enqueue work on the
current stream and return a new array or tuple of arrays in expression order.
The API does not broadcast inputs or copy host arrays to the GPU.

Run `python3 -m unittest tests.test_cuda` on a supported GPU with CuPy installed.
The [integration demos](../demos/README.md) include offline verification and
GPU comparisons.

### Sensor calibration

Use [calibrate.py](../examples/calibrate.py) to specialize a kernel for each sensor's gain and
offset. Each kernel computes `clamp(gain × sample + offset, 0, 1)` with a fused
multiply-add and takes an input pointer, an output pointer and a count.

```sh
python3 -m examples.calibrate packs/sm80.pack sensors.cubin --sensor 0.98 0.02 --sensor 1.05 -0.01 --check
```

The example writes one module with `kernel_0000` and `kernel_0001` in sensor
order. It times the Python `link` call, including conversion to bytes. The optional `--check`
decodes the linked instructions, checks their timing and compares each symbolic
output to its source expression. It works without a GPU.

On a CUDA machine with CuPy and NumPy installed, use `--run` to include the
offline checks and launch on the active device. Choose the matching pack.

```sh
python3 -m examples.calibrate packs/sm89.pack sensors.cubin --sensor 0.98 0.02 --sensor 1.05 -0.01 --run
```

The first launch compares all 65,537 output samples bit for bit with a CPU
reference using FP32 `fmaf`. The final block has one valid thread. The reported GPU
time is the median of 21 CUDA event measurements for that sensor, excluding
module loading, data transfers and verification. These short launches can
include host submission delays.

## C API

Include [spark.h](../include/spark.h) and compile with `-Iinclude -Lbuild -lspark`. Make the shared library
available to the dynamic loader at runtime. [test_api.c](../tests/test_api.c) is a complete
C99 example.

```c
spark_pack *pack = spark_open("packs/sm80.pack");
if (!pack) {
    fprintf(stderr, "%s\n", spark_error());
    return 1;
}
spark_image *image = spark_compile(pack, "arrays load 0 mul 0 0 store 0 1");
spark_close(pack);
if (!image) {
    fprintf(stderr, "%s\n", spark_error());
    return 1;
}
// With an active CUDA context, pass spark_data(image) to cuModuleLoadData.
// To save the cubin, write spark_size(image) bytes from spark_data(image).
spark_free(image);
```

`spark_compile` follows the CLI's single-program naming rules. `spark_link` takes
an array of IR strings and a count, and always numbers kernels starting at
`kernel_0000`. Read `spark_error()` on the calling thread before the next open,
compile or link call.
