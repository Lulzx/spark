# ⚡ Spark

**A tiny compiler that turns simple math into native NVIDIA GPU code in microseconds.**

Spark doesn't call NVIDIA's compiler. It keeps a small set of ready-made machine instructions, copies the ones your program needs, and fills in the registers and addresses. This technique is called *copy-and-patch*. The result is a normal `.cubin` file that the NVIDIA driver loads directly.

- 🚀 **Fast to compile:** 258–699× faster than NVIDIA's compiler library on the same machine
- 🏎️ **Fast to run:** at most 3.4% slower than NVIDIA's code in our six test programs
- 🎯 **Same answers:** bit-for-bit identical results on all six
- 📦 **Self-contained:** about 600 lines of C++17, with no CUDA toolkit needed to compile a kernel

> 🧪 **Spark is experimental.** It handles straight-line, elementwise 32-bit float math and nothing else. See [what it can't do](#-limits).

## 📊 Results

Spark and NVIDIA's compiler library, timed on the same machine over six programs:

| | A100 | RTX 4090 | H100 |
|---|---:|---:|---:|
| ⏱️ Spark compile time | 7–20 µs | 7–20 µs | 13–27 µs |
| 🐢 NVIDIA compile time | 5.1–6.4 ms | 5.0–6.6 ms | 6.4–8.7 ms |
| 🚀 **Compile speedup** | **310–683×** | **313–699×** | **258–497×** |
| 🏁 **Speedup from source to first result** | **96–115×** | **114–148×** | **106–151×** |
| 🏎️ Spark's extra run time | 0–3.1% | 0–0.5% | 0.1–3.4% |

Run time was measured on arrays of 16.8 million elements. NVIDIA's compiler accepts far more than Spark does and starts from PTX, a larger input, so this compares the two only on programs Spark supports.

<details>
<summary>📈 Run time for each program</summary>

<br>

Microseconds for 16,777,216 elements. Lower is better.

| Program | A100 Spark | NVIDIA | RTX 4090 Spark | NVIDIA | H100 Spark | NVIDIA |
|---|---:|---:|---:|---:|---:|---:|
| add | 158.9 | 158.5 | 220.7 | 220.5 | 142.1 | 141.6 |
| normalize | 249.2 | 248.9 | 364.8 | 364.7 | 232.4 | 232.2 |
| polynomial | 144.1 | 139.7 | 148.7 | 148.7 | 106.6 | 106.3 |
| sum12 | 657.6 | 654.0 | 944.4 | 944.6 | 592.2 | 591.4 |
| outputs8 | 571.9 | 568.4 | 775.6 | 772.0 | 507.3 | 505.9 |
| chain | 192.7 | 192.7 | 220.2 | 220.3 | 149.2 | 144.3 |

</details>

[How these were measured →](docs/DETAILS.md#hardware-results)

## 🏁 Quick start

You need `make` and a C++17 compiler. You only need a GPU to run the kernels.

```sh
make spark
./spark sm80.pack example.ir example.cubin
```

Choose the pack for your GPU:

| Pack | Architecture | Tested on |
|---|---|---|
| `sm80.pack` | Ampere | A100 |
| `sm89.pack` | Ada | RTX 4090 |
| `sm90.pack` | Hopper | H100 |

Spark prints the input name, run number, compile time in nanoseconds and output size. Only use packs you trust.

## Embedding Spark

Run `make lib` to build `libspark.so` on Linux or `libspark.dylib` on macOS.
Keep the library beside [spark.py](spark.py). Python uses the standard library's
`ctypes`. You can compile in memory without a GPU, CUDA toolkit or subprocess.

```python
from spark import Compiler

with Compiler("sm80.pack") as compiler:
    add = "arrays load 0 load 1 add 0 1 store 0 2"
    square = "arrays load 0 mul 0 0 store 0 1"
    image = compiler.compile(add)
    batch = compiler.link([add, square])
```

Both calls return cubin `bytes` that stay valid after the compiler closes.
Reuse the compiler to avoid reading the pack for every call. A failed compilation
raises `spark.SparkError` and leaves the compiler usable. Only open trusted packs.

Try [calibrate.py](calibrate.py) to specialize a kernel for each sensor's gain and
offset. Each kernel computes `clamp(gain × sample + offset, 0, 1)` with a fused
multiply-add and takes an input pointer, an output pointer and a count.

```sh
python3 calibrate.py sm80.pack sensors.cubin --sensor 0.98 0.02 --sensor 1.05 -0.01 --check
```

The example writes one module with `kernel_0000` and `kernel_0001` in sensor
order. It times the Python `link` call, including conversion to bytes. The optional `--check`
decodes the linked instructions, checks their timing and compares each symbolic
output to its source expression. It works without a GPU.

On a CUDA machine with CuPy and NumPy installed, use `--run` to include the
offline checks and launch on the active device. Choose the matching pack.

```sh
python3 calibrate.py sm89.pack sensors.cubin --sensor 0.98 0.02 --sensor 1.05 -0.01 --run
```

The first launch compares all 65,537 output samples bit for bit with a CPU
reference using FP32 `fmaf`. The final block has one valid thread. The reported GPU
time is the median of 21 CUDA event measurements for that sensor, excluding
module loading, data transfers and verification. These short launches can
include host submission delays.

### C API

Include [spark.h](spark.h) and link with `-L. -lspark`. Make the shared library
available to the dynamic loader at runtime. [test_api.c](test_api.c) is a complete
C99 example.

```c
spark_pack *pack = spark_open("sm80.pack");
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

## ✍️ Writing a program

Here is `out = a + b`, for arrays of any length:

```
arrays
load 0
load 1
add 0 1
store 0 2
```

Every line except `store` creates a value, numbered from 0. So `load 0` makes value 0, `load 1` makes value 1, `add 0 1` adds them to make value 2, and `store 0 2` writes value 2 to output 0.

| Operation | What it does |
|---|---|
| `load i` | Read input array `i` |
| `const x` | A number such as `1.5`, or raw bits such as `0x7f800000` |
| `add a b` · `sub a b` · `mul a b` | Basic arithmetic |
| `fma a b c` | `a × b + c`, rounded once |
| `min a b` · `max a b` | If one side is NaN, returns the other |
| `store i v` | Write value `v` to output array `i` |

Every operation rounds to 32-bit float on its own, and very small (subnormal) numbers are kept. Stores come last, and each output can be written once. Separate words with spaces or new lines. Comments aren't supported.

<details>
<summary>💡 A bigger example: normalize and clamp</summary>

<br>

`clamp((x − mean) × scale + bias, 0, 6)`, with `x`, `mean`, `scale` and `bias` as inputs 0–3:

```
arrays
load 0
load 1
load 2
load 3
sub 0 1
fma 4 2 3
const 0
max 5 6
const 6
min 7 8
store 0 9
```

</details>

## 🎮 Running it on the GPU

The kernel is named `kernel_0000`. Pass it one pointer per input, one per output, then the element count. For the `a + b` program above, with the CUDA driver API:

```cpp
CUmodule module;
CUfunction kernel;
cuModuleLoad(&module, "add.cubin");
cuModuleGetFunction(&kernel, module, "kernel_0000");

// CUdeviceptr a, b, out;  unsigned n;
void* args[] = {&a, &b, &out, &n};
unsigned block = 256, blocks = (n + block - 1) / block;
cuLaunchKernel(kernel, blocks, 1, 1, block, 1, 1, 0, stream, args, nullptr);
```

- ✅ **Any length works.** Threads past the end stop before touching memory.
- ✅ **In-place is fine.** An output can be the same array as an input.
- ⚠️ **Partial overlap isn't.** Arrays that overlap at an offset give undefined results.
- ⚠️ **Inputs and outputs are each counted by highest number.** A program that loads only input 5 still takes pointers for inputs 0–5. The combined maximum is 4,095 pointers, including gaps. Large argument lists require a driver that supports expanded kernel parameters.
- ⚠️ **Keep `blocks × block` below 2³².**

<details>
<summary>🧱 The older fixed layout, without <code>arrays</code></summary>

<br>

Without `arrays` on the first line, the kernel is named `kernel` and takes one pointer to 40 back-to-back planes of 1,024 floats. Planes 0–31 are inputs and planes 32–39 are outputs. Launch exactly one block of up to 1,024 threads. Thread `t` handles element `t` of each plane, and there is no bounds check. `example.ir` uses this layout.

</details>

## 📦 Many kernels in one file

Loading a module usually takes longer than compiling one, so it pays to pack kernels together:

```sh
ls work/80/k*.ir | ./spark sm80.pack --link batch.cubin
```

They are named `kernel_0000`, `kernel_0001` and so on, in input order. A file can contain up to 21,756 kernels. In an earlier test round, putting 16 kernels in a file cut load time per kernel to about a third.

To write separate files from one process, send input and output path pairs to `./spark sm80.pack --batch -`. Paths can't contain spaces.

## 🧠 How it works

```mermaid
flowchart LR
    A["📝 Your program"] --> B["✂️ Drop unused<br>operations"]
    B --> C["🗂️ Assign<br>registers"]
    C --> D["📋 Copy and patch<br>instructions"]
    D --> E["⏲️ Set the<br>waits"]
    E --> F["📦 .cubin"]
    P["🧩 Pack of instruction<br>templates"] --> D
```

The packs are made once, ahead of time, from a few small kernels compiled by NVIDIA's `ptxas`. After that, Spark works alone.

The hardest part is timing. NVIDIA GPUs rely on the compiler to say how long each instruction must wait for earlier results. If a wait is too short, the GPU silently computes the wrong answer, so much of the testing is about waits.

[Read the full design →](docs/DETAILS.md#design)

## ✅ Testing

```sh
make -j4 test   # C99, C++17 and Python 3, no GPU or NVIDIA tools needed
```

| Check | What it covers |
|---|---|
| 🎲 **Random programs** | 605 per architecture, checked for correct math and safe timing |
| 🔨 **Sabotage** | Removes each needed wait and shortens each tight one, and expects to be caught |
| 🧬 **File format** | Rebuilds real `ptxas` files byte for byte |
| 🖥️ **Real GPUs** | 421 more programs match the CPU on an A100, RTX 4090 and H100 |

The first three run offline. The GPU check is separate: see [how to run it](docs/DETAILS.md#run-the-hardware-tests) and [what the checks do and don't prove](docs/DETAILS.md#what-verification-means).

## 🚧 Limits

- **Size:** Code grows with the program, subject to memory and 32-bit instruction offsets. Spark can reschedule operations to reduce register use. It rejects schedules that still need more than 58 simultaneous values.
- **Data:** 32-bit floats only.
- **Shape:** each element is computed independently, with no branches, loops, reductions, shared memory or custom indexing.
- **Input:** Spark's own small language only. It doesn't read CUDA C++ or PTX.
- **Tools:** the packs are tied to `ptxas` 12.9.86. Other versions need checking first.

## 🗺️ What's in the repo

| File | Purpose |
|---|---|
| `spark.cpp` | Compiler, CLI and C API implementation |
| `spark.h`, `spark.py` | C interface and Python bindings |
| `calibrate.py` | Sensor calibration example |
| `bootstrap.py` | Makes the packs, using `ptxas` |
| `sass.py` | Independent checker for the generated machine code |
| `test.py`, `verify.py`, `linkcheck.cpp` | Offline tests |
| `gpucheck.cpp`, `gpuspeed.cpp` | Correctness and speed tests on a real GPU |
| `bench.py` | The original compile-time benchmark |
| `work/`, `results/` | Test kernels and raw measurements |

## 🤝 Spark and FTLC

[FTLC](https://github.com/rysana-os/ftlc) is a separate and much broader compiler. Its experimental [CUDA build](https://github.com/rysana-os/ftlc/blob/master/docs/cuda.md), as of version 0.6.0, compiles CUDA C++ and leaves the last step, turning it into machine code, to the NVIDIA driver. Spark does only that last step, and only for simple float math. The two don't work together today, and neither needs the other.

## 📄 License

Spark is available under the [Apache License 2.0](LICENSE).
