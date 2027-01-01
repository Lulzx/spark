# Spark | A native CUDA copy-and-patch prototype

Spark compiles a small straight-line, single-assignment language into an NVIDIA ELF cubin for SM80, SM89 or SM90. C++17, no CUDA toolkit or FTLC dependency in the online compiler. The offline template extractor uses NVIDIA ptxas 12.9.86. This is experimental. It has run correctly on an A100, an RTX 4090 and an H100 (see Hardware results).

## Quick start

On little-endian Linux with GCC, from the extracted directory, use the supplied packs or regenerate them locally. Use only trusted packs and inputs.

```sh
make spark
./spark sm80.pack example.ir example.cubin
python3 test.py
# Optional with NVIDIA CUDA tools
nvdisasm -c example.cubin
```

The console row gives input, iteration, compile nanoseconds, and output bytes. The command line process includes startup and I/O beyond that number. For in-process use, construct one Pack from a trusted pack file and call pack.compile(source) once per kernel. See spark.cpp. A caller can also supply whitespace-separated input/output path pairs, one per line, on stdin to ./spark sm80.pack --batch - . File names in batch mode cannot contain whitespace.

## Language and ABI

There are two calling conventions. A program whose first line is `arrays` uses separate arrays of any length, which is what most callers want. Without it, the program uses the original fixed planes.

### Separate arrays

```
arrays
load 0
load 1
add 0 1
store 0 2
```

The arguments are one 64-bit device pointer per input, one per output, then a 32-bit unsigned element count. Here that is (a, b, out, n). If a program uses input 5, it takes pointers for inputs 0–5, used or not. Launch a one-dimensional grid of at least ceil(n / blockDim.x) blocks, with the y and z sizes 1. Thread i = blockIdx.x × blockDim.x + threadIdx.x handles element i, and threads at or past n exit before touching memory. Blocks × blockDim.x must stay below 2^32.

An output may be exactly the same array as an input. Arrays that overlap at an offset give undefined results. The kernel is always linked as kernel_0000, or by its position in a batch, and both conventions can share a cubin.

### Fixed planes

The kernel entry is called kernel. Pass one 64-bit device pointer to 40 consecutive planes of 1024 FP32 values. Launch exactly one block of up to 1024 threads in x with y=z=1. Thread t accesses element t of each plane. There is no bounds guard or grid indexing. Use separate launches or adjust the base pointer for other tiles with this memory layout.

### Operations

Each line produces a new value unless it is a store. Number all value-producing operations from zero, including the first load. Tokens are whitespace separated. No comments or punctuation are accepted.

```
load 0
load 1
load 2
sub 0 1
mul 3 3
mul 1 2
add 4 5
store 0 6
store 1 3
```

This writes (input0 - input1) squared plus input1 times input2 to output 0, and the difference to output 1. Arithmetic is FP32, individually rounded, with subnormals kept. Load takes an input plane index 0–31. Add, sub, mul, min and max take two previously defined value IDs. Fma takes three and computes a × b + c with one rounding. Min and max return the other operand when one is NaN. Const makes a value from a decimal number or from raw FP32 bits such as 0x7f800000. It occupies a register and an instruction slot. Store takes an output index 0–7 followed by a value ID and writes plane 32 + index. Stores form a terminal suffix. Repeated writes to the same plane are rejected. Maximum 64 IR operations, up to 28 live values, no spills. No arbitrary CUDA source, dynamic addressing, branching, reductions, FP16 or shared memory.

A fused normalization, clamp((x - mean) × scale + bias, 0, 6), with inputs 0–3 in that order:

```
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

## Relation to FTLC

[FTLC](https://github.com/rysana-os/ftlc) is a separate, much broader compiler. Since 0.6.0 (31 December 2026) its experimental [CUDA build](https://github.com/rysana-os/ftlc/blob/master/docs/cuda.md) compiles CUDA C++, host and device code, and leaves the final step to machine code to the NVIDIA driver when the program first starts. Spark covers only that final step, for elementwise FP32 programs, and needs neither ptxas nor the driver's compiler. It does not read PTX or CUDA C++, so the two do not work together today. Spark has no FTLC dependency.

## Design

bootstrap.py compiles synthetic seeds per SM. The first supplies the container and the fixed-plane instructions. bootstrap.py checks the expected native opcode layout and records code and metadata positions. The seed supplies the ELF container, five-instruction address prologue and independent 16-byte instruction templates. A second seed supplies templates for fused multiply-add, min, max and constants, stored with operands and scheduling cleared. A third supplies the grid index, bounds check and argument reads for arrays programs. Hopper reads arguments differently from Ampere and Ada, so there are two sequences. Only these seeds are needed. The workload corpus never participates in stencil generation.

spark.cpp parses the text, checks operands and computes last uses. A register bitmap assigns R4–R31. In arrays programs, each access also needs a register pair for its address. Spare registers supply as many pairs as they can so that accesses overlap, and R2:R3 serves the rest one at a time. Arithmetic may reclaim a dying source for its destination. R0–R3 stay reserved. The emitter copies and patches native LDG.E, STG.E, FADD, negated-input FADD and FMUL instructions, relocates EXIT and the trailing self-branch, and fills unused slots with NOPs. It updates the exit metadata and register counts including the pre-Hopper section field. The static file size reflects the maximum capacity. The executed instruction stream varies in length.

Loads overlap. All loads are emitted first when that fits in the 28 working registers, otherwise source order is kept. Each load signals one of dependency barriers 2–5, and only an instruction that touches the loaded register waits. With more than four outstanding loads the last barrier is shared, which ptxas also does. Arithmetic waits only as long as its operands need, using the shortest distances seen in ptxas output: four cycles to a reader in the same unit (add, multiply and fma are one, min and max the other) and five across units. Spark keeps source order, where ptxas also interleaves independent work. Operations that no store depends on are dropped, loads included, though an unused input still has its pointer argument. Spark and ptxas both use 5,214 static slots through EXIT summed across the corpus, including the prologue. Slot count is not a timing prediction.

sass.py holds a static model of the register timing. Assuming every load takes 500 cycles, the median corpus kernel takes 1.04 times the modelled cycles of the ptxas version (1.14 times at 100 cycles, 1.02 at 1000). The model ignores caches, bandwidth and contention between warps. Mean declared register count is 12.6, against 13.8 for ptxas. Every kernel declares two registers more than it uses, as ptxas does. Without them an A100 and an RTX 4090 both faulted on the first kernel that used R14.

## Many kernels in one cubin

```sh
ls work/80/k*.ir | ./spark sm80.pack --link batch.cubin
```

Input paths come from stdin, one per line. The kernels are named kernel_0000, kernel_0001 and so on in input order, up to 9999, and each has the same ABI as a single kernel. In process, call pack.compile with a vector of sources. One invalid program rejects the whole batch.

The container is built from sections of the seed already in each pack. Text is trimmed to each kernel's length, so the 48 corpus kernels take about 1.9 KB each on SM80 instead of 4.8 KB in separate files. Compiling and linking them took about 1 µs per kernel on an Apple Silicon Mac, and that stayed flat up to 4,800 kernels.

linkcheck extracts the instructions from real ptxas cubins with 1, 2, 3 and 48 kernels, and one mixing both calling conventions, runs them through the Spark linker, and requires the result to equal the ptxas file byte for byte. linkrefs.py regenerates those references. Run make test for this and the other offline tests. gpucheck loads linked cubins on a GPU and times them.

## Reproduce the experiment

Measured on Linux x86-64 AMD EPYC 9V74, GCC 14.2, Python 3.12.16, NumPy 2.3.5, ptxas and NVIDIA PTX Compiler 12.9.86, nvdisasm 12.9.88. Put the CUDA binaries on PATH. Set CUDA to the toolkit root and NVLIB to the actual static archive if needed. The examples assume installed headers in the toolkit include directory. Reproduction overwrites work/ and result CSV files. Use a fresh copy to preserve the original run.

```sh
python3 -m pip install numpy
python3 bootstrap.py
make spark nvbench CUDA=/usr/local/cuda NVLIB=/usr/local/cuda/lib64/libnvptxcompiler_static.a
python3 test.py
python3 bench.py
python3 verify.py
```

The saved work tree includes all 48 IR inputs per target, PTX, native output (.native), ptxas (.ref), NVIDIA library (.lib), and disassembly. Use python3 verify.py --reuse-dumps to check the archived traces without running nvdisasm, and the default to disassemble fresh after any rebuild. Without NVIDIA tools, --decode checks rebuilt output with sass.py, after confirming sass.py reproduces the archived nvdisasm text of every .ref file. test.py covers limits, error handling and random programs, and confirms that removing any needed barrier wait, or shortening any arithmetic wait, is detected. The supplied packs are tied to the pinned toolchain. Do not use other versions without auditing layouts.

bench.py fixes seed 8271493 and generates 48 distinct expression DAGs after pack creation. The same 48 run on each target. There are 5–60 operations, 2–12 loads and 1–4 stores. Intermediate values can be reused, loads can occur after arithmetic, and sources may coincide. This is synthetic, template-held-out coverage. The same deterministic cases were used during development and final verification, not a blind test or a representative application workload.

Each compiler receives one timed invocation per case per SM. In-process runs have one separate warm-up (warm rows). The measure is host wall clock for an in-memory program to an in-memory native image, excluding pack loading and file operations. Spark includes parsing, allocation, scheduling, copying and metadata updates. nvbench includes nvPTXCompilerCreate, Compile, result extraction and Destroy with -O3. NVIDIA receives pre-generated PTX. The CLI invokes ptxas -O3 with file I/O and process startup. These are different input languages and optimization budgets. The output of the NVIDIA library matched the CLI byte for byte on all 144 comparisons. The two NVIDIA measurements use the same compiler family. The benchmark runs backends sequentially and each p95 is across programs, not repeated timings of one program.

These timings predate overlapped loads, which added roughly 0.07 µs per kernel in a local comparison on an Apple Silicon Mac. Rerun bench.py for current figures.

| SM | Spark p50 / p95 µs | NVIDIA library p50 / p95 µs | ptxas CLI p50 / p95 µs |
|---|---:|---:|---:|
| 80 | 1.808 / 3.385 | 7527.715 / 9420.197 | 12959.469 / 20501.562 |
| 89 | 1.347 / 2.995 | 7608.032 / 11111.425 | 12243.246 / 17295.156 |
| 90 | 1.798 / 3.305 | 7819.400 / 15721.504 | 14795.560 / 19572.675 |

results/times.csv has raw nanoseconds and sizes. results/verification.csv has per-case instruction slots, registers and outputs. The combined Spark p50 was 1.587 µs, nearest-rank p95 3.305 µs, maximum 3.946 µs. Use the numbers only for host compilation of these bounded kernels. Offline template extraction, process startup for the two embedded paths, driver loading, execution and synchronization are excluded.

## What verification means

verify.py checks the common address prologue against the reference, interprets the disassembled memory and arithmetic operations of each body using NumPy, and compares their output bits with a separate IR evaluator. It checks output plane selection, register bounds, exit metadata and Hopper SW_WAR preservation. All 144 cases agreed, 334,848 FP32 results per backend. The finite test uses 1,024 lanes of uniform values in [-0.12, 0.12] per input plane. The simulator assumes the common prologue computes base + 4 * threadIdx.x. sass.py separately checks stalls and load barriers against a model inferred from ptxas output. Neither simulates the real GPU pipeline, the driver or special floating-point modes. The IR test set does not cover all legal inputs.

## Hardware results

An A100-SXM4 (SM80, AMD Ryzen 5 5600 host, driver 610.57.04), an RTX 4090 (SM89, AMD EPYC 7402P host, driver 610.57.04) and an H100 (SM90, AMD EPYC 9454 host, driver 595.112.13) each ran gpucheck ten times, five each with eager and lazy module loading. Every run passed: the 48 corpus kernels gave the same bits as the ptxas versions, separately and in linked cubins of 1, 4, 16 and 48, and 428 further programs matched a CPU evaluation. Those include random programs and the 28-live-value maximum. NaN results count as equal whatever their payload. Those runs predate constants, fma, min and max. A later round of 450 programs using them matched the CPU four times out of four on an A100, an RTX 4080 and an H100.

The current version, with separate arrays, shorter arithmetic waits and unused operations removed, ran once in each loading mode on an A100 PCIe (Xeon Gold 6248R host), an RTX 4090 (EPYC 7B13) and an H100 (EPYC 7352). All six runs passed: the 48 corpus kernels, the linked cubins and 421 further programs. 321 of those use separate arrays, each at one or two lengths between 1 and 70,001 and block sizes from 1 to 1,024, with an output written over an input as well as to its own array, and with the memory after each output checked for stray writes.

### Against NVIDIA's compiler on the same machine

gpuspeed compiles the same program with Spark and with NVIDIA's PTX compiler library, alternating between them, on those three machines. Results were identical bit for bit. Execution time in microseconds for 16,777,216 elements, launch to completion, mean of the medians of two runs:

| Program | A100 Spark | NVIDIA | RTX 4090 Spark | NVIDIA | H100 Spark | NVIDIA |
|---|---:|---:|---:|---:|---:|---:|
| add | 158.9 | 158.5 | 220.7 | 220.5 | 142.1 | 141.6 |
| normalize | 249.2 | 248.9 | 364.8 | 364.7 | 232.4 | 232.2 |
| polynomial | 144.1 | 139.7 | 148.7 | 148.7 | 106.6 | 106.3 |
| sum12 | 657.6 | 654.0 | 944.4 | 944.6 | 592.2 | 591.4 |
| outputs8 | 571.9 | 568.4 | 775.6 | 772.0 | 507.3 | 505.9 |
| chain | 192.7 | 192.7 | 220.2 | 220.3 | 149.2 | 144.3 |

Spark's code runs as fast as NVIDIA's on most of these and at worst 3.4% slower. Five of the six programs are limited mostly by memory bandwidth, so they would hide a weak instruction schedule. chain, 60 dependent multiply-adds, is the one that would show it.

| | A100 | RTX 4090 | H100 |
|---|---:|---:|---:|
| Spark compile, µs | 7–20 | 7–20 | 13–27 |
| NVIDIA library compile, µs | 5,067–6,364 | 4,977–6,579 | 6,396–8,656 |
| Compile ratio | 310–683 | 313–699 | 258–497 |
| Spark source to first result, µs | 46–56 | 36–49 | 50–67 |
| NVIDIA source to first result, µs | 5,124–6,420 | 5,027–6,630 | 6,487–8,746 |
| First result ratio | 96–115 | 114–148 | 106–151 |

Ranges are over the six programs. Spark's compile time here is several times the figure in the table below. Here each compile follows a GPU launch and a module load instead of running in a tight loop, which probably leaves the CPU caches cold, and the hosts differ. It is the more realistic figure for occasional compilation. NVIDIA receives PTX, a larger input. Raw rows are in results/speed.

### Time to first launch

These are from the earlier ten-run round, before the changes above.

Medians in microseconds per kernel, eager loading, compile through first completed launch:

| | A100 compile | load | total | RTX 4090 compile | load | total | H100 compile | load | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ptxas cubin, already compiled | 0 | 24.6 | 34.4 | 0 | 27.6 | 35.5 | 0 | 21.1 | 30.2 |
| Spark, one kernel per cubin | 2.6 | 27.9 | 40.3 | 4.0 | 33.8 | 45.7 | 3.2 | 24.9 | 36.4 |
| Spark, 16 kernels per cubin | 1.2 | 8.1 | 12.8 | 1.8 | 10.5 | 15.6 | 1.3 | 8.1 | 12.2 |
| Spark, 48 kernels per cubin | 2.3 | 8.3 | 14.0 | 4.3 | 10.5 | 17.9 | 2.3 | 8.3 | 13.3 |

For single kernels, loading the module costs about eight to eleven times as much as compiling. Batching 16 kernels cuts load time per kernel to about a third, and 48 gains nothing more. These are launches of 1,024 threads, so they say little about execution speed on real workloads. Raw rows are in results/hardware.

## Run the hardware tests

```sh
make gpucheck CUDA=/usr/local/cuda
CUDA_MODULE_LOADING=EAGER CUDA_DISABLE_PTX_JIT=1 ./gpucheck > eager.csv
CUDA_MODULE_LOADING=LAZY CUDA_DISABLE_PTX_JIT=1 ./gpucheck > lazy.csv
```

To compare with NVIDIA's compiler on large arrays, with the static compiler library from the CUDA toolkit:

```sh
make gpuspeed CUDA=/usr/local/cuda NVLIB=/usr/local/cuda/lib64/libnvptxcompiler_static.a
./gpuspeed > speed.csv
```

speed.py writes its programs and their PTX, which are already in work/speed.

gpucheck chooses the first visible SM80, SM89 or SM90 device, warms its context, alternates order, launches one block of 1024 threads and checks all 40 planes against ptxas output. The Spark total includes online compilation to first synchronized completion. The prebuilt reference total starts with a ready cubin. Initial transfers, result readback and unloading are outside total. Use only successful runs. The batch1, batch4, batch16 and batch48 rows pack that many kernels into one cubin, and their columns are totals for the batch. This is a differential smoke test, not a throughput benchmark.
