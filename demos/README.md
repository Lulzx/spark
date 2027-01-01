# Spark integration demos

For a live drawing surface on macOS, run `make curve` to open
[Curve Lab](curve/README.md) on the local Metal GPU.

Run the following examples from the repository root with Python 3, Make and a C++17 compiler.

```sh
python3 -m pip install -r demos/requirements.txt
make demos
```

To run one example after building the library, use `python3 -m demos sql`,
replacing `sql` with a name from the table. All inputs are generated locally.

| Demo | Host application | Kernel and result |
| --- | --- | --- |
| [sql](sql.py) | SQLite generates a reference projection over 8,193 sales | Compute revenue, margin and profit together. The host sums profit to 427,876.60. |
| [image](image.py) | Pillow creates a grayscale gradient and a reference lookup table | Adjust contrast and brightness, clamp to 8 bits and save a side-by-side preview in `build/contrast.png`. |
| [inference](inference.py) | NumPy multiplies two matrices and expands per-channel parameters | Apply bias, scale and ReLU6 to 65,600 activations. |
| [signals](signals.py) | NumPy computes a 16-sample moving average and lagged differences | Combine price deviation, momentum and volume into a synthetic score. |
| [search](search.py) | NumPy evaluates candidate polynomials and ranks prediction errors | Compile eight candidates and recover `2x² − x + 0.5` with zero mean squared error. |

## What runs offline

The [demo harness](runtime.py) builds expressions with `spark.input` and
compiles them with `spark.compile`. It decodes each cubin with
[tools/sass.py](../tools/sass.py), checks instruction timing and compares the
expression to the IR. NumPy evaluates the decoded arithmetic on the CPU.
Each output must match the host reference bit for bit in FP32. One full
offline run checks **813,543 output values** across SM80, SM89 and SM90.

## GPU comparison

On a CUDA host with a matching GPU and CuPy installed, use these commands.

```sh
make lib
python3 -m unittest tests.test_cuda
python3 -m demos --gpu
python3 -m demos inference --gpu
```

We ran the five demos on an RTX 4090 with driver 580.196.07, Python 3.10.12,
CuPy 13.6.0, NumPy 2.2.6 and Pillow 11.3.0. Both Spark and eager CuPy matched
the host references bit for bit on every run.

| Expression | Spark compile | Eager CuPy | Spark call | Warm speedup |
| --- | ---: | ---: | ---: | ---: |
| Three-column projection | 7.09 µs | 13.57 µs | 11.27 µs | 1.20× |
| Image contrast | 9.01 µs | 26.79 µs | 8.84 µs | 3.03× |
| Bias, scale and ReLU6 | 8.12 µs | 16.17 µs | 9.39 µs | 1.72× |
| Rolling signal | 8.06 µs | 19.86 µs | 9.61 µs | 2.07× |
| Polynomial, per candidate | 7.71 µs | 24.475 µs | 8.455 µs | 2.89× |

Each row reports the median of [five runs](../results/demos/rtx4090.csv).
For polynomial search the median pools eight candidates across five runs.
The compile column measures lowering an existing expression and producing
a cubin with an open pack, using 51 warm calls per run.

Warm speedup divides eager CuPy time by Spark call time on GPU-resident
arrays. Each run alternates order over 22 synchronized wall-clock samples
per implementation after warm-up and takes the median. Both paths allocate
their outputs. Timings include Python dispatch, allocation and synchronization.
For these small inputs, launch overhead can dominate.

Compilation, module loading, transfers and host work such as SQL queries,
matrix multiplication and ranking are excluded from the speedup. These
numbers apply only to the listed expressions. A one-off
call can cost more than eager evaluation once setup is included.

## Scoring a full polynomial search

`python3 -m benchmarks.search` measures eight candidate predictions, mean
squared errors, selection of the best candidate and retrieval of its index.
Each method uses resident GPU inputs. Timings exclude setup and compilation.
The benchmark checks every prediction against NumPy and rotates execution
order for 33 warm searches per method and input size.

In a [separate RTX 4090 run](../results/demos/search-rtx4090.csv) with driver
620.73.04 and CuPy 13.6.0, one multi-output Spark launch reduced median
search time from 577 to 428 µs at 4,097 samples. Vectorized CuPy was faster
at 279 µs. CuPy broadcasts the coefficients to produce a matrix directly.
Both Spark paths stack eight arrays before scoring. All three methods
selected the same polynomial at each tested size.
