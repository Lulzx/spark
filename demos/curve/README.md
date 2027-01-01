# Curve Lab

Draw a signal, compare polynomial approximations and inspect the code behind
the plot. Everything runs locally. No account, cloud GPU or network is needed
after installation.

```sh
# From the repository root with Make, a C++17 compiler and Python 3
python3 -m pip install numpy
make curve
```

Open [localhost:8765](http://127.0.0.1:8765/) if the browser does not open
automatically. Stop the server with Ctrl+C.

![Curve Lab on an Apple M4 Pro](preview.png)

## Explore the fit

1. Choose **Cubic**. Auto pick should select degree 3.
2. Choose **Noise** and turn on **Show all fits**. Select individual degrees
   to compare how much of the noise each model follows.
3. Select **Clear** and drag across the plot to draw your own signal. **Undo**
   restores the previous stroke. **Auto pick** selects the simplest fit
   within 0.01 of the best root mean square error on the 257 input points.
4. Expand **Inspect generated kernel** to inspect the Metal shader on a Mac,
   Spark IR, decoded NVIDIA instructions or the downloadable CUDA binary.

## Execution modes

NumPy estimates the coefficients for degrees 1 through 8 by least squares.
Spark builds the eight FP32 expressions using Horner's method. Every update
checks all 2,056 predicted values bit for bit against NumPy before scoring.

- **Mac with Metal**. `make curve` builds a small Objective-C++ bridge.
  The demo translates the Spark graph into one Metal shader at startup.
  Each edit supplies 44 coefficients and 257 samples to the local GPU.
  The time shown is the Metal command buffer duration, excluding fitting,
  shader compilation, verification and the browser. This adapter supports
  the operations in this demo only.
- **CPU**. Run `make lib` and `python3 -m demos.curve --cpu --open`.
  The checker decodes the cubin and evaluates its arithmetic with NumPy.
- **NVIDIA**. With CuPy and an SM80, SM89 or SM90 GPU, run `make lib` and
  `python3 -m demos.curve --gpu --open` to launch the cubin on that device.

The NVIDIA compile time measures lowering and compiling one graph with the
coefficients embedded. On Mac and CPU the default export targets SM89.
Use `--sm 80` or `--sm 90` to change it. The exported `kernel_0000` takes
one input pointer, eight output pointers in degree order, then a 32-bit count.
A Mac runs the Metal shader independently of this export.

Run `python3 -m unittest demos.curve.test_curve` to verify the offline paths
and, when built, the Metal bridge.
