"""Optional CuPy launch support for Spark expression kernels."""


def run(kernel, *args):
    """Return a new array (or tuple of arrays) on the current CuPy stream."""
    if len(args) != len(kernel.inputs):
        names = ", ".join(kernel.inputs)
        raise TypeError(f"Expected {len(kernel.inputs)} inputs ({names}), got {len(args)}")
    if not args:
        raise ValueError("At least one input array is required to determine the output shape")
    try:
        import cupy as cp
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Launching a Spark expression requires CuPy and NumPy") from exc

    device = cp.cuda.runtime.getDevice()
    for name, x in zip(kernel.inputs, args):
        if not isinstance(x, cp.ndarray) or x.dtype != cp.float32:
            raise TypeError(f"{name} must be a CuPy float32 array")
        if x.device.id != device:
            raise ValueError(f"{name} must be on the current CUDA device")
        if x.shape != args[0].shape or not x.flags.c_contiguous:
            raise ValueError("All inputs must be C-contiguous with identical shapes")

    n = args[0].size
    if n > 2**32 - 256:
        raise ValueError("Too many elements for Spark's 32-bit grid")
    key = (device, cp.cuda.driver.ctxGetCurrent())
    if key not in kernel._functions:
        sm = int(cp.cuda.Device(device).compute_capability)
        if sm != kernel.sm:
            raise ValueError(f"Kernel targets SM{kernel.sm}, active device is SM{sm}")
        module = cp.cuda.function.Module()
        module.load(kernel.image)
        kernel._functions[key] = module, module.get_function("kernel_0000")

    shape = args[0].shape
    outputs = tuple(cp.empty(shape, dtype=cp.float32) for _ in range(kernel.outputs))
    if n:
        _, fn = kernel._functions[key]
        fn(((n + 255) // 256,), (256,), (*args, *outputs, np.uint32(n)),
           stream=cp.cuda.get_current_stream())
    return outputs[0] if len(outputs) == 1 else outputs
