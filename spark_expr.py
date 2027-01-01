"""Build FP32 expression graphs and lower them to Spark's arrays IR."""
from dataclasses import dataclass, field
import math
from numbers import Integral, Real
import struct


@dataclass(frozen=True, eq=False)
class Expr:
    """An elementwise FP32 expression. Construct inputs with spark.input(name)."""

    _op: str
    _args: tuple = ()

    def __bool__(self):
        raise TypeError("Spark expressions cannot be used as Python conditions")

    def __add__(self, other):
        return Expr("add", (self, _value(other)))

    def __radd__(self, other):
        return Expr("add", (_value(other), self))

    def __sub__(self, other):
        return Expr("sub", (self, _value(other)))

    def __rsub__(self, other):
        return Expr("sub", (_value(other), self))

    def __mul__(self, other):
        return Expr("mul", (self, _value(other)))

    def __rmul__(self, other):
        return Expr("mul", (_value(other), self))

    def __neg__(self):
        # Multiplying by -1 also reverses the sign of zero.
        return self * -1

    def __pow__(self, exponent):
        if isinstance(exponent, bool) or not isinstance(exponent, Integral):
            raise TypeError("expected an integer exponent")
        if exponent < 1:
            raise ValueError("exponent must be positive")
        result = self
        for bit in bin(exponent)[3:]:
            result = result * result
            if bit == "1":
                result = result * self
        return result

    def minimum(self, other):
        return minimum(self, other)

    def maximum(self, other):
        return maximum(self, other)

    def clip(self, low, high):
        return clip(self, low, high)

    def fma(self, b, c):
        return fma(self, b, c)


def input(name):
    """Declare an array input. Equal names refer to the same array."""
    if not isinstance(name, str):
        raise TypeError("input name must be a string")
    if not name.strip():
        raise ValueError("input name cannot be empty")
    return Expr("load", (name,))


def _value(value):
    if isinstance(value, Expr):
        return value
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("expected a Spark expression or real scalar")
    try:
        number = float(value)
        bits = struct.pack(">f", number).hex()
    except OverflowError as error:
        raise ValueError("constant out of FP32 range") from error
    if not math.isfinite(number):
        raise ValueError("expected a finite FP32 constant")
    return Expr("const", ("0x" + bits,))


def minimum(a, b):
    return Expr("min", (_value(a), _value(b)))


def maximum(a, b):
    return Expr("max", (_value(a), _value(b)))


def clip(x, low, high):
    return minimum(maximum(x, low), high)


def fma(a, b, c):
    """Compute a * b + c with a single FP32 rounding."""
    return Expr("fma", (_value(a), _value(b), _value(c)))


def _outputs(expr):
    outputs = tuple(expr) if isinstance(expr, (list, tuple)) else (expr,)
    if not outputs:
        raise ValueError("expected at least one output")
    if not all(isinstance(node, Expr) for node in outputs):
        raise TypeError("expected a Spark expression or a list or tuple of expressions")
    return outputs


def lower(expr):
    """Return (IR, input names) in left-to-right first-use order."""
    outputs = _outputs(expr)
    names = {}
    ids = {}
    instructions = {}
    # Postorder traversal avoids Python recursion limits on long chains.
    stack = [(node, False) for node in reversed(outputs)]
    while stack:
        node, ready = stack.pop()
        if node in ids:
            continue
        op, args = node._op, node._args
        if op == "load":
            instruction = f"load {names.setdefault(args[0], len(names))}"
        elif op == "const":
            instruction = f"const {args[0]}"
        elif ready:
            instruction = op + " " + " ".join(str(ids[arg]) for arg in args)
        else:
            stack.append((node, True))
            stack.extend((arg, False) for arg in reversed(args))
            continue
        # Identical instructions always reference the same immutable SSA values.
        ids[node] = instructions.setdefault(instruction, len(instructions))
    if not names:
        raise ValueError("at least one array input is required")
    stores = [f"store {i} {ids[node]}" for i, node in enumerate(outputs)]
    return "\n".join(["arrays", *instructions, *stores]) + "\n", tuple(names)


@dataclass(frozen=True, eq=False)
class Kernel:
    """Compiled arrays kernel. Call with GPU arrays in the order given by inputs."""

    source: str
    image: bytes = field(repr=False)
    inputs: tuple
    outputs: int
    _functions: dict = field(default_factory=dict, init=False, repr=False)

    @property
    def sm(self):
        return self.image[48]  # CUDA target in the ELF flags

    def __call__(self, *args):
        from spark_cuda import run
        return run(self, *args)
