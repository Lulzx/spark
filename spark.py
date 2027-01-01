"""In-memory Spark compilation. Run make lib before importing this module."""
import ctypes as C
import os
from pathlib import Path
import sys
from threading import Lock
from weakref import finalize

from spark_expr import Expr, Kernel, clip, fma, input, lower, maximum, minimum

_name = "libspark.dylib" if sys.platform == "darwin" else "libspark.so"
_lib = C.CDLL(str(Path(__file__).resolve().parent / "build" / _name))


def _bind(name, result, *args):
    fn = getattr(_lib, "spark_" + name)
    fn.restype = result
    fn.argtypes = args
    return fn


_ptr, _str = C.c_void_p, C.c_char_p
_open = _bind("open", _ptr, _str)
_close = _bind("close", None, _ptr)
_compile = _bind("compile", _ptr, _ptr, _str)
_link = _bind("link", _ptr, _ptr, C.POINTER(_str), C.c_size_t)
_data = _bind("data", _ptr, _ptr)
_size = _bind("size", C.c_size_t, _ptr)
_free = _bind("free", None, _ptr)
_error = _bind("error", _str)


class SparkError(RuntimeError):
    """Pack loading or compilation failed."""


def _checked(handle):
    if not handle:
        raise SparkError(_error().decode(errors="replace"))
    return handle


def _cstring(value):
    if b"\0" in value:
        raise ValueError("embedded NUL")
    return value


def _source(text):
    if not isinstance(text, str):
        raise TypeError("expected IR as str")
    return _cstring(text.encode())


class Compiler:
    """Reuse a trusted pack across compilations. Calls on one instance serialize."""

    def __init__(self, path):
        self._lock = Lock()
        self._pack = _checked(_open(_cstring(os.fsencode(path))))
        self._release = finalize(self, _close, self._pack)

    def close(self):
        with self._lock:
            self._release()
            self._pack = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _image(self, fn, *args):
        with self._lock:
            if not self._pack:
                raise ValueError("compiler is closed")
            image = _checked(fn(self._pack, *args))
        try:
            return C.string_at(_data(image), _size(image))
        finally:
            _free(image)

    def compile(self, source):
        """Return cubin bytes for one IR string."""
        return self._image(_compile, _source(source))

    def link(self, sources):
        """Return one cubin with numbered kernels in iterable order."""
        if isinstance(sources, (str, bytes)):
            raise TypeError("expected an iterable of IR strings")
        texts = [_source(src) for src in sources]
        return self._image(_link, (_str * len(texts))(*texts), len(texts))


def compile(expr, pack="packs/sm80.pack"):
    """Compile one or more expressions with a trusted pack path or open Compiler."""
    source, inputs = lower(expr)
    if isinstance(pack, Compiler):
        image = pack.compile(source)
    else:
        with Compiler(pack) as compiler:
            image = compiler.compile(source)
    outputs = len(expr) if isinstance(expr, (list, tuple)) else 1
    return Kernel(source, image, inputs, outputs)
