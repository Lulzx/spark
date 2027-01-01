"""Compile candidate polynomials and rank predictions against observations."""
import numpy as np

from .runtime import execute


def run(compiler, cp):
    x = np.linspace(-1, 1, 4097, dtype=np.float32)
    target = 2 * x * x - x + 0.5
    scores = []
    for a in (-2, -1, 1, 2):
        for b in (-1, 1):
            def candidate(x):
                return (x * a + b) * x + 0.5,

            expected = np.polynomial.polynomial.polyval(x, np.array([0.5, b, a], dtype="f4"))
            prediction, = execute(compiler, f"Polynomial {a:+}x²{b:+}x+.5",
                                  candidate, [x], [expected], cp)
            scores.append((np.mean((prediction - target) ** 2), a, b))
    if min(scores) != (0, 2, -1):
        raise ValueError("Did not recover target polynomial")
    print("  Best fit: 2x² - x + 0.5, mean squared error 0")
