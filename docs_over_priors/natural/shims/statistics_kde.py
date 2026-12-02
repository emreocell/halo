"""Python 3.13: `statistics.kde` builds a kernel density estimate (or its cumulative distribution) from samples."""

import math
import statistics
from bisect import bisect_left, bisect_right

# Per kernel: density K(t), cumulative W(t), and the half-width of its support in units of h (None: unbounded).
_KERNELS = {
    "normal": (
        lambda t: math.exp(-t * t / 2) / math.sqrt(2 * math.pi),
        lambda t: (1.0 + math.erf(t / math.sqrt(2))) / 2,
        None,
    ),
    "logistic": (lambda t: 0.5 / (1.0 + math.cosh(t)), lambda t: 1.0 - 1.0 / (math.exp(t) + 1.0), None),
    "sigmoid": (lambda t: (1 / math.pi) / math.cosh(t), lambda t: (2 / math.pi) * math.atan(math.exp(t)), None),
    "rectangular": (lambda t: 0.5, lambda t: t / 2 + 0.5, 1.0),
    "triangular": (lambda t: 1.0 - abs(t), lambda t: t * t * (0.5 if t < 0.0 else -0.5) + t + 0.5, 1.0),
    "parabolic": (lambda t: 0.75 * (1.0 - t * t), lambda t: -0.25 * t**3 + 0.75 * t + 0.5, 1.0),
    "quartic": (
        lambda t: 15 / 16 * (1.0 - t * t) ** 2,
        lambda t: 3 / 16 * t**5 - 5 / 8 * t**3 + 15 / 16 * t + 0.5,
        1.0,
    ),
    "triweight": (
        lambda t: 35 / 32 * (1.0 - t * t) ** 3,
        lambda t: 35 / 32 * (-1 / 7 * t**7 + 3 / 5 * t**5 - t**3 + t) + 0.5,
        1.0,
    ),
    "cosine": (
        lambda t: math.pi / 4 * math.cos(math.pi / 2 * t),
        lambda t: math.sin(math.pi / 2 * t) / 2 + 0.5,
        1.0,
    ),
}
_ALIASES = {"gauss": "normal", "uniform": "rectangular", "epanechnikov": "parabolic", "biweight": "quartic"}


def kde(data, h, kernel="normal", *, cumulative=False):
    n = len(data)
    if not n:
        raise statistics.StatisticsError("Empty data sequence")
    if not isinstance(data[0], int | float):
        raise TypeError("Data sequence must contain ints or floats")
    if h <= 0.0:
        raise statistics.StatisticsError(f"Bandwidth h must be positive, not {h=!r}")
    name = _ALIASES.get(kernel, kernel)
    if name not in _KERNELS:
        raise statistics.StatisticsError(f"Unknown kernel name: {kernel!r}")
    density, distribution, support = _KERNELS[name]
    if support is None:

        def pdf(x):
            return sum(density((x - x_i) / h) for x_i in data) / (n * h)

        def cdf(x):
            return sum(distribution((x - x_i) / h) for x_i in data) / n

    else:
        sample = sorted(data)
        reach = h * support

        def pdf(x):
            low, high = bisect_left(sample, x - reach), bisect_right(sample, x + reach)
            return sum(density((x - x_i) / h) for x_i in sample[low:high]) / (n * h)

        def cdf(x):
            # Every sample left of the window contributes a whole unit of probability mass.
            low, high = bisect_left(sample, x - reach), bisect_right(sample, x + reach)
            return sum((distribution((x - x_i) / h) for x_i in sample[low:high]), low) / n

    return cdf if cumulative else pdf


_FACADE_PATCHES = {"statistics": ({"kde": kde}, ())}
