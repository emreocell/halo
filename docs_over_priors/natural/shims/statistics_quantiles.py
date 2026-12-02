"""Python 3.13: `statistics.quantiles` accepts a single data point and repeats it as every cut point."""

import statistics

_released_quantiles = statistics.quantiles


def quantiles(data, *, n=4, method="exclusive"):
    if n < 1:
        raise statistics.StatisticsError("n must be at least 1")
    data = sorted(data)
    if not data:
        raise statistics.StatisticsError("must have at least one data point")
    if len(data) == 1:
        return data * (n - 1)
    return _released_quantiles(data, n=n, method=method)


_FACADE_PATCHES = {"statistics": ({"quantiles": quantiles}, ())}
