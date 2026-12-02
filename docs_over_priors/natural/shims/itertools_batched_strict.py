"""Python 3.13: `itertools.batched` takes a keyword-only `strict` flag that rejects a short final batch."""

import itertools

_released_batched = itertools.batched


def batched(iterable, n, *, strict=False):
    # The released call validates `n` eagerly, as the 3.13 function does, before any batch is drawn.
    batches = _released_batched(iterable, n)
    return _strict(batches, n) if strict else batches


def _strict(batches, n):
    for batch in batches:
        if len(batch) != n:
            raise ValueError("batched(): incomplete batch")
        yield batch


_FACADE_PATCHES = {"itertools": ({"batched": batched}, ())}
