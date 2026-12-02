"""The real standard-library changes the natural slice is built from, each quoted from its official source.

Quotes are short excerpts of the Python documentation (PSF), fetched with Firecrawl
from the pages in `provenance`; each change names the page and section it comes from
and the trusted shim that emulates the newer release on Python 3.12.
"""

from dataclasses import dataclass
from types import ModuleType

from docs_over_priors.natural.shims import (
    decimal_ieee_context,
    functools_placeholder,
    heapq_max_heap,
    itertools_batched_strict,
    math_fma,
    statistics_kde,
    statistics_quantiles,
)

DOCS_ROOT = "https://docs.python.org/3.14"
WHATS_NEW = "whatsnew"
LIBRARY = "library"
SOURCE_KINDS = (WHATS_NEW, LIBRARY)


@dataclass(frozen=True)
class Change:
    """One documented change of a pure standard-library API.

    `quote` is the changelog text, verbatim from the page at `quote_url`, which is
    a What's New section (`source_kind` `whatsnew`) or, for a change What's New does
    not list, the "Changed in version" note of the library reference (`library`).
    `reference` is a short verbatim excerpt of the function's library documentation; `api` names what
    changed, as the item's update notice heads it.
    """

    key: str
    api: str
    version: str
    module: str
    kind: str
    source_kind: str
    quote: str
    quote_url: str
    signatures: tuple[str, ...]
    reference: str
    reference_url: str
    shim: ModuleType

    @property
    def source(self) -> str:
        """The `meta["source"]` tag of the change's items."""
        prefix = "python-whatsnew" if self.source_kind == WHATS_NEW else "python-library-docs"
        return f"{prefix}-{self.version}"


CHANGES = {
    change.key: change
    for change in (
        Change(
            key="itertools.batched.strict",
            api="itertools.batched",
            version="3.13",
            module="itertools",
            kind="new parameter",
            source_kind=WHATS_NEW,
            quote=(
                "batched() has a new strict parameter, which raises a ValueError if the final batch is shorter "
                "than the specified batch size."
            ),
            quote_url=f"{DOCS_ROOT}/whatsnew/3.13.html#itertools",
            signatures=("itertools.batched(iterable, n, *, strict=False)",),
            reference=(
                "Batch data from the iterable into tuples of length n. The last batch may be shorter than n. "
                "If strict is true, will raise a ValueError if the final batch is shorter than n."
            ),
            reference_url=f"{DOCS_ROOT}/library/itertools.html#itertools.batched",
            shim=itertools_batched_strict,
        ),
        Change(
            key="math.fma",
            api="math.fma",
            version="3.13",
            module="math",
            kind="new function",
            source_kind=WHATS_NEW,
            quote=(
                "The new function fma() performs fused multiply-add operations. This computes x * y + z with only "
                "a single round, and so avoids any intermediate loss of precision."
            ),
            quote_url=f"{DOCS_ROOT}/whatsnew/3.13.html#math",
            signatures=("math.fma(x, y, z)",),
            reference=(
                "Fused multiply-add operation. Return (x * y) + z, computed as though with infinite precision and "
                "range followed by a single round to the float format. This operation often provides better "
                "accuracy than the direct expression (x * y) + z."
            ),
            reference_url=f"{DOCS_ROOT}/library/math.html#math.fma",
            shim=math_fma,
        ),
        Change(
            key="statistics.kde",
            api="statistics.kde",
            version="3.13",
            module="statistics",
            kind="new function",
            source_kind=WHATS_NEW,
            quote=(
                "Add kde() for kernel density estimation. This makes it possible to estimate a continuous "
                "probability density function from a fixed number of discrete samples."
            ),
            quote_url=f"{DOCS_ROOT}/whatsnew/3.13.html#statistics",
            signatures=("statistics.kde(data, h, kernel='normal', *, cumulative=False)",),
            reference=(
                "Create a continuous probability density function or cumulative distribution function from "
                "discrete samples. The degree of smoothing is controlled by the scaling parameter h which is "
                "called the bandwidth. Kernels that give some weight to every sample point include normal (gauss), "
                "logistic, and sigmoid. Kernels that only give weight to sample points within the bandwidth include "
                "rectangular (uniform), triangular, parabolic (epanechnikov), quartic (biweight), triweight, and "
                "cosine. If cumulative is true, will return a cumulative distribution function."
            ),
            reference_url=f"{DOCS_ROOT}/library/statistics.html#statistics.kde",
            shim=statistics_kde,
        ),
        Change(
            key="statistics.quantiles.single_point",
            api="statistics.quantiles",
            version="3.13",
            module="statistics",
            kind="changed behavior",
            source_kind=LIBRARY,
            quote=(
                "Changed in version 3.13: No longer raises an exception for an input with only a single data point. "
                "This allows quantile estimates to be built up one sample point at a time becoming gradually more "
                "refined with each new data point."
            ),
            quote_url=f"{DOCS_ROOT}/library/statistics.html#statistics.quantiles",
            signatures=("statistics.quantiles(data, *, n=4, method='exclusive')",),
            reference=(
                "Divide data into n continuous intervals with equal probability. Returns a list of n - 1 cut points "
                "separating the intervals."
            ),
            reference_url=f"{DOCS_ROOT}/library/statistics.html#statistics.quantiles",
            shim=statistics_quantiles,
        ),
        Change(
            key="heapq.max_heap",
            api="heapq max-heap functions",
            version="3.14",
            module="heapq",
            kind="new functions",
            source_kind=WHATS_NEW,
            quote=(
                "The heapq module has improved support for working with max-heaps, via the following new "
                "functions: heapify_max(), heappush_max(), heappop_max(), heapreplace_max(), heappushpop_max()"
            ),
            quote_url=f"{DOCS_ROOT}/whatsnew/3.14.html#heapq",
            signatures=(
                "heapq.heapify_max(x)",
                "heapq.heappush_max(heap, item)",
                "heapq.heappop_max(heap)",
                "heapq.heappushpop_max(heap, item)",
                "heapq.heapreplace_max(heap, item)",
            ),
            reference=(
                "heapify_max: Transform list x into a max-heap, in-place, in linear time. "
                "heappush_max: Push the value item onto the max-heap heap, maintaining the max-heap invariant. "
                "heappop_max: Pop and return the largest item from the max-heap heap, maintaining the max-heap "
                "invariant. "
                "heappushpop_max: Push item on the max-heap heap, then pop and return the largest item from heap. "
                "heapreplace_max: Pop and return the largest item from the max-heap heap and also push the new item."
            ),
            reference_url=f"{DOCS_ROOT}/library/heapq.html#heapq.heapify_max",
            shim=heapq_max_heap,
        ),
        Change(
            key="decimal.IEEEContext",
            api="decimal.IEEEContext",
            version="3.14",
            module="decimal",
            kind="new function",
            source_kind=WHATS_NEW,
            quote=(
                "Expose IEEEContext() to support creation of contexts corresponding to the IEEE 754 (2008) decimal "
                "interchange formats."
            ),
            quote_url=f"{DOCS_ROOT}/whatsnew/3.14.html#decimal",
            signatures=("decimal.IEEEContext(bits)",),
            reference=(
                "Return a context object initialized to the proper values for one of the IEEE interchange formats. "
                "The argument must be a multiple of 32 and less than IEEE_CONTEXT_MAX_BITS."
            ),
            reference_url=f"{DOCS_ROOT}/library/decimal.html#decimal.IEEEContext",
            shim=decimal_ieee_context,
        ),
        Change(
            key="functools.Placeholder",
            api="functools.Placeholder",
            version="3.14",
            module="functools",
            kind="new sentinel",
            source_kind=WHATS_NEW,
            quote=(
                "Add the Placeholder sentinel. This may be used with the partial() or partialmethod() functions to "
                "reserve a place for positional arguments in the returned partial object."
            ),
            quote_url=f"{DOCS_ROOT}/whatsnew/3.14.html#functools",
            signatures=("functools.partial(func, /, *args, **keywords)", "functools.Placeholder"),
            reference=(
                "If Placeholder sentinels are present in args, they will be filled first when partial() is called. "
                "This makes it possible to pre-fill any positional argument with a call to partial(); without "
                "Placeholder, only the chosen number of leading positional arguments can be pre-filled. If any "
                "Placeholder sentinels are present, all must be filled at call time."
            ),
            reference_url=f"{DOCS_ROOT}/library/functools.html#functools.partial",
            shim=functools_placeholder,
        ),
    )
}
