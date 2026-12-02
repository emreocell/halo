"""Python 3.14: public max-heap functions in `heapq`, the mirror images of the min-heap ones.

Python 3.12 already carries the private max-heap helpers the release made public;
the two it lacks (push and push-then-pop) are built from its private sift routines.
"""

import heapq


def _require_list(heap):
    if not isinstance(heap, list):
        raise TypeError("heap argument must be a list")


def heapify_max(heap, /):
    _require_list(heap)
    heapq._heapify_max(heap)


def heappush_max(heap, item, /):
    _require_list(heap)
    heap.append(item)
    heapq._siftdown_max(heap, 0, len(heap) - 1)


def heappop_max(heap, /):
    _require_list(heap)
    return heapq._heappop_max(heap)


def heapreplace_max(heap, item, /):
    _require_list(heap)
    return heapq._heapreplace_max(heap, item)


def heappushpop_max(heap, item, /):
    _require_list(heap)
    if heap and item < heap[0]:
        item, heap[0] = heap[0], item
        heapq._siftup_max(heap, 0)
    return item


_FACADE_PATCHES = {
    "heapq": (
        {
            "heapify_max": heapify_max,
            "heappush_max": heappush_max,
            "heappop_max": heappop_max,
            "heapreplace_max": heapreplace_max,
            "heappushpop_max": heappushpop_max,
        },
        (),
    )
}
