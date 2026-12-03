"""Base functions the mutation families are applied to."""

from docs_over_priors.pool.calendar_ops import CALENDAR_FUNCTIONS
from docs_over_priors.pool.iteration_ops import ITERATION_FUNCTIONS
from docs_over_priors.pool.math_ops import MATH_FUNCTIONS
from docs_over_priors.pool.numeric_ops import NUMERIC_FUNCTIONS
from docs_over_priors.pool.numpy_ops import NUMPY_FUNCTIONS, NUMPY_LIBRARY
from docs_over_priors.pool.pandas_ops import PANDAS_FUNCTIONS, PANDAS_LIBRARY
from docs_over_priors.pool.position_ops import POSITION_FUNCTIONS
from docs_over_priors.pool.regex_ops import REGEX_FUNCTIONS, REGEX_STDLIB_FUNCTIONS
from docs_over_priors.pool.sequence_ops import SEQUENCE_FUNCTIONS
from docs_over_priors.pool.spec import MISSING, Param, PoolFunction
from docs_over_priors.pool.text_ops import TEXT_FUNCTIONS

POOL: tuple[PoolFunction, ...] = tuple(
    sorted(
        (
            *SEQUENCE_FUNCTIONS,
            *NUMERIC_FUNCTIONS,
            *TEXT_FUNCTIONS,
            *REGEX_STDLIB_FUNCTIONS,
            *CALENDAR_FUNCTIONS,
            *POSITION_FUNCTIONS,
            *ITERATION_FUNCTIONS,
            *MATH_FUNCTIONS,
            *REGEX_FUNCTIONS,
        ),
        key=lambda function: function.name,
    )
)
# Opt-in: generated items draw from one pool only (`pool_of`), so the stdlib pool and every split built from it
# stay as they were when numpy was added.
NUMPY_POOL: tuple[PoolFunction, ...] = tuple(sorted(NUMPY_FUNCTIONS, key=lambda function: function.name))
PANDAS_POOL: tuple[PoolFunction, ...] = tuple(sorted(PANDAS_FUNCTIONS, key=lambda function: function.name))
POOL_BY_NAME: dict[str, PoolFunction] = {function.name: function for function in POOL}
NUMPY_BY_NAME: dict[str, PoolFunction] = {function.name: function for function in NUMPY_POOL}
PANDAS_BY_NAME: dict[str, PoolFunction] = {function.name: function for function in PANDAS_POOL}
OPT_IN_POOLS: dict[str, tuple[PoolFunction, ...]] = {NUMPY_LIBRARY: NUMPY_POOL, PANDAS_LIBRARY: PANDAS_POOL}


def pool_of(function: PoolFunction) -> tuple[PoolFunction, ...]:
    """The pool `function` belongs to: the functions an item built around it may chain, document and mutate."""
    return OPT_IN_POOLS.get(function.library, POOL)


__all__ = [
    "MISSING",
    "NUMPY_BY_NAME",
    "NUMPY_LIBRARY",
    "NUMPY_POOL",
    "OPT_IN_POOLS",
    "PANDAS_BY_NAME",
    "PANDAS_LIBRARY",
    "PANDAS_POOL",
    "POOL",
    "POOL_BY_NAME",
    "Param",
    "PoolFunction",
    "pool_of",
]
