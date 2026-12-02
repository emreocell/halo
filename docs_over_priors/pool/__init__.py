"""Base functions the mutation families are applied to."""

from docs_over_priors.pool.calendar_ops import CALENDAR_FUNCTIONS
from docs_over_priors.pool.iteration_ops import ITERATION_FUNCTIONS
from docs_over_priors.pool.math_ops import MATH_FUNCTIONS
from docs_over_priors.pool.numeric_ops import NUMERIC_FUNCTIONS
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
POOL_BY_NAME: dict[str, PoolFunction] = {function.name: function for function in POOL}

__all__ = ["MISSING", "POOL", "POOL_BY_NAME", "Param", "PoolFunction"]
