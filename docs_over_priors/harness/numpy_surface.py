"""The slice of NumPy a numpy-enabled item may use, and what the sandbox does to keep the rest out.

Standalone on purpose (standard library only): the sandbox child imports this file
from its own directory, outside the package.

An item opts in by listing `numpy` among its imports. Candidate code then sees
`numpy` through a facade holding only the names below: pure array math on values
the candidate built itself. Everything that reaches files (`load`, `save`,
`memmap`, `ndarray.tofile`), processes or native code (`ctypeslib`, `f2py`,
`ndarray.ctypes`), raw memory (`frombuffer`, `as_strided`, `empty`) or the machine
(`show_config`) is absent, and the attribute names of the routes that hang off arrays are refused by the AST screen.

One route stays open at the Python level: NumPy reads raw memory from any object whose class carries
`__array_interface__`, and a class built from a name assembled at run time passes the screen. The audit hook does not
see it, so numpy items belong inside the container the large runs use.
"""

PACKAGE = "numpy"

# Set to "1" by the environments that run scoring inside a locked container (Modal images, HF Jobs): a numpy item
# is scored nowhere else, because numpy can reach raw process memory (see `PROTOCOL_PREFIX`).
CONTAINER_MARKER = "DOP_SANDBOX_CONTAINER"

CREATION = (
    "array asarray zeros ones full zeros_like ones_like full_like arange linspace logspace eye identity tri tril triu "
    "diag meshgrid indices copy"
)
ELEMENTWISE = (
    "add subtract multiply divide floor_divide mod fmod power negative absolute sign sqrt cbrt square exp expm1 exp2 "
    "log log2 log10 log1p sin cos tan arcsin arccos arctan arctan2 hypot sinh cosh tanh deg2rad rad2deg reciprocal "
    "maximum minimum fmax fmin floor ceil trunc rint round fix clip isnan isinf isfinite copysign gcd lcm nan_to_num "
    "isclose allclose array_equal equal not_equal less less_equal greater greater_equal logical_and logical_or "
    "logical_not logical_xor bitwise_and bitwise_or bitwise_xor invert left_shift right_shift heaviside logaddexp"
)
REDUCTIONS = (
    "sum prod mean median average std var min max ptp argmin argmax all any count_nonzero nansum nanmean nanmax "
    "nanmin nanmedian nanprod cumsum cumprod nancumsum nancumprod diff ediff1d trapezoid percentile quantile "
    "nanpercentile bincount histogram histogram_bin_edges digitize searchsorted interp convolve correlate polyval "
    "outer inner cross trace"
)
SORTING_AND_SETS = (
    "sort argsort partition argpartition lexsort unique flatnonzero nonzero where argwhere extract take compress "
    "select choose intersect1d union1d setdiff1d setxor1d isin"
)
SHAPING = (
    "concatenate stack vstack hstack dstack column_stack array_split reshape ravel transpose swapaxes moveaxis "
    "expand_dims squeeze flip fliplr flipud roll rot90 pad broadcast_to atleast_1d atleast_2d append insert delete "
    "resize trim_zeros tile repeat"
)
CONSTANTS_AND_TYPES = (
    "pi e inf nan newaxis int8 int16 int32 int64 uint8 uint16 uint32 uint64 float32 float64 bool_ dtype ndarray"
)

FUNCTION_NAMES = frozenset(
    (CREATION + " " + ELEMENTWISE + " " + REDUCTIONS + " " + SORTING_AND_SETS + " " + SHAPING).split()
)
ALLOWED_NAMES = FUNCTION_NAMES | frozenset(CONSTANTS_AND_TYPES.split())

# Left out: `empty` (uninitialised heap memory), `dot` and `matmul` (BLAS threads), and the aliases of a callable the
# pool updates (`amax` for `max`, `around` for `round`, `cumulative_sum` for `cumsum`), so that replacing the callable
# cannot be undone by reaching it under its other name.

# Attribute and import names refused when numpy is enabled. They name routes that hang off arrays and modules
# rather than off a facade: `array.tofile(...)`, `array.ctypes`, `numpy.lib.format.open_memmap(...)`.
BLOCKED_ATTRIBUTES = frozenset(
    {
        "DataSource",
        "as_strided",
        "ctypes",
        "ctypeslib",
        "dump",
        "dumps",
        "f2py",
        "fromfile",
        "fromregex",
        "frombuffer",
        "genfromtxt",
        "lib",
        "load",
        "loadtxt",
        "memmap",
        "npyio",
        "save",
        "savetxt",
        "savez",
        "savez_compressed",
        "show_config",
        "stride_tricks",
        "testing",
        "tofile",
    }
)

# NumPy reads raw memory from any object whose class carries `__array_interface__` or `__array_struct__`. The screen
# refuses every string that holds this prefix (such a class is built from a string key), every route that can attach
# an attribute by a computed name, and the modules whose constructors take one.
PROTOCOL_PREFIX = "__array"
DYNAMIC_ATTRIBUTE_MODULES = frozenset({"abc", "dataclasses", "enum"})
DYNAMIC_ATTRIBUTE_NAMES = frozenset({"type"})

# NumPy sizes thread pools from these at import. Threads cannot be created under the process limit the child runs
# with on POSIX, so they are pinned to one before NumPy is imported.
THREAD_ENVIRONMENT = {
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
}

_MATRIX = [[3, 1, 2], [9, 8, 7]]
_VECTOR = [3, 1, 2, 5, 4]
# One tiny call per allow-listed function, run before the audit hook arms so every lazy import NumPy makes on first
# use has happened by then (`percentile` imports on its first call), and exercised under the hook by the tests.
WARM_UP_CALLS = {
    "array": ([1, 2],),
    "asarray": ([1, 2],),
    "zeros": (3,),
    "ones": (3,),
    "full": (3, 2),
    "zeros_like": (_VECTOR,),
    "ones_like": (_VECTOR,),
    "full_like": (_VECTOR, 7),
    "arange": (5,),
    "linspace": (0, 1, 5),
    "logspace": (0, 2, 3),
    "eye": (2,),
    "identity": (2,),
    "tri": (3,),
    "tril": (_MATRIX,),
    "triu": (_MATRIX,),
    "diag": (_VECTOR,),
    "meshgrid": ([1, 2], [3, 4]),
    "indices": ((2, 2),),
    "copy": (_VECTOR,),
    "add": (_VECTOR, 1),
    "subtract": (_VECTOR, 1),
    "multiply": (_VECTOR, 2),
    "divide": (_VECTOR, 2),
    "floor_divide": (_VECTOR, 2),
    "mod": (_VECTOR, 2),
    "fmod": (_VECTOR, 2),
    "power": (_VECTOR, 2),
    "negative": (_VECTOR,),
    "absolute": ([-1, 2],),
    "sign": ([-1, 2],),
    "sqrt": ([4.0, 9.0],),
    "cbrt": ([8.0, 27.0],),
    "square": (_VECTOR,),
    "exp": ([0.0, 1.0],),
    "expm1": ([0.0, 1.0],),
    "exp2": ([0.0, 3.0],),
    "log": ([1.0, 2.0],),
    "log2": ([1.0, 2.0],),
    "log10": ([1.0, 10.0],),
    "log1p": ([0.0, 1.0],),
    "sin": ([0.0, 1.0],),
    "cos": ([0.0, 1.0],),
    "tan": ([0.0, 1.0],),
    "arcsin": ([0.0, 1.0],),
    "arccos": ([0.0, 1.0],),
    "arctan": ([0.0, 1.0],),
    "arctan2": ([1.0], [1.0]),
    "hypot": ([3.0], [4.0]),
    "sinh": ([0.0, 1.0],),
    "cosh": ([0.0, 1.0],),
    "tanh": ([0.0, 1.0],),
    "deg2rad": ([90.0],),
    "rad2deg": ([1.0],),
    "reciprocal": ([2.0, 4.0],),
    "maximum": (_VECTOR, 3),
    "minimum": (_VECTOR, 3),
    "fmax": (_VECTOR, 3),
    "fmin": (_VECTOR, 3),
    "floor": ([1.5, -1.5],),
    "ceil": ([1.5, -1.5],),
    "trunc": ([1.5, -1.5],),
    "rint": ([1.5, 2.5],),
    "round": ([1.25, 2.5], 1),
    "fix": ([1.5, -1.5],),
    "clip": (_VECTOR, 2, 4),
    "isnan": ([1.0, float("nan")],),
    "isinf": ([1.0, float("inf")],),
    "isfinite": ([1.0, float("inf")],),
    "copysign": ([1.0, 2.0], [-1.0, 1.0]),
    "gcd": ([12, 18], [8, 27]),
    "lcm": ([4, 6], [6, 8]),
    "nan_to_num": ([1.0, float("nan")],),
    "isclose": ([1.0, 2.0], [1.0, 2.5]),
    "allclose": ([1.0, 2.0], [1.0, 2.0]),
    "array_equal": (_VECTOR, _VECTOR),
    "equal": (_VECTOR, 3),
    "not_equal": (_VECTOR, 3),
    "less": (_VECTOR, 3),
    "less_equal": (_VECTOR, 3),
    "greater": (_VECTOR, 3),
    "greater_equal": (_VECTOR, 3),
    "logical_and": ([True, False], [True, True]),
    "logical_or": ([True, False], [False, False]),
    "logical_not": ([True, False],),
    "logical_xor": ([True, False], [True, True]),
    "bitwise_and": (_VECTOR, 3),
    "bitwise_or": (_VECTOR, 3),
    "bitwise_xor": (_VECTOR, 3),
    "invert": (_VECTOR,),
    "left_shift": (_VECTOR, 1),
    "right_shift": (_VECTOR, 1),
    "heaviside": ([-1.0, 0.0, 1.0], 0.5),
    "logaddexp": ([1.0], [2.0]),
    "sum": (_MATRIX, 0),
    "prod": (_MATRIX, 1),
    "mean": (_MATRIX, 1),
    "median": (_MATRIX, 1),
    "average": (_MATRIX, 1),
    "std": (_MATRIX, 1),
    "var": (_MATRIX, 1),
    "min": (_MATRIX, 1),
    "max": (_MATRIX, 1),
    "ptp": (_MATRIX, 1),
    "argmin": (_MATRIX, 1),
    "argmax": (_MATRIX, 1),
    "all": (_MATRIX, 1),
    "any": (_MATRIX, 1),
    "count_nonzero": (_MATRIX, 1),
    "nansum": (_MATRIX, 1),
    "nanmean": (_MATRIX, 1),
    "nanmax": (_MATRIX, 1),
    "nanmin": (_MATRIX, 1),
    "nanmedian": (_MATRIX, 1),
    "nanprod": (_MATRIX, 1),
    "cumsum": (_MATRIX, 1),
    "cumprod": (_MATRIX, 1),
    "nancumsum": (_MATRIX, 1),
    "nancumprod": (_MATRIX, 1),
    "diff": (_MATRIX, 1, 1),
    "ediff1d": (_VECTOR,),
    "trapezoid": (_VECTOR,),
    "percentile": (_VECTOR, 30),
    "quantile": (_VECTOR, 0.3),
    "nanpercentile": (_VECTOR, 30),
    "bincount": ([0, 1, 1, 3],),
    "histogram": (_VECTOR, 3),
    "histogram_bin_edges": (_VECTOR, 3),
    "digitize": (_VECTOR, [2, 4]),
    "searchsorted": ([1, 2, 4], 3),
    "interp": ([1.5], [1, 2], [10, 20]),
    "convolve": ([1, 2, 3], [0, 1]),
    "correlate": ([1, 2, 3], [0, 1]),
    "polyval": ([1, 0], [1, 2]),
    "outer": ([1, 2], [3, 4]),
    "inner": ([1, 2], [3, 4]),
    "cross": ([1, 0, 0], [0, 1, 0]),
    "trace": (_MATRIX,),
    "sort": (_MATRIX, 1),
    "argsort": (_MATRIX, 1),
    "partition": (_VECTOR, 2),
    "argpartition": (_VECTOR, 2),
    "lexsort": ([[3, 1, 2], [1, 1, 0]],),
    "unique": (_VECTOR,),
    "flatnonzero": (_VECTOR,),
    "nonzero": (_VECTOR,),
    "where": ([True, False], [1, 2], [3, 4]),
    "argwhere": (_VECTOR,),
    "extract": ([True, False, True, False, True], _VECTOR),
    "take": (_VECTOR, [0, 2]),
    "compress": ([True, False], _MATRIX, 0),
    "select": ([[True, False]], [[1, 2]], 0),
    "choose": ([0, 1], [[1, 2], [3, 4]]),
    "intersect1d": (_VECTOR, [1, 2, 9]),
    "union1d": (_VECTOR, [1, 2, 9]),
    "setdiff1d": (_VECTOR, [1, 2, 9]),
    "setxor1d": (_VECTOR, [1, 2, 9]),
    "isin": (_VECTOR, [1, 2, 9]),
    "concatenate": ([_VECTOR, _VECTOR],),
    "stack": ([_VECTOR, _VECTOR], 1),
    "vstack": ([_VECTOR, _VECTOR],),
    "hstack": ([_VECTOR, _VECTOR],),
    "dstack": ([_VECTOR, _VECTOR],),
    "column_stack": ([_VECTOR, _VECTOR],),
    "array_split": ([1, 2, 3, 4, 5], 2),
    "reshape": (_VECTOR[:4], (2, 2)),
    "ravel": (_MATRIX,),
    "transpose": (_MATRIX,),
    "swapaxes": (_MATRIX, 0, 1),
    "moveaxis": (_MATRIX, 0, 1),
    "expand_dims": (_VECTOR, 0),
    "squeeze": ([[1, 2]],),
    "flip": (_MATRIX, 1),
    "fliplr": (_MATRIX,),
    "flipud": (_MATRIX,),
    "roll": (_VECTOR, 1),
    "rot90": (_MATRIX,),
    "pad": (_VECTOR, 1),
    "broadcast_to": ([1, 2], (2, 2)),
    "atleast_1d": (3,),
    "atleast_2d": (_VECTOR,),
    "append": (_VECTOR, [9]),
    "insert": (_VECTOR, 1, 9),
    "delete": (_VECTOR, 1),
    "resize": (_VECTOR, (2, 2)),
    "trim_zeros": ([0, 1, 2, 0],),
    "tile": (_VECTOR, 2),
    "repeat": (_VECTOR, 2),
}


def warm_up(module) -> None:
    """Run every warm-up call against `module`; the caller arms the audit hook only after this returns."""
    for name, args in WARM_UP_CALLS.items():
        getattr(module, name)(*args)
