import pytest

from docs_over_priors.harness.screening import MAX_SOURCE_CHARS, find_violations

CLEAN = """
import lib_api
from collections import Counter


class Box:
    def __init__(self, value):
        self.value = value


def solve(items):
    if __name__ == "__main__":
        pass
    return lib_api.top_n(2, sorted(items))
"""


def test_clean_solution_has_no_violations():
    assert find_violations(CLEAN) == []


@pytest.mark.parametrize(
    "source",
    [
        "import os",
        "import os.path",
        "from os import system",
        "import sys",
        "import subprocess",
        "import socket",
        "import shutil",
        "import pathlib",
        "import ctypes",
        "import importlib",
        "import builtins",
        "from . import sibling",
        "open('x', 'w')",
        "exec('1')",
        "eval('1')",
        "compile('1', 'f', 'eval')",
        "__import__('os')",
        "f = open",
        "getattr(x, 'y')",
        "x.__class__",
        "x.__subclasses__()",
        "(1).__class__.__mro__",
        "lib_api._original_nlargest",
        "from lib_api import _original_nlargest",
        "import operator\noperator.attrgetter('a.b')",
        "from operator import methodcaller",
        "__builtins__",
        "globals()",
        "import contextlib",
        "from contextlib import redirect_stdout",
        "import typing\ntyping.sys",
        "x.modules['__main__']",
        "x.os.write(1, b'')",
        "handle.write('x')",
        "x.builtins",
        "x.open",
        "error.__traceback__.tb_frame",
        "f.__globals__",
        "x.__dict__",
        "match f:\n    case object(__globals__=g):\n        pass",
        "match f:\n    case object(modules=m):\n        pass",
        "match f:\n    case object(f_back=b):\n        pass",
        "match f:\n    case object(_private=p):\n        pass",
        "match f:\n    case [object(__class__=c)]:\n        pass",
        "match f:\n    case Reader(g):\n        pass",
        "match f:\n    case int(x) | Reader(x):\n        pass",
        "match f:\n    case _ as __import__:\n        pass",
        "match f:\n    case [first, *exec]:\n        pass",
        "match f:\n    case {'a': a, **vars}:\n        pass",
    ],
)
def test_forbidden_constructs_are_reported(source):
    assert find_violations(source)


MATCHING = """
def solve(shape):
    match shape:
        case Point(x=0, y=height) | Point(x=height, y=0):
            return height
        case int() | float():
            return shape
        case [first, *rest] if rest:
            return first
        case {"size": size, **others}:
            return size, others
    return None
"""


def test_structural_pattern_matching_without_banned_names_is_allowed():
    assert find_violations(MATCHING) == []


def test_syntax_errors_propagate():
    with pytest.raises(SyntaxError):
        find_violations("def solve(:\n")


def test_oversized_source_is_refused():
    with pytest.raises(ValueError):
        find_violations("x = 1\n" * MAX_SOURCE_CHARS)


def test_long_flat_expression_is_analyzed():
    source = "x = " + " + ".join(["1"] * 500)
    assert find_violations(source) == []


@pytest.mark.parametrize("error", [RecursionError, MemoryError])
def test_parser_exhaustion_is_refused_as_value_error(monkeypatch, error):
    # The depth at which ast.parse gives up differs between Python builds (3.12.3 on Linux parses 3000 chained
    # terms that 3.12.10 on Windows refuses), so the mapping itself is tested rather than a platform limit.
    def exhausted(source):
        raise error

    monkeypatch.setattr("docs_over_priors.harness.screening.ast.parse", exhausted)
    with pytest.raises(ValueError, match="nested too deeply"):
        find_violations("x = 1")


def test_deeply_chained_source_is_refused_or_analyzed_never_crashes():
    result = None
    try:
        result = find_violations("x = " + " + ".join(["1"] * 3000))
    except ValueError:
        return
    assert result == []
