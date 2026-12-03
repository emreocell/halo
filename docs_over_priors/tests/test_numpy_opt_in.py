"""numpy is opt-in: nothing imports it unless the item's suite asks, and the screen refuses its file and memory routes.

These tests need no numpy installation; the ones that run candidate code are in `test_numpy_sandbox`.
"""

import pytest

from docs_over_priors.harness import sandbox
from docs_over_priors.harness.expectations import Case, Suite, suite_from_data, suite_to_data
from docs_over_priors.harness.numpy_surface import (
    ALLOWED_NAMES,
    BLOCKED_ATTRIBUTES,
    CONTAINER_MARKER,
    FUNCTION_NAMES,
    WARM_UP_CALLS,
)
from docs_over_priors.harness.sandbox import run_in_sandbox
from docs_over_priors.harness.scoring import score_code
from docs_over_priors.harness.screening import ALLOWED_IMPORTS, OPT_IN_IMPORTS, find_violations

NUMPY_IMPORTS = ALLOWED_IMPORTS | {"numpy"}
CASES = (Case(([1, 2],), [1, 3]),)


def violations(source: str, allowed: frozenset[str] = NUMPY_IMPORTS) -> list[str]:
    return find_violations(source, allowed)


def test_numpy_is_refused_unless_the_item_opts_in():
    source = "import numpy as np\n\n\ndef solve(a):\n    return np.cumsum(a).tolist()\n"
    assert find_violations(source)
    assert not violations(source)


def test_benign_numpy_code_passes_the_screen():
    source = (
        "import numpy as np\nfrom numpy import array, cumsum\n\n\n"
        "def solve(a):\n    return np.cumsum(array(a)).tolist() + cumsum(a).tolist() + [np.pi, np.int64(3).item()]\n"
    )
    assert not violations(source)


@pytest.mark.parametrize("attribute", sorted(BLOCKED_ATTRIBUTES))
def test_blocked_attribute_is_refused_on_any_object(attribute):
    found = violations(f"import numpy as np\n\n\ndef solve(a):\n    return np.array(a).{attribute}\n")
    assert any(f"'{attribute}'" in violation for violation in found)


@pytest.mark.parametrize("name", sorted(BLOCKED_ATTRIBUTES | {"linalg", "random", "fft", "char", "empty", "*"}))
def test_only_allow_listed_names_import_from_numpy(name):
    assert bool(violations(f"from numpy import {name}\n")) == (name not in ALLOWED_NAMES)


@pytest.mark.parametrize(
    "source",
    [
        "import numpy.lib\n",
        "import numpy.linalg as linalg\n",
        "from numpy.lib import format\n",
        "from numpy.lib.stride_tricks import as_strided\n",
        "from numpy.ctypeslib import load_library\n",
    ],
)
def test_submodules_of_numpy_are_refused(source):
    assert violations(source)


@pytest.mark.parametrize("name", ["__array_interface__", "__array_struct__", "__array__", "__array_ufunc__"])
def test_array_protocol_names_are_refused_as_names_attributes_and_strings(name):
    assert violations(f"def solve(a):\n    return a.{name}\n")
    assert violations(f"def solve(a):\n    {name} = 1\n")
    assert violations(f"def solve(a):\n    return {{'{name}': 1}}\n")


DYNAMIC_ROUTES = {
    "type with three arguments": "def solve(a):\n    return type('X', (), {})\n",
    "the name type": "def solve(a):\n    kind = type\n    return kind(a)\n",
    "metaclass through type of a value": "def solve(a):\n    return type(int)('X', (), {})\n",
    "class statement": "class Probe:\n    value = 1\n\n\ndef solve(a):\n    return Probe.value\n",
    "class with a base": "class Probe(dict):\n    pass\n",
    "import abc": "import abc\n",
    "from abc import ABCMeta": "from abc import ABCMeta\n",
    "import dataclasses": "import dataclasses\n",
    "from dataclasses import make_dataclass": "from dataclasses import make_dataclass\n",
    "import enum": "import enum\n",
    "from enum import Enum": "from enum import Enum\n",
    "setattr": "def solve(a):\n    setattr(a, 'x', 1)\n",
    "getattr": "def solve(a):\n    return getattr(a, 'x')\n",
    "delattr": "def solve(a):\n    delattr(a, 'x')\n",
    "vars": "def solve(a):\n    return vars(a)\n",
    "__dict__": "def solve(a):\n    return a.__dict__\n",
}
# Routes the default screen never refused: it keeps its behaviour for them.
ALLOWED_WITHOUT_NUMPY = {
    "type with three arguments",
    "the name type",
    "metaclass through type of a value",
    "class statement",
    "class with a base",
    "import abc",
    "from abc import ABCMeta",
    "import dataclasses",
    "from dataclasses import make_dataclass",
    "import enum",
    "from enum import Enum",
}


@pytest.mark.parametrize("route", sorted(DYNAMIC_ROUTES))
def test_dynamic_attribute_routes_are_refused_for_numpy_items(route):
    assert violations(DYNAMIC_ROUTES[route])


@pytest.mark.parametrize("route", sorted(DYNAMIC_ROUTES))
def test_stdlib_items_keep_the_screen_they_had(route):
    assert bool(find_violations(DYNAMIC_ROUTES[route])) == (route not in ALLOWED_WITHOUT_NUMPY)


def test_the_numpy_rules_leave_the_default_screen_alone():
    # Without the opt-in the string and attribute names stay ordinary text, as they were.
    assert not find_violations("def solve(a):\n    return 'save the load'\n")
    assert not find_violations("def solve(text):\n    return text.encode().decode()\n")


def test_every_function_name_has_a_warm_up_call_and_nothing_else_does():
    assert set(WARM_UP_CALLS) == FUNCTION_NAMES
    assert not FUNCTION_NAMES & BLOCKED_ATTRIBUTES


def test_a_suite_lists_its_opt_in_imports_and_leaves_the_key_out_otherwise():
    plain = suite_to_data(Suite(CASES))
    assert "imports" not in plain
    data = suite_to_data(Suite(CASES, imports=("numpy",)))
    assert data["imports"] == ["numpy"]
    assert suite_from_data(data).imports == ("numpy",)
    assert suite_from_data(plain).imports == ()


@pytest.mark.parametrize("imports", [["os"], ["numpy", "ctypes"], "numpy", [["numpy"]]])
def test_a_suite_cannot_open_any_other_module(imports):
    data = {**suite_to_data(Suite(CASES)), "imports": imports}
    with pytest.raises(ValueError, match="not opt-in modules"):
        suite_from_data(data)


def test_the_sandbox_refuses_unknown_opt_in_modules():
    with pytest.raises(ValueError, match="not opt-in modules"):
        run_in_sandbox("def solve():\n    return 1\n", "", [[]], imports=("os",))
    assert sorted(OPT_IN_IMPORTS) == ["numpy", "pandas"]


def test_an_item_that_needs_numpy_fails_loudly_where_numpy_is_missing(monkeypatch):
    monkeypatch.setenv(CONTAINER_MARKER, "1")
    monkeypatch.setattr(sandbox.importlib.util, "find_spec", lambda name: None)
    sandbox.numpy_directory.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="numpy is not installed"):
            run_in_sandbox("def solve():\n    return 1\n", "", [[]], imports=("numpy",))
    finally:
        sandbox.numpy_directory.cache_clear()


NUMPY_SUITE = suite_to_data(Suite((Case(([1, 2],), [1, 3]),), imports=("numpy",)))
STDLIB_SUITE = suite_to_data(Suite((Case(([1, 2],), [1, 3]),)))
STDLIB_CODE = "import itertools\n\n\ndef solve(a):\n    return list(itertools.accumulate(a))\n"
NUMPY_CODE = "import numpy as np\n\n\ndef solve(a):\n    return np.cumsum(a).tolist()\n"


def test_numpy_items_are_refused_outside_a_locked_container(monkeypatch):
    monkeypatch.delenv(CONTAINER_MARKER, raising=False)
    with pytest.raises(RuntimeError, match=f"{CONTAINER_MARKER}=1"):
        run_in_sandbox(NUMPY_CODE, "", [[[1, 2]]], imports=("numpy",))
    with pytest.raises(RuntimeError, match="locked sandbox container"):
        score_code(NUMPY_CODE, "", NUMPY_SUITE)
    monkeypatch.setenv(CONTAINER_MARKER, "0")
    with pytest.raises(RuntimeError, match=f"{CONTAINER_MARKER}=1"):
        score_code(NUMPY_CODE, "", NUMPY_SUITE)


def test_numpy_items_run_where_the_marker_says_so(monkeypatch):
    pytest.importorskip("numpy")
    monkeypatch.setenv(CONTAINER_MARKER, "1")
    assert score_code(NUMPY_CODE, "", NUMPY_SUITE).passed


@pytest.mark.parametrize("marker", [None, "1"])
def test_standard_library_items_ignore_the_marker(monkeypatch, marker):
    if marker is None:
        monkeypatch.delenv(CONTAINER_MARKER, raising=False)
    else:
        monkeypatch.setenv(CONTAINER_MARKER, marker)
    assert score_code(STDLIB_CODE, "", STDLIB_SUITE).passed
