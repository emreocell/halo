"""numpy is opt-in: nothing imports it unless the item's suite asks, and the screen refuses its file and memory routes.

These tests need no numpy installation; the ones that run candidate code are in `test_numpy_sandbox`.
"""

import pytest

from docs_over_priors.harness import sandbox
from docs_over_priors.harness.expectations import Case, Suite, suite_from_data, suite_to_data
from docs_over_priors.harness.numpy_surface import (
    ALLOWED_NAMES,
    ARRAY_INTERFACE_NAMES,
    BLOCKED_ATTRIBUTES,
    FUNCTION_NAMES,
    WARM_UP_CALLS,
)
from docs_over_priors.harness.sandbox import run_in_sandbox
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


@pytest.mark.parametrize("name", ARRAY_INTERFACE_NAMES)
def test_array_interface_names_are_refused_as_names_attributes_and_strings(name):
    assert violations(f"class Pointer:\n    {name} = {{}}\n")
    assert violations(f"def solve(a):\n    return a.{name}\n")
    assert violations(f"Pointer = type('Pointer', (), {{'{name}': {{}}}})\n")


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
    assert sorted(OPT_IN_IMPORTS) == ["numpy"]


def test_an_item_that_needs_numpy_fails_loudly_where_numpy_is_missing(monkeypatch):
    monkeypatch.setattr(sandbox.importlib.util, "find_spec", lambda name: None)
    sandbox.numpy_directory.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="numpy is not installed"):
            run_in_sandbox("def solve():\n    return 1\n", "", [[]], imports=("numpy",))
    finally:
        sandbox.numpy_directory.cache_clear()
