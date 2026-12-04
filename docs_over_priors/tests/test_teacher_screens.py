"""Opt-in screens of the teacher-answer gate: the version-sniff screen and explicit-argument acceptance.

No container, network or teacher answer runs: the screens read code as syntax, and `teach` gets a fake runner.
"""

import json

import pytest

from docs_over_priors.data_pipeline.jsonl import read_jsonl, write_jsonl
from docs_over_priors.realchange import mass_cli
from docs_over_priors.realchange.explicit_default import (
    NewDefault,
    find_documented_default,
    find_explicit_default,
    find_item_explicit_default,
)
from docs_over_priors.realchange.mass_rows import EXPLICIT_ARG, FAIL_OLD, answer_gate, parse_answer
from docs_over_priors.realchange.version_sniff import (
    FEATURE_PROBE,
    GUARDED_USE,
    VERSION_READ,
    screened_out,
    version_sniffs,
)
from docs_over_priors.tests.test_rationale import KEY
from docs_over_priors.tests.test_realchange_mass import record, verdict

LOADTXT_TEXT = (
    "``loadtxt`` and ``genfromtxt`` default encoding changed\n"
    "``loadtxt`` and ``genfromtxt`` now both default to ``encoding=None``\n"
    "which may mainly modify how ``converters`` work."
)
LOADTXT_DOC = "Starting in NumPy 2.0.0, `numpy.loadtxt` and `numpy.genfromtxt` default to `encoding=None`."


def found(code, names=("lcm",)):
    return [(sniff.line, sniff.kind, sniff.what) for sniff in version_sniffs(code, names)]


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("import sys as s\nif s.version_info < (3, 9):\n    raise RuntimeError", [(2, "reads sys.version_info")]),
        ("from sys import version_info as v\nok = v >= (3, 9)", [(1, "imports sys.version_info"),
                                                                  (2, "reads sys.version_info")]),
        ("import sys\nold = sys.hexversion < 0x3090000", [(2, "reads sys.hexversion")]),
        ("import numpy as np\nmajor = int(np.__version__.split('.')[0])", [(2, "reads numpy.__version__")]),
        ("import numpy as np\nnew = np.lib.NumpyVersion(np.version.version) >= '2.0.0'",
         [(2, "reads numpy.lib.NumpyVersion"), (2, "reads numpy.version")]),
        ("from importlib import metadata\nv = metadata.version('numpy')", [(2, "reads importlib.metadata.version")]),
        ("from packaging.version import Version as V\nok = V('2')", [(1, "imports packaging.version"),
                                                                     (2, "reads packaging.version")]),
        ("import platform\nv = platform.python_version_tuple()", [(2, "reads platform.python_version_tuple")]),
        ("import pkg_resources\nd = pkg_resources.get_distribution('numpy')",
         [(2, "reads pkg_resources.get_distribution")]),
        ("import numpy\nv = getattr(numpy, '__version__', '0')", [(2, "getattr(..., '__version__')")]),
    ],
)  # fmt: skip
def test_explicit_version_reads_are_strong_through_any_import_alias(code, expected):
    sniffs = version_sniffs(code, ("lcm",))
    assert [(sniff.line, sniff.what) for sniff in sniffs] == expected
    assert all(sniff.kind == VERSION_READ for sniff in sniffs)


def test_feature_probes_count_only_when_they_name_the_changed_api():
    code = (
        "import inspect\nimport numpy as np\n"
        "a = hasattr(np, 'asscalar')\n"
        "b = getattr(np, 'asscalar', None)\n"
        "c = getattr(np, 'asscalar')\n"
        "d = hasattr(np, 'other')\n"
        "e = hasattr(f, '__asscalar__')\n"
        "g = inspect.signature(np.asscalar)\n"
        "h = inspect.signature(np.other)\n"
    )
    assert found(code, ("asscalar",)) == [
        (3, FEATURE_PROBE, "hasattr(..., 'asscalar')"),
        (4, FEATURE_PROBE, "getattr(..., 'asscalar')"),
        (8, FEATURE_PROBE, "inspect.signature(numpy.asscalar)"),
    ]
    assert found(code, ()) == []


@pytest.mark.parametrize(
    ("handler", "caught"),
    [("except TypeError:", "TypeError"), ("except (OSError, builtins.Exception):", "Exception"),
     ("except:", "bare"), ("except ImportError as error:", "ImportError"), ("except KeyError:", None)],
)  # fmt: skip
def test_a_use_of_the_changed_api_inside_a_probing_try_is_a_guarded_use(handler, caught):
    code = f"import math\ndef f(xs):\n    try:\n        return math.lcm(*xs)\n    {handler}\n        return 0\n"
    expected = [] if caught is None else [(3, GUARDED_USE, f"try/except {caught} around lcm")]
    assert found(code) == expected
    unrelated = f"def f(xs):\n    try:\n        return max(xs)\n    {handler}\n        return 0\n"
    assert found(unrelated) == []


def test_clean_or_unparsable_code_has_no_finding_and_levels_drop_their_kind_and_stronger():
    assert found("import math\ndef f(xs):\n    return math.lcm(*xs)\n") == []
    assert found("def f(:\n") == []
    probe = version_sniffs("import math\nok = hasattr(math, 'lcm')\n", ("lcm",))
    read = version_sniffs("import sys\nok = sys.version_info\n", ("lcm",))
    assert not screened_out(probe, VERSION_READ)
    assert screened_out(probe, FEATURE_PROBE) and screened_out(probe, GUARDED_USE)
    assert screened_out(read, VERSION_READ)
    assert not screened_out([], GUARDED_USE)


@pytest.mark.parametrize(
    ("prose", "expected"),
    [
        (f"{LOADTXT_TEXT}\n{LOADTXT_DOC}", NewDefault("encoding", "None")),
        ("Default value of ``dtype`` in :func:`get_dummies` is changed to ``bool`` from ``uint8``",
         NewDefault("dtype", "bool")),
        ("The default of ``axis`` changed from ``0`` to ``1``.", NewDefault("axis", "1")),
        ("`lstsq` now defaults `rcond` to machine precision times max(M, N).", None),
        ("`f` now defaults to ``axis=0``; `g` now defaults to ``axis=1``.", None),
        ("`f` now defaults to ``mode=fast mode``.", None),
        ("``add_prefix`` supports an ``axis`` argument.", None),
    ],
)  # fmt: skip
def test_the_new_default_comes_from_the_prose_only_when_it_is_unambiguous(prose, expected):
    assert find_documented_default(prose) == expected


def test_an_explicit_argument_counts_only_at_the_new_default_on_every_call():
    encoding = NewDefault("encoding", "None")
    call = "import numpy as np\ndef f(s):\n    return np.loadtxt(s, {kw})\n"
    assert find_explicit_default(call.format(kw="encoding=None"), ("loadtxt",), encoding) == (
        "line 3: loadtxt(encoding=None)"
    )
    assert find_explicit_default(call.format(kw="encoding='bytes'"), ("loadtxt",), encoding) is None
    assert find_explicit_default(call.format(kw="ndmin=1"), ("loadtxt",), encoding) is None
    assert find_explicit_default("def f(s):\n    return s.split()\n", ("loadtxt",), encoding) is None
    twice = "import numpy as np\ndef f(s):\n    np.loadtxt(s, encoding=None)\n    return np.loadtxt(s)\n"
    assert find_explicit_default(twice, ("loadtxt",), encoding) is None
    dtype = NewDefault("dtype", "bool")
    dummies = "import pandas as pd\ndef f(v):\n    return pd.get_dummies(v, dtype={})\n"
    assert find_explicit_default(dummies.format("bool"), ("get_dummies",), dtype) is not None
    assert find_explicit_default(dummies.format("'bool'"), ("get_dummies",), dtype) is None
    assert find_explicit_default(dummies.format("1"), ("get_dummies",), NewDefault("dtype", "True")) is None


def loadtxt_item(identifier="i1", candidate="c1", change_type="default_change"):
    return record(
        identifier,
        candidate,
        function="numpy.loadtxt",
        api="numpy.loadtxt",
        change_type=change_type,
        text=LOADTXT_TEXT,
        doc=LOADTXT_DOC,
    )


EXPLICIT = "import numpy as np\n\ndef period_of(cycles):\n    return np.loadtxt(cycles, encoding=None)\n"
IMPLICIT = "import numpy as np\n\ndef period_of(cycles):\n    return np.loadtxt(cycles)\n"


def test_the_gate_keeps_fail_old_first_and_explicit_arguments_only_on_request():
    item = loadtxt_item()
    explicit = parse_answer("glm", "i1", 0, f"```python\n{EXPLICIT}```")
    both = (verdict(True), verdict(True))
    assert answer_gate(explicit, item, *both, accept_explicit_default=False) is None
    assert answer_gate(explicit, item, *both, accept_explicit_default=True) == EXPLICIT_ARG
    assert answer_gate(explicit, item, verdict(True), None, accept_explicit_default=True) == EXPLICIT_ARG
    assert (
        answer_gate(explicit, item, verdict(False, "AssertionError"), verdict(True), accept_explicit_default=True)
        is None
    )
    fails_old = (verdict(True), verdict(False, "AssertionError"))
    assert answer_gate(explicit, item, *fails_old, accept_explicit_default=True) == FAIL_OLD
    other = loadtxt_item(change_type="semantics")
    assert find_item_explicit_default(EXPLICIT, other) is None
    assert answer_gate(explicit, other, *both, accept_explicit_default=True) is None


def test_teach_labels_explicit_argument_rows_and_screens_version_sniffs_only_on_request(tmp_path, monkeypatch):
    out = tmp_path / "out"
    write_jsonl(out / "items.jsonl", [loadtxt_item()])
    monkeypatch.setenv("BASETEN_API_KEY", KEY)
    probe = "import numpy as np\n\ndef period_of(cycles):\n    assert hasattr(np, 'loadtxt')\n    return 1\n"
    # --skip-mistral gives GLM-5.3 four samples. 0 states the NEW default explicitly (passes OLD too), 1 relies on the default (fails OLD), 2 fails OLD
    # only through a feature probe, 3 fails NEW.
    bodies = [EXPLICIT, IMPLICIT, probe, "def period_of(cycles):\n    return 0\n"]

    def fake_query(teacher, prompts, journal, *, samples, **options):
        rows = [
            {"id": "i1", "sample": sample, "error": "", "cost": 0.01, "text": f"```python\n{bodies[sample]}```"}
            for sample in range(samples)
        ]
        with journal.open("a", encoding="utf-8") as stream:
            stream.writelines(json.dumps(row) + "\n" for row in rows)
        return {"budget_stop": False}

    def fake_run(runtime, code, tests):
        if code == bodies[3]:
            return verdict(False, "AssertionError")
        return verdict(runtime == "py39" or code == EXPLICIT, None if runtime == "py39" else "AssertionError")

    monkeypatch.setattr(mass_cli, "query_teacher", fake_query)
    monkeypatch.setattr(mass_cli, "load_runner", lambda kit: fake_run)
    (tmp_path / "requests").mkdir()
    teach = ["teach", "--work", str(tmp_path), "--out", str(out), "--verify-kit", str(tmp_path), "--skip-mistral"]

    def kept(*flags):
        mass_cli.main([*teach, *flags])
        rows = read_jsonl(out / "teacher_rows.jsonl")
        summary = json.loads((tmp_path / "teacher_summary.json").read_text(encoding="utf-8"))
        return [(row["meta"]["sample"], row["meta"].get("gate")) for row in rows], summary["zai-org/GLM-5.3"]

    rows, summary = kept()
    assert rows == [(1, None), (2, None)]
    assert "explicit_arg_rows" not in summary and "version_sniff_dropped" not in summary
    default_bytes = (out / "teacher_rows.jsonl").read_bytes()
    assert not (tmp_path / "version_sniffs.json").exists()
    rows, summary = kept("--accept-explicit-default")
    assert rows == [(0, EXPLICIT_ARG), (1, FAIL_OLD)] and summary["explicit_arg_rows"] == 1
    rows, summary = kept("--screen-version-sniff", VERSION_READ)
    assert rows == [(1, None), (2, None)] and summary["version_sniff_dropped"] == 0
    rows, summary = kept("--screen-version-sniff", FEATURE_PROBE)
    assert rows == [(1, None)] and summary["version_sniff_dropped"] == 1
    sniffs = json.loads((tmp_path / "version_sniffs.json").read_text(encoding="utf-8"))
    assert [(row["sample"], row["gate"], row["dropped"]) for row in sniffs["answers"]] == [(2, FAIL_OLD, True)]
    assert sniffs["answers"][0]["reasons"] == ["feature_probe line 4: hasattr(..., 'loadtxt')"]
    kept()
    assert (out / "teacher_rows.jsonl").read_bytes() == default_bytes
