"""Start the harness's sandbox runner on Python 3.6 to 3.8; standard library only.

The runner and its wire format annotate with `list[...]` and `frozenset[str]`, which these interpreters cannot evaluate,
so they are loaded from source with those annotations made plain. Before 3.8 there is no `sys.addaudithook`, so there
the audit hook that denies file, process and network events is a no-op; everything else (restricted builtins, import
guard, resource limits, result framing) is the runner's own. Under 3.6 and 3.7 the verification container (no network,
no mounted data) is the only isolation. A NumPy or pandas job is never sent here: their surfaces are stubs.
"""

import importlib
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
HARNESS = next(
    directory
    for directory in (HERE, os.path.join(HERE, os.pardir, "harness"))
    if os.path.exists(os.path.join(directory, "sandbox_runner.py"))
)
PLAIN_ANNOTATIONS = (
    ("-> tuple[tuple, tuple]:", ":"),
    ("names: frozenset[str])", "names)"),
    ("self.owners: dict[str, list[tuple[type, object]]] = {}", "self.owners = {}"),
)


def load(name, plain):
    """Import `name` from the harness directory, with the annotations of PLAIN_ANNOTATIONS replaced when `plain`."""
    path = os.path.join(HARNESS, name + ".py")
    with open(path, encoding="utf-8") as handle:
        source = handle.read()
    if plain:
        for old, new in PLAIN_ANNOTATIONS:
            source = source.replace(old, new)
    module = types.ModuleType(name)
    module.__file__ = path
    sys.modules[name] = module
    exec(compile(source, path, "exec"), module.__dict__)
    return module


for surface, package in (("numpy_surface", "numpy"), ("pandas_surface", "pandas")):
    stub = types.ModuleType(surface)
    stub.PACKAGE = package
    sys.modules[surface] = stub

if not hasattr(sys, "addaudithook"):
    sys.addaudithook = lambda hook: None

load("wire", True)
runner = load("sandbox_runner", True)


def import_if_present(name, package=None):
    """The runner preloads every allowed module; one an old release lacks (`dataclasses` on 3.6) is simply not there."""
    try:
        return importlib.import_module(name, package)
    except ImportError:
        return None


runner.importlib = types.SimpleNamespace(import_module=import_if_present)

if __name__ == "__main__":
    runner.main()
