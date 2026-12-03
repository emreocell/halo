"""Distractor changes: documented, implemented changes of an item's functions that its task never exercises.

Each change is true in the shim and leaves the documented call of the task as it was: a new keyword-only argument
whose default keeps the previous result, a changed default of a function the task does not call, or a deprecated
name with a new alias. Following a change is never wrong; passing a new argument at a non-default value to a call
the task makes changes its result.
"""

import copy
import dataclasses
import random
from dataclasses import dataclass
from numbers import Number

from docs_over_priors.catalog.default_flip import CHANGELOG_TEMPLATES as DEFAULT_CHANGELOGS
from docs_over_priors.catalog.mutation import ApiView
from docs_over_priors.catalog.plan import Plan
from docs_over_priors.catalog.shim import ShimEntry
from docs_over_priors.pool import Param, PoolFunction, pool_of

NEW_KEYWORD = "new_keyword"
DEFAULT_CHANGE = "default_change"
DEPRECATION = "deprecation"
SEQUENCE = "sequence"
TEXT = "text"
NUMBER = "number"
# Release-notes directive per kind of change.
HEADINGS = {
    NEW_KEYWORD: "Added in version",
    DEFAULT_CHANGE: "Changed in version",
    DEPRECATION: "Deprecated since version",
}
# A step whose mutation repackages the result would make a keyword's effect on it ill-defined.
RESHAPING_FAMILIES = frozenset({"return_shape"})


@dataclass(frozen=True)
class Keyword:
    """A keyword-only argument a change adds: `line` is the shim statement returning the value from `result`,
    `effect` says what a non-default value does, and `misapplied` is a value that changes the result."""

    param: Param
    line: str
    effect: str
    misapplied: str
    kinds: frozenset[str]


KEYWORDS = (
    Keyword(
        Param(
            "reverse",
            "True returns the items of the result in reverse order; False keeps the documented order",
            False,
            kw_only=True,
        ),
        "return result[::-1] if reverse else result",
        "with `reverse=True` the result comes back in reverse order",
        "True",
        frozenset({SEQUENCE}),
    ),
    Keyword(
        Param(
            "limit", "keep only the first `limit` items of the result, or None to keep all of them", None, kw_only=True
        ),
        "return result if limit is None else result[:limit]",
        "an integer `limit` keeps only the first `limit` items of the result",
        "0",
        frozenset({SEQUENCE, TEXT}),
    ),
    Keyword(
        Param("offset", "number added to the result", 0, kw_only=True),
        "return result + offset",
        "a non-zero `offset` is added to the result",
        "1",
        frozenset({NUMBER}),
    ),
)


@dataclass(frozen=True)
class DistractorChange:
    """One change; `used` says whether the task calls the function it changes.

    Texts are rendered for the name the function is documented under in the twin at hand, since the mutated
    twin may document a function under a new name.
    """

    kind: str
    function: PoolFunction
    used: bool
    release: str
    removal: str
    keyword: Keyword | None = None
    default: tuple[str, object, object] | None = None
    alias: str = ""
    template: str = ""

    @property
    def heading(self) -> str:
        return HEADINGS[self.kind]

    def doc_view(self, view: ApiView) -> ApiView:
        """The documented view: the shim's view plus the new keyword, if any."""
        view = self.shim_view(view)
        if self.keyword is not None:
            return ApiView(view.name, (*view.params, self.keyword.param))
        return view

    def shim_view(self, view: ApiView) -> ApiView:
        if self.default is None:
            return view
        name, _, new = self.default
        return ApiView(
            view.name, tuple(dataclasses.replace(p, default=new) if p.name == name else p for p in view.params)
        )

    def shim_entry(self, entry: ShimEntry) -> ShimEntry:
        keyword = self.keyword.param if self.keyword else None
        return dataclasses.replace(
            entry,
            view=self.shim_view(entry.view),
            keyword=keyword,
            keyword_line=self.keyword.line if self.keyword else "",
            alias=self.alias,
        )

    def changelog(self, name: str) -> str:
        if self.kind == NEW_KEYWORD:
            param = self.keyword.param
            return (
                f"`{name}` accepts a new keyword-only argument `{param.name}` (default `{param.default!r}`): "
                f"{self.keyword.effect}. Leaving it at its default keeps the previous result."
            )
        if self.kind == DEFAULT_CHANGE:
            param, old, new = self.default
            return self.template.format(name=name, param=param, old=repr(old), new=repr(new))
        return (
            f"`{name}` is deprecated in favor of `{self.alias}`, which takes the same arguments and returns the same "
            f"result; `{name}` keeps working until {self.removal}."
        )

    def note(self, name: str) -> str:
        if self.kind == NEW_KEYWORD:
            keyword = self.keyword.param.name
            return f"Added in version {self.release}: the keyword-only argument `{keyword}`; {self.keyword.effect}."
        if self.kind == DEFAULT_CHANGE:
            param, old, new = self.default
            return f"Changed in version {self.release}: `{param}` now defaults to `{new!r}` (it was `{old!r}`)."
        return (
            f"Deprecated since version {self.release}: use `{self.alias}`, an alias that takes the same arguments; "
            f"`{name}` will be removed in {self.removal}."
        )

    def describe(self) -> dict:
        detail = {"kind": self.kind, "function": self.function.name, "used": self.used}
        if self.keyword is not None:
            detail["keyword"] = self.keyword.param.name
        if self.default is not None:
            detail["param"] = self.default[0]
        if self.alias:
            detail["alias"] = self.alias
        return detail


def release_versions(version: str) -> tuple[str, str]:
    """The release a change lands in (`4.3` for `4.3.0`) and the major release that removes a deprecated name."""
    major, minor, _ = version.split(".")
    return f"{major}.{minor}", f"{int(major) + 1}.0"


def pick_distractor_changes(
    plan: Plan, neighbours: list[PoolFunction], count: int, version: str, rng: random.Random
) -> tuple[DistractorChange, ...]:
    """`count` changes, at most one per function, one on a function the task calls when any fits.

    Raises ValueError when fewer than `count` changes fit the item.
    """
    if count == 0:
        return ()
    release, removal = release_versions(version)
    taken = {candidate.name for candidate in pool_of(plan.steps[0].function)}
    taken |= {step.mutation.view.name for step in plan.steps}
    used = []
    for step in plan.steps:
        params = {param.name for param in step.mutation.view.params}
        reshaped = step.family.name in RESHAPING_FAMILIES
        # A function the update just renamed is not deprecated again in the same release.
        renamed = step.mutation.view.name != step.function.name
        used += _candidates(
            step.function, True, params, taken, (release, removal), rng, reshaped=reshaped, renamed=renamed
        )
    unused = [
        change for other in neighbours for change in _candidates(other, False, set(), taken, (release, removal), rng)
    ]
    rng.shuffle(used)
    rest = used[1:] + unused
    rng.shuffle(rest)
    picked: list[DistractorChange] = []
    for change in used[:1] + rest:
        clashes = any(
            other.function.name == change.function.name or (change.alias and other.alias == change.alias)
            for other in picked
        )
        if len(picked) < count and not clashes:
            picked.append(change)
    if len(picked) < count:
        raise ValueError(f"only {len(picked)} distractor changes fit this item, {count} requested")
    return tuple(picked)


def _candidates(
    function: PoolFunction,
    used: bool,
    params: set[str],
    taken: set[str],
    versions: tuple[str, str],
    rng: random.Random,
    *,
    reshaped: bool = False,
    renamed: bool = False,
) -> list[DistractorChange]:
    """Every change that fits `function`; `params` are the parameter names of its view in the item."""
    base = {"function": function, "used": used, "release": versions[0], "removal": versions[1]}
    changes = []
    aliases = [alias for alias in function.aliases if alias not in taken]
    if aliases and not renamed:
        changes.append(DistractorChange(DEPRECATION, alias=rng.choice(aliases), **base))
    kind = None if reshaped else _result_kind(function)
    names = params | {param.name for param in function.params}
    fitting = [keyword for keyword in KEYWORDS if kind in keyword.kinds and keyword.param.name not in names]
    if fitting:
        changes.append(DistractorChange(NEW_KEYWORD, keyword=rng.choice(fitting), **base))
    # A changed default of a function the task calls would change what the task computes.
    if function.default_params and not used:
        param = rng.choice(function.default_params)
        default = (param.name, param.default, param.flipped_default)
        template = rng.choice(DEFAULT_CHANGELOGS)
        changes.append(DistractorChange(DEFAULT_CHANGE, default=default, template=template, **base))
    return changes


def _result_kind(function: PoolFunction) -> str | None:
    """What the function returns on a sample input: a sequence, a text, a number, or None for anything else."""
    try:
        value = function.load()(*copy.deepcopy(function.case(random.Random(f"distractor-probe-{function.name}"))))
    except Exception:  # aqg: a sample outside the function's domain only means no keyword is offered
        return None
    if isinstance(value, str):
        return TEXT
    if isinstance(value, (list, tuple)) or getattr(value, "ndim", 0) >= 1:
        return SEQUENCE
    if isinstance(value, Number) and not isinstance(value, bool) and type(value).__name__ != "bool_":
        return NUMBER
    return None


def find_change(changes: tuple[DistractorChange, ...], function: PoolFunction) -> DistractorChange | None:
    return next((change for change in changes if change.function.name == function.name), None)
