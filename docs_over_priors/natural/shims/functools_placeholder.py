"""Python 3.14: the `functools.Placeholder` sentinel reserves positional slots in a `functools.partial` object."""


class _PlaceholderType:
    __slots__ = ()

    def __repr__(self):
        return "Placeholder"


Placeholder = _PlaceholderType()


class partial:
    """`functools.partial` as released in 3.14: placeholders in `args` are filled by the first call arguments."""

    __slots__ = ("func", "args", "keywords")

    def __init__(self, func, /, *args, **keywords):
        if not callable(func):
            raise TypeError("the first argument must be callable")
        if args and args[-1] is Placeholder:
            raise TypeError("trailing Placeholders are not allowed")
        if any(value is Placeholder for value in keywords.values()):
            raise TypeError("Placeholder cannot be passed as a keyword argument")
        if isinstance(func, partial):
            filled = func._bind(args, len(args))
            args, keywords, func = filled, {**func.keywords, **keywords}, func.func
        self.func, self.args, self.keywords = func, tuple(args), keywords

    def __call__(self, /, *args, **keywords):
        count = self._placeholders()
        if len(args) < count:
            raise TypeError(
                f"missing positional arguments in 'partial' call; expected at least {count}, got {len(args)}"
            )
        return self.func(*self._bind(args, count), **{**self.keywords, **keywords})

    def __repr__(self):
        parts = [repr(self.func), *map(repr, self.args), *(f"{key}={value!r}" for key, value in self.keywords.items())]
        return f"functools.partial({', '.join(parts)})"

    def _placeholders(self):
        return sum(value is Placeholder for value in self.args)

    def _bind(self, args, available):
        """Stored arguments with their placeholders filled from `args`, then the arguments left over."""
        supply = iter(args[:available])
        merged = [next(supply, Placeholder) if value is Placeholder else value for value in self.args]
        return (*merged, *supply, *args[available:])


_FACADE_PATCHES = {"functools": ({"partial": partial, "Placeholder": Placeholder}, ())}
