"""Difficulty profiles: how much of the documentation and the task a level makes the reader work through."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    """Knobs of one difficulty level.

    `steps` lists the possible numbers of domain steps (mutated functions the task
    describes in domain terms; every item adds one library step), `distractors` the
    possible numbers of unchanged documented functions, `band` the probability that
    the documentation opens with a changelog band, and `examples` whether unchanged
    entries show a usage example.
    """

    steps: tuple[int, ...]
    distractors: tuple[int, ...]
    band: float
    examples: bool


PROFILES = {
    1: Profile(steps=(1,), distractors=(2, 3), band=1.0, examples=False),
    2: Profile(steps=(1, 2), distractors=(3, 4), band=0.5, examples=True),
    3: Profile(steps=(2,), distractors=(4, 5), band=0.0, examples=True),
    4: Profile(steps=(3,), distractors=(5,), band=0.0, examples=True),
}
LEVELS = tuple(PROFILES)
