"""The real-change pool: TRAIN items built from documented standard-library changes of Python 3.10 to 3.12.

Changes are mined from the official What's New, library reference and changelog pages, drafted into tasks by an
open-weight helper model and kept only when a Modal container run proves the change: the reference solution passes
under the interpreter that introduced it and fails under the one before. The natural slice (`docs_over_priors.natural`)
holds the evaluation-only changes of 3.13 and 3.14; the two version ranges never meet.
"""
