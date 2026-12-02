"""Errors raised by experiment stages and their inputs."""


class ExperimentError(ValueError):
    """The request is invalid, inconsistent with the results folder, or refused by the cost guard."""


class StepFailed(RuntimeError):
    """A stage did not produce what it promised."""
