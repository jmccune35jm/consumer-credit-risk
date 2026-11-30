"""Exceptions that must not be confused with a model result.

A missing file or a refused fit is an error. It is not an estimated
probability, a metric, or an empty portfolio.
"""


class LeakageError(ValueError):
    """A parameter fit was attempted on rows outside the training partition."""


__all__ = ["LeakageError"]
