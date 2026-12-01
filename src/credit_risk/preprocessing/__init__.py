"""Preprocessing contracts.

The train-index guard and the fold-wise design matrix are implemented.
"""

from credit_risk.preprocessing.pipeline import (
    IMPLEMENTATION_STATUS,
    SCHEDULED_PHASE,
    TrainOnlyFit,
)

__all__ = ["IMPLEMENTATION_STATUS", "SCHEDULED_PHASE", "TrainOnlyFit"]
