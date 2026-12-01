"""Probability calibration and validation-sample evaluation.

``calibrators`` defines the identity, logistic, beta and isotonic maps.
``diagnostics`` computes calibration intercepts, slopes, reliability tables and
expected calibration error. ``decisions`` evaluates the constant-cost rule under
hypothetical cost scenarios. ``study`` holds the frozen protocol and the
validation evaluation, and ``runner`` regenerates the study with
``python -m credit_risk.calibration.runner``. Candidate calibrators are fit only
on development out-of-fold predictions. The holdout is not evaluated here.
"""

from credit_risk.calibration.calibrators import (
    IMPLEMENTATION_STATUS,
    METHODS,
    SCHEDULED_PHASE,
    fit_calibrator,
)

__all__ = ["IMPLEMENTATION_STATUS", "METHODS", "SCHEDULED_PHASE", "fit_calibrator"]
