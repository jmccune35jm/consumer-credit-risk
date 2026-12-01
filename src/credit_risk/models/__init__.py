"""Model training.

The likelihood and the baseline GLM are specified in ``training.py``.
Development-sample cross-validation lives in ``study.py``.
"""

from credit_risk.models.training import IMPLEMENTATION_STATUS, SCHEDULED_PHASE

__all__ = ["IMPLEMENTATION_STATUS", "SCHEDULED_PHASE"]
