"""Statistical descriptions of the development sample.

See ``analysis.py`` for the partition rules and ``development.py`` for the
summaries. Validation and holdout outcomes are outside this package's
exploratory entry point.
"""

from credit_risk.statistics.analysis import IMPLEMENTATION_STATUS, SCHEDULED_PHASE

__all__ = ["IMPLEMENTATION_STATUS", "SCHEDULED_PHASE"]
