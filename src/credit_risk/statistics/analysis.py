"""Exploratory summaries, once a dataset exists.

Development-sample summaries are implemented in ``development.py``.
Validation and holdout outcomes are not read.

Marginal distributions, missingness, and the target rate will be computed
on a named partition and reported as descriptions of that partition.
Association between a candidate input and the default indicator, when it
is used to keep or drop a column, is a training-fold calculation. Doing
that screening on the whole sample leaks the test rows into the feature
set.

Population stability and the Kolmogorov-Smirnov distance are diagnostics
between distributions. A comparison of the training and validation
distributions may be reported. It will not be used as a reason to refit
on the pooled sample. Neither statistic has been computed.
"""

SCHEDULED_PHASE = "Exploratory statistical analysis"
IMPLEMENTATION_STATUS = "development_sample_only"

__all__ = ["IMPLEMENTATION_STATUS", "SCHEDULED_PHASE"]
