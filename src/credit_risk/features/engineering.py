"""Training-fold feature maps.

No encoding is estimated in Phase 1. The split is created before any map
that depends on the sample. Screening features on the full book, and then
splitting, uses the test rows to decide which inputs exist.

Weight of evidence for a discrete level, if it is adopted, is estimated
from training-fold counts only. With non-default totals ``g`` and default
totals ``b``,

    WOE = ln( (g_level / g) / (b_level / b) ).

A positive value means the level contains a larger share of non-defaults
than the training book. The ratio is defined only when both rates are
positive. Empty or pure bins will not be repaired by an additive constant
that has not been specified. The convention for those bins will be written
down before any weight-of-evidence column is built.

Information value,

    IV = sum (g_level / g - b_level / b) * WOE,

is a training-fold screening diagnostic. It is not a performance metric,
and it is not recomputed on the test fold in order to choose features.

Rare-level collapsing, imputation constants, and location-scale
standardization are parameters of the same kind. They are estimated on the
training indices and applied unchanged to validation and test.
"""

SCHEDULED_PHASE = "Mathematical model development"
IMPLEMENTATION_STATUS = "not_implemented"

__all__ = ["IMPLEMENTATION_STATUS", "SCHEDULED_PHASE"]
