"""Training-fold feature maps.

Exploratory financial formulas and weight-of-evidence tables are available
for a designated development sample. Screening features on the full book,
and then splitting, uses the holdout rows to decide which inputs exist.

Weight of evidence for a discrete level, if it is adopted, is estimated
from training-fold counts only. With non-default totals ``g`` and default
totals ``b``,

    WOE = ln( (g_level / g) / (b_level / b) ).

A positive value means the level contains a larger share of non-defaults
than the training book. Exploratory tables add a stated positive constant,
one half unless a sensitivity says otherwise, to both class counts in every
observed level before the shares are formed. That constant is part of the
screening convention in ``credit_risk.features.financial``. It is not a
reason to reuse a full-development weight-of-evidence map inside
cross-validation. A later model refits the map on each training fold.

Information value,

    IV = sum (g_level / g - b_level / b) * WOE,

is a training-fold screening diagnostic. It is not a performance metric,
and it is not recomputed on the test fold in order to choose features.

Rare-level collapsing, imputation constants, and location-scale
standardization are parameters of the same kind. They are estimated on the
training indices and applied unchanged to validation and test.
"""

SCHEDULED_PHASE = "Mathematical model development"
IMPLEMENTATION_STATUS = "exploratory_candidates"

__all__ = ["IMPLEMENTATION_STATUS", "SCHEDULED_PHASE"]
