"""Discrimination, proper scores, and calibration error.

No score has been computed. No model has been fit, and no dataset has
been loaded.

A later evaluation, on a partition that was not used to fit the model,
will keep these quantities separate:

- Logarithmic loss, which is a strictly proper scoring rule.
- The Brier score, the mean squared difference between ``p`` and ``y``,
  which is also strictly proper.
- ROC AUC, a rank statistic. It is unchanged by a monotone recalibration,
  so it cannot certify that the probabilities are usable. The Gini
  coefficient ``2 * AUC - 1`` is the same rank information and will not be
  reported as an additional finding.
- A calibration summary, such as calibration intercept and slope.

Model selection uses a strictly proper score on the validation partition.
AUC may be reported beside it and is not the selection criterion.
Accuracy at a cutoff of one half is not a selection criterion. The cutoff
is an economic choice and belongs to the decision layer.
"""

SCHEDULED_PHASE = "Model evaluation and calibration"
IMPLEMENTATION_STATUS = "not_implemented"

__all__ = ["IMPLEMENTATION_STATUS", "SCHEDULED_PHASE"]
