"""Probability calibration.

A ranking model can assign high AUC to probabilities that are too extreme
or too conservative. A calibrator is itself a model. No calibrator has
been fit.

Four uses of the sample stay separate.

Development cross-validation selects the model and its hyperparameters.
Out-of-fold predictions from that cross-validation are the only rows used
to fit candidate calibrators. Each of those predictions comes from a score
that did not train on the row being calibrated.

The validation partition selects the calibration approach and the economic
threshold. Its scores are produced by refitting the selected model on the
whole development sample and applying a calibrator that was already fit on
the out-of-fold predictions. The calibrator is not refit on validation.

The holdout is scored once, after that choice is frozen, by the same
score-generation procedure: the development-sample refit, then the same
calibrator. The holdout does not see a different model fit or a calibrator
that was fit on validation.
"""

SCHEDULED_PHASE = "Model evaluation and calibration"
IMPLEMENTATION_STATUS = "not_implemented"

__all__ = ["IMPLEMENTATION_STATUS", "SCHEDULED_PHASE"]
