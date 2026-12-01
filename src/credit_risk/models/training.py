"""Conditional probability of default.

Development-sample coefficients are estimated by ``credit_risk.models.study``.
Calibration and holdout outcomes are not read here.

Once a default definition exists, the estimand is

    p(x) = P(Y = 1 | X = x)

under the sampling scheme of the acquired book. If declined applications
are absent, this is the probability of default in the accepted book, not
the probability for a random applicant. That distinction will be recorded
when the dataset is acquired. It will not be closed by an unspecified
reject-inference adjustment.

The contribution of one observation to the Bernoulli log likelihood is

    y * ln(p) + (1 - y) * ln(1 - p).

The baseline specification is the intercept-only model, then the
canonical-link GLM

    logit p(x) = beta_0 + beta' x.

The coefficients of that GLM are changes in log odds. An L2 penalty, when
one is used, is part of the objective. Its strength is selected by
logarithmic loss inside the development cross-validation, not on the
calibration partition and not on the holdout.

Consumer default samples are expected to be unbalanced. Reweighting the
likelihood to equalize the two classes changes the probability being
estimated. The unweighted Bernoulli likelihood is the objective that
matches the sample frequency. Asymmetric costs are handled by the decision
threshold, not by distorting ``p(x)``.

A more flexible model is admissible later only as a comparison against
this baseline on a strictly proper validation score.
"""

SCHEDULED_PHASE = "Mathematical model development"
IMPLEMENTATION_STATUS = "development_cross_validation"

__all__ = ["IMPLEMENTATION_STATUS", "SCHEDULED_PHASE"]
