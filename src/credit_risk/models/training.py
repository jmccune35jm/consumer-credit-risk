"""Conditional probability of default.

No coefficient has been estimated.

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

The coefficients of that GLM are changes in log odds. An L2 penalty, if
one is introduced, is part of the objective and its strength is selected
on the validation proper score. It is not selected on the test partition.

Consumer default samples are expected to be unbalanced. Reweighting the
likelihood to equalize the two classes changes the probability being
estimated. The unweighted Bernoulli likelihood is the objective that
matches the sample frequency. Asymmetric costs are handled by the decision
threshold, not by distorting ``p(x)``.

A more flexible model is admissible later only as a comparison against
this baseline on a strictly proper validation score.
"""

SCHEDULED_PHASE = "Mathematical model development"
IMPLEMENTATION_STATUS = "not_implemented"

__all__ = ["IMPLEMENTATION_STATUS", "SCHEDULED_PHASE"]
