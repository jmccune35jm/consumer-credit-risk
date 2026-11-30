"""From a probability to an action.

No threshold has been selected, and no portfolio loss has been calculated.
This module does not implement a regulatory capital calculation.

Expected loss on a funded exposure is ``PD * LGD * EAD`` when those three
factors are separately defined. Loss given default and exposure at default
will not be set to 1 in order to make the product computable. If the
acquired dataset identifies only a default indicator, both quantities
enter the decision layer as explicit inputs, or the layer is specified
without them and says so.

For a binary accept or reject decision, let ``L > 0`` be the loss of
accepting a default and let ``C >= 0`` be the opportunity cost of
rejecting a non-default, both constant. The expected cost of accepting is
``p(x) * L``. The expected cost of rejecting is ``(1 - p(x)) * C``.
Accept when the first is no greater than the second:

    p(x) <= C / (L + C).

The threshold is a function of the costs. It is not a property of the
classifier, and it is not one half unless ``L = C``. Costs that vary with
the application are a different decision problem and are not treated as a
silent generalization of this constant-cost rule. The costs, when the
decision layer is built, will be stated as assumptions.
"""

SCHEDULED_PHASE = "Economic decision optimization"
IMPLEMENTATION_STATUS = "not_implemented"

__all__ = ["IMPLEMENTATION_STATUS", "SCHEDULED_PHASE"]
