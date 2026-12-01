"""Economic decisions, policy sensitivity and fairness assessment (Phase 6).

``decisions`` holds the cost matrix, the Bayes threshold, policy costs, the value of predictive
information and capacity-constrained policies. ``fairness`` holds the group audit. ``protocol``
freezes the evaluation protocol and the final holdout manifest, ``study`` runs every block on the
validation sample, and ``runner`` is the reproducible command. Nothing here scores the holdout.
"""

from credit_risk.economics.decisions import IMPLEMENTATION_STATUS, SCHEDULED_PHASE

__all__ = ["IMPLEMENTATION_STATUS", "SCHEDULED_PHASE"]
