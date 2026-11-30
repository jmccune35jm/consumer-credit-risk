"""Consumer credit probability-of-default framework.

Phase 1 initializes the repository. Importing this package does not load a
dataset, fit a model, or compute a performance metric.
"""

from credit_risk.config import DEFAULT_SEED

__version__ = "0.1.0"

__all__ = ["DEFAULT_SEED", "__version__"]
