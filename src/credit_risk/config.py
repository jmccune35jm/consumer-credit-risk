"""Reproducibility controls.

``DEFAULT_SEED`` identifies this project. It is the initialization date
30 November 2026 written as an integer. It is not a hyperparameter, and it
has not been chosen by looking at a metric.

Library code that needs randomness takes an explicit seed and uses a local
generator. ``set_global_seed`` is for notebooks and scripts that call
third-party code with hidden global state. Index assignment in this
package does not draw from that global state.

Assigning ``PYTHONHASHSEED`` here records the seed for child processes.
The running interpreter reads that variable only at startup, so the
assignment does not change hash randomization of the current process.
"""

import os
import random
from numbers import Integral

import numpy as np

DEFAULT_SEED = 20_261_130
_HASHSEED_MAX = 2**32 - 1


def validate_seed(seed: int) -> int:
    """Return ``seed`` when it is a legal ``PYTHONHASHSEED`` value.

    CPython accepts ``PYTHONHASHSEED`` in ``[0, 2**32 - 1]``. A seed
    outside that interval could not be reused by a child process, so it is
    rejected here as well.
    """
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise TypeError("seed must be an integer")
    value = int(seed)
    if not 0 <= value <= _HASHSEED_MAX:
        raise ValueError(f"seed must lie in [0, {_HASHSEED_MAX}]")
    return value


def set_global_seed(seed: int = DEFAULT_SEED) -> int:
    """Seed the ``random`` module and the legacy NumPy global generator.

    Returns the validated seed. Does not build the generator used by
    ``exchangeable_split``; that function seeds itself from its own argument.
    An invalid seed leaves the existing global state unchanged.
    """
    validated = validate_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(validated)
    random.seed(validated)
    np.random.seed(validated)
    return validated


__all__ = ["DEFAULT_SEED", "set_global_seed", "validate_seed"]
