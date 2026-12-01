"""Probability calibration maps.

A ranking model can assign high AUC to probabilities that are too extreme
or too conservative. A calibrator is itself a model: it maps a raw
probability ``s`` to a new probability ``g(s)``. Three maps are implemented
beside the identity. Each is fit only on development out-of-fold
probabilities and the development outcomes of the same rows. No calibrator
is fit on validation or holdout rows.

Notation. ``s`` is a raw probability, ``eps = INPUT_CLIP``, and
``z = logit(clip(s, eps, 1 - eps))``.

Identity
    ``g(s) = s``, followed only by the output clip below.

Logistic calibration (Platt-style, on log odds)
    ``logit g(s) = alpha + beta * z``. The parameters minimize the
    unpenalized mean Bernoulli negative log likelihood
    ``mean(log(1 + exp(eta)) - y * eta)`` with ``eta = alpha + beta * z``.
    ``alpha`` is the calibration intercept and ``beta`` the calibration
    slope. ``alpha = 0, beta = 1`` is the identity. ``beta`` is bounded to
    ``[0, PARAMETER_BOUND]`` so the map cannot reverse the ranking, and
    ``alpha`` to ``[-PARAMETER_BOUND, PARAMETER_BOUND]``.

Beta calibration (Kull, Silva Filho and Flach, 2017)
    ``logit g(s) = c + a * ln(s) - b * ln(1 - s)``, with ``s`` clipped to
    ``[eps, 1 - eps]``. The three-parameter map nests logistic calibration
    (the case ``a = b``) and the identity (``c = 0, a = b = 1``). The
    derivative with respect to ``s`` is positive for every ``s`` when
    ``a >= 0`` and ``b >= 0``, so those two constraints are the monotonicity
    constraints. They are enforced as box bounds ``[0, PARAMETER_BOUND]`` and
    ``c`` is bounded to ``[-PARAMETER_BOUND, PARAMETER_BOUND]``. The fit is the
    same bounded maximum likelihood problem as the logistic map with a
    three-column design ``[1, ln s, -ln(1 - s)]``.

Isotonic regression
    The nondecreasing least-squares map from ``s`` to the outcome, from
    ``sklearn.isotonic.IsotonicRegression`` with ``y_min = 0`` and
    ``y_max = 1``. Training scores that are exactly tied are merged into
    one point whose response is the weighted mean outcome. Between fitted
    knots the map interpolates linearly, a flat segment where a pooled block
    spans several scores. A score outside the fitted range receives the
    value at the nearest end (``out_of_bounds = 'clip'``), so the map is
    flat beyond the training range. The map is not strictly increasing: all
    scores in one pooled block receive one probability, so isotonic
    calibration can introduce ties that the raw score did not have.

Numerical safeguards
    Inputs are clipped to ``[INPUT_CLIP, 1 - INPUT_CLIP]`` before any
    logarithm. Calibrated probabilities are clipped so a later log loss is
    finite and one rare extreme cannot dominate it: the identity only to the
    log-loss clip of ``credit_risk.evaluation`` (``1e-15``), so the raw
    probability is not altered; the logistic and beta maps to
    ``[OUTPUT_CLIP, 1 - OUTPUT_CLIP]``; and the isotonic map to
    ``[ISOTONIC_OUTPUT_CLIP, 1 - ISOTONIC_OUTPUT_CLIP]``. The isotonic bound is
    wider because unpenalized pooling on development out-of-fold predictions
    ends in tiny blocks that sit at exactly 0 or 1 (7 to 11 accounts at 0 and 2
    to 6 at 1, with development default rates of about 2% in the lowest scores).
    That is sampling noise, and a bound of ``1e-6`` would let a single default
    among those accounts contribute 13.8 nats. The value ``1e-3`` is a
    convention fixed from development evidence before validation outcomes were
    read. It is not tuned and not claimed optimal. The
    parametric fits use bounded L-BFGS-B with an analytic gradient, start at
    the identity, and report the projected gradient norm and whether a
    parameter sits on a bound. A fit that does not reach
    ``GRADIENT_TOLERANCE`` raises instead of returning a quiet result. A
    fitting sample with one class is rejected.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression

SCHEDULED_PHASE = "Model evaluation and calibration"
IMPLEMENTATION_STATUS = "validation_calibration"
INPUT_CLIP = 1e-6
OUTPUT_CLIP = 1e-6
ISOTONIC_OUTPUT_CLIP = 1e-3
IDENTITY_CLIP = 1e-15
PARAMETER_BOUND = 30.0
GRADIENT_TOLERANCE = 1e-6
METHODS = ("identity", "logistic", "beta", "isotonic")

__all__ = [
    "GRADIENT_TOLERANCE",
    "IDENTITY_CLIP",
    "IMPLEMENTATION_STATUS",
    "INPUT_CLIP",
    "ISOTONIC_OUTPUT_CLIP",
    "METHODS",
    "OUTPUT_CLIP",
    "PARAMETER_BOUND",
    "SCHEDULED_PHASE",
    "BetaCalibrator",
    "IdentityCalibrator",
    "IsotonicCalibrator",
    "LogisticCalibrator",
    "fit_calibrator",
    "logit",
]


def _scores(values: Sequence[float] | np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("scores must be a non-empty one-dimensional sequence")
    if not np.isfinite(array).all():
        raise ValueError("scores must be finite")
    if array.min() < 0.0 or array.max() > 1.0:
        raise ValueError("scores must be probabilities in [0, 1]")
    return array


def _outcome(values: Sequence[int] | np.ndarray, n_rows: int) -> np.ndarray:
    array = np.asarray(values)
    if array.shape != (n_rows,):
        raise ValueError("outcome must have one value per score")
    if not np.isin(array, (0, 1)).all():
        raise ValueError("outcome must be coded 0 or 1")
    if array.min() == array.max():
        raise ValueError("a calibrator cannot be fit on a sample with one outcome class")
    return array.astype(float)


def clip_input(scores: Sequence[float] | np.ndarray) -> np.ndarray:
    """Clip probabilities to ``[INPUT_CLIP, 1 - INPUT_CLIP]`` before a logarithm."""
    return np.clip(_scores(scores), INPUT_CLIP, 1.0 - INPUT_CLIP)


def clip_output(probability: np.ndarray, bound: float = OUTPUT_CLIP) -> np.ndarray:
    return np.clip(probability, bound, 1.0 - bound)


def logit(scores: Sequence[float] | np.ndarray) -> np.ndarray:
    """Log odds of the input-clipped probability."""
    clipped = clip_input(scores)
    return np.log(clipped) - np.log1p(-clipped)


def _bounded_logit_fit(
    design: np.ndarray,
    outcome: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    start: np.ndarray,
) -> tuple[np.ndarray, dict[str, object]]:
    """Minimize the mean Bernoulli negative log likelihood over a box."""
    n_rows = outcome.size

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = design @ theta
        value = float(np.mean(np.logaddexp(0.0, eta) - outcome * eta))
        gradient = design.T @ (expit(eta) - outcome) / n_rows
        return value, gradient

    result = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=list(zip(lower, upper, strict=True)),
        options={"maxiter": 1000, "ftol": 1e-15, "gtol": 1e-10, "maxcor": 20},
    )
    theta = np.asarray(result.x, dtype=float)
    gradient = objective(theta)[1]
    projected = gradient.copy()
    at_lower = theta <= lower + 1e-9
    at_upper = theta >= upper - 1e-9
    projected[at_lower & (gradient > 0.0)] = 0.0
    projected[at_upper & (gradient < 0.0)] = 0.0
    norm = float(np.max(np.abs(projected)))
    if norm > GRADIENT_TOLERANCE:
        raise ValueError(f"calibrator fit did not converge: projected gradient {norm:.3g}")
    return theta, {
        "negative_log_likelihood": float(result.fun),
        "projected_gradient_norm": norm,
        "iterations": int(result.nit),
        "on_bound": [bool(a or b) for a, b in zip(at_lower, at_upper, strict=True)],
    }


class IdentityCalibrator:
    """No calibration. The raw probability is returned, subject to the output clip."""

    method = "identity"
    n_parameters = 0

    def fit(self, scores: Sequence[float] | np.ndarray, outcome: Sequence[int] | np.ndarray):
        """Nothing is estimated. The arguments are accepted for a common interface."""
        return self

    def predict(self, scores: Sequence[float] | np.ndarray) -> np.ndarray:
        return clip_output(_scores(scores), IDENTITY_CLIP)

    def parameters(self) -> dict[str, object]:
        return {"method": self.method}


class LogisticCalibrator:
    """``logit g(s) = intercept + slope * logit(s)`` fit by bounded maximum likelihood."""

    method = "logistic"
    n_parameters = 2

    def __init__(self) -> None:
        self.intercept: float | None = None
        self.slope: float | None = None
        self.fit_report: dict[str, object] = {}

    def fit(self, scores: Sequence[float] | np.ndarray, outcome: Sequence[int] | np.ndarray):
        z = logit(scores)
        y = _outcome(outcome, z.size)
        design = np.column_stack([np.ones_like(z), z])
        bound = PARAMETER_BOUND
        theta, report = _bounded_logit_fit(
            design,
            y,
            np.array([-bound, 0.0]),
            np.array([bound, bound]),
            np.array([0.0, 1.0]),
        )
        self.intercept, self.slope = float(theta[0]), float(theta[1])
        self.fit_report = report
        return self

    def predict(self, scores: Sequence[float] | np.ndarray) -> np.ndarray:
        if self.intercept is None or self.slope is None:
            raise RuntimeError("fit the calibrator before predicting")
        return clip_output(expit(self.intercept + self.slope * logit(scores)))

    def parameters(self) -> dict[str, object]:
        return {
            "method": self.method,
            "intercept": self.intercept,
            "slope": self.slope,
            **self.fit_report,
        }


class BetaCalibrator:
    """``logit g(s) = c + a ln(s) - b ln(1 - s)`` with ``a, b >= 0``."""

    method = "beta"
    n_parameters = 3

    def __init__(self) -> None:
        self.c: float | None = None
        self.a: float | None = None
        self.b: float | None = None
        self.fit_report: dict[str, object] = {}

    @staticmethod
    def _design(scores: Sequence[float] | np.ndarray) -> np.ndarray:
        clipped = clip_input(scores)
        return np.column_stack([np.ones_like(clipped), np.log(clipped), -np.log1p(-clipped)])

    def fit(self, scores: Sequence[float] | np.ndarray, outcome: Sequence[int] | np.ndarray):
        design = self._design(scores)
        y = _outcome(outcome, design.shape[0])
        bound = PARAMETER_BOUND
        theta, report = _bounded_logit_fit(
            design,
            y,
            np.array([-bound, 0.0, 0.0]),
            np.array([bound, bound, bound]),
            np.array([0.0, 1.0, 1.0]),
        )
        self.c, self.a, self.b = (float(value) for value in theta)
        self.fit_report = report
        return self

    def predict(self, scores: Sequence[float] | np.ndarray) -> np.ndarray:
        if self.c is None or self.a is None or self.b is None:
            raise RuntimeError("fit the calibrator before predicting")
        eta = self._design(scores) @ np.array([self.c, self.a, self.b])
        return clip_output(expit(eta))

    def parameters(self) -> dict[str, object]:
        return {"method": self.method, "c": self.c, "a": self.a, "b": self.b, **self.fit_report}


class IsotonicCalibrator:
    """Nondecreasing least-squares map with flat extrapolation and linear interpolation."""

    method = "isotonic"
    n_parameters = 0  # nonparametric

    def __init__(self) -> None:
        self._model: IsotonicRegression | None = None
        self.fit_report: dict[str, object] = {}

    def fit(self, scores: Sequence[float] | np.ndarray, outcome: Sequence[int] | np.ndarray):
        x = clip_input(scores)
        y = _outcome(outcome, x.size)
        model = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
        model.fit(x, y)
        self._model = model
        knots_x = np.asarray(model.X_thresholds_, dtype=float)
        knots_y = np.asarray(model.y_thresholds_, dtype=float)
        self.fit_report = {
            "n_fit": int(x.size),
            "n_distinct_input_scores": int(np.unique(x).size),
            "n_knots": int(knots_x.size),
            "input_range": [float(knots_x[0]), float(knots_x[-1])],
            "output_range": [float(knots_y[0]), float(knots_y[-1])],
            "n_flat_segments": int(np.count_nonzero(np.diff(knots_y) == 0.0)),
        }
        return self

    def knots(self) -> tuple[np.ndarray, np.ndarray]:
        """Fitted knots. Account-level scores enter the x values, so these stay in ignored artifacts."""
        if self._model is None:
            raise RuntimeError("fit the calibrator before reading its knots")
        return (
            np.asarray(self._model.X_thresholds_, dtype=float).copy(),
            np.asarray(self._model.y_thresholds_, dtype=float).copy(),
        )

    def predict(self, scores: Sequence[float] | np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("fit the calibrator before predicting")
        raw = np.asarray(self._model.predict(clip_input(scores)), dtype=float)
        return clip_output(raw, ISOTONIC_OUTPUT_CLIP)

    def parameters(self) -> dict[str, object]:
        return {"method": self.method, **self.fit_report}


def fit_calibrator(
    method: str, scores: Sequence[float] | np.ndarray, outcome: Sequence[int] | np.ndarray
):
    """Return a calibrator of ``method`` fit on ``scores`` and ``outcome``."""
    builders = {
        "identity": IdentityCalibrator,
        "logistic": LogisticCalibrator,
        "beta": BetaCalibrator,
        "isotonic": IsotonicCalibrator,
    }
    if method not in builders:
        raise ValueError(f"unknown calibration method {method!r}")
    return builders[method]().fit(scores, outcome)
