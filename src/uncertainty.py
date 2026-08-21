"""Split-conformal prediction intervals.

Why this method and not something fancier: split conformal prediction
(Vovk et al.) gives a marginal coverage guarantee — "roughly (1-alpha) of
future points will fall inside the interval" — using nothing more than the
model's own residuals on a held-out calibration set. It doesn't assume
Gaussian errors, doesn't require refitting, and its coverage claim is
checkable (we do check it, on the untouched test window, and report the
real number rather than just the nominal target).

This intentionally does NOT use a quantile-regression forest, Bayesian
posterior, or the (unreliable, e.g. XGBoost) variance-of-trees trick —
those are all defensible too, but split conformal is the simplest method
whose validity doesn't depend on assumptions we haven't verified for this
data (e.g. that quantile regression is well-calibrated out of the box, or
that residuals are Gaussian). We use the same validation split everywhere
else in this project as the calibration set, so there is no extra
train/val/test leakage introduced by adding this.

Caveat, stated plainly rather than glossed over: split-conformal's
guarantee assumes exchangeability between the calibration set and future
points. Traffic data is a time series with regime shifts (rush hour,
weather, seasonality), so exchangeability is an approximation, not an
exact assumption. That's exactly why we report empirical coverage on the
real held-out test window instead of just asserting the nominal 90%.
"""
import numpy as np


def fit_conformal_interval(y_calibration, pred_calibration, alpha=0.10):
    """Compute a symmetric split-conformal half-width from calibration residuals.

    y_calibration, pred_calibration: arrays of true/predicted values on a
    split the model was NOT trained on (here: the validation split).
    alpha: miscoverage rate (0.10 -> 90% target coverage).

    Returns a dict (not just a float) so the method and sample size are
    recorded alongside the number, for the model card.
    """
    residuals = np.abs(np.asarray(y_calibration) - np.asarray(pred_calibration))
    n = len(residuals)
    # Finite-sample split-conformal correction: use the
    # ceil((n+1)(1-alpha))/n quantile, not the naive (1-alpha) quantile.
    q_level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    half_width = float(np.quantile(residuals, q_level))
    return {
        'half_width': half_width,
        'alpha': alpha,
        'target_coverage': 1 - alpha,
        'calibration_n': int(n),
        'method': 'split_conformal_symmetric',
    }


def evaluate_coverage(y_true, y_pred, half_width):
    """Empirical fraction of true values that fall inside [pred-hw, pred+hw]."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    inside = (y_true >= y_pred - half_width) & (y_true <= y_pred + half_width)
    return float(inside.mean())
