"""Fit QGSP on historical errors and update coverage online."""

import numpy as np

from .features import _History
from .projection import _projection
from .quantiles import _fit_head, _quantile


def _residuals(errors, mask):
    finite = np.isfinite(errors)
    valid = finite
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != errors.shape:
            raise ValueError("The observation mask must match the input shape.")
        valid = finite & mask
    return np.where(finite, errors, 0.0), valid


def _step(values):
    # Preserve the input precision when forming errors from float32 forecasts.
    x = np.atleast_1d(values)
    return x if x.dtype == np.float32 else x.astype(np.float64, copy=False)


class QGSP:
    """Fit on an initial residual sequence, then alternate predict and update."""

    target_alpha = 0.1

    def __init__(self, history=32, extra_lags=()):
        self.history = history
        self.extra_lags = tuple(extra_lags)
        for lag in (history, *self.extra_lags):
            if not isinstance(lag, (int, np.integer)) or lag < 1:
                raise ValueError("History length and lags must be positive integers.")
        self._pending = None

    def fit(self, residuals, mask=None):
        """Fit on observed minus predicted values of shape (time, series)."""
        r, valid = _residuals(np.asarray(residuals, dtype=np.float64), mask)
        if r.ndim == 1:
            r, valid = r[:, None], valid[:, None]
        if r.ndim != 2 or not valid[self.history:].any():
            raise ValueError("Provide valid training rows after the initial history.")

        scale = np.quantile(np.abs(r), 0.90, axis=0)
        scale = np.where(scale > 1e-8, scale, r.std(axis=0))
        self.scale_ = np.where(scale > 1e-8, scale, 1.0)
        u = r / self.scale_
        self._history = _History(r.shape[1], self.history, self.extra_lags)
        rows = []
        for t, error in enumerate(u):
            if t >= self.history:
                rows.append(self._history.features())
            self._history.append(error)

        X = np.concatenate(rows, axis=0)
        del rows
        self._mean = X.mean(axis=0)
        sd = X.std(axis=0)
        self._std = np.where(sd > 1e-8, sd, 1.0)
        X = self._standardize(X)
        u = np.clip(u, -60.0, 60.0)
        keep = valid[self.history:].ravel()
        y = u[self.history:].ravel()[keep]
        series = np.tile(np.arange(r.shape[1]), len(r) - self.history)[keep]
        self.projection_ = _projection(X if keep.all() else X[keep], y)
        Z = np.clip(X @ self.projection_, -8.0, 8.0)
        self._params = _fit_head(Z[keep], y, series, u, valid)
        self.alpha_ = self.target_alpha
        self._pending = None
        return self

    def extend_history(self, residuals):
        """Advance through a gap before calibration without adapting coverage."""
        if not hasattr(self, "_params") or self._pending is not None:
            raise RuntimeError("Fit first and finish any pending prediction.")
        errors, _ = _residuals(np.asarray(residuals, dtype=np.float64), None)
        if errors.ndim == 1:
            errors = errors[:, None]
        if errors.ndim != 2 or errors.shape[1] != self.scale_.size:
            raise ValueError("Expected a time-by-series array of residuals.")
        for row in errors:
            self._history.append(row / self.scale_)

    def _standardize(self, features):
        return np.clip((features - self._mean) / self._std, -12.0, 12.0)

    def _grid(self):
        X = self._standardize(self._history.features())
        Z = np.clip(X @ self.projection_, -8.0, 8.0)
        b0, bg, a0, ag = self._params
        base = b0 + Z @ a0
        gaps = np.logaddexp(0.0, np.clip(bg + Z @ ag.T, -20.0, 20.0))
        return base[:, None] + np.column_stack([np.zeros(len(base)), gaps.cumsum(1)])

    def predict(self, forecast):
        """Return lower and upper arrays before observing the next response."""
        if not hasattr(self, "_params"):
            raise RuntimeError("Call fit before predict.")
        if self._pending is not None:
            raise RuntimeError("Call update before predicting the next step.")
        point = _step(forecast)
        if point.shape != self.scale_.shape or not np.isfinite(point).all():
            raise ValueError("Provide one finite point forecast per series.")
        grid = self._grid()
        mass = 1.0 - self.alpha_
        tail = (1.0 - mass) / 2.0
        lo = point + self.scale_ * _quantile(grid, tail)
        hi = point + self.scale_ * _quantile(grid, 1.0 - tail)
        self._pending = point.copy(), lo.copy(), hi.copy()
        return lo, hi

    def update(self, observation, mask=None):
        """Update coverage feedback and residual history after prediction."""
        if self._pending is None:
            raise RuntimeError("Call predict before update.")
        point, lo, hi = self._pending
        y = _step(observation)
        if y.shape != point.shape:
            raise ValueError("Provide one observation per series.")
        error, valid = _residuals(y - point, None if mask is None else np.atleast_1d(mask))
        if valid.any():
            covered = (lo <= y) & (y <= hi)
            miss = 1.0 - covered[valid].mean()
            self.alpha_ = float(np.clip(self.alpha_ + 0.01 * (self.target_alpha - miss),
                                        0.005, 0.4))
        self._history.append(error / self.scale_)
        self._pending = None
