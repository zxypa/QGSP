"""Quantile-Guided Spectral Projection for time series prediction intervals."""

from collections import deque

import numpy as np
import torch
import torch.nn.functional as F


LEVELS = np.array([0.005, 0.01, 0.02, 0.05, 0.10, 0.25, 0.50,
                   0.75, 0.90, 0.95, 0.98, 0.99, 0.995])


class _History:
    """Causal residual features shared by training and online prediction."""

    def __init__(self, n_series, history, extra_lags):
        self.history = history
        self.extra_lags = extra_lags
        self.recent = deque(maxlen=int(max(11, history, *extra_lags)))
        self.ewma = np.zeros((2, n_series))
        self.decay = np.array([[0.94], [0.70]])
        self.sums = deque([np.zeros((3, n_series))], maxlen=22)

    def append(self, residual):
        x = np.clip(residual, -20.0, 20.0)
        self.recent.appendleft(x)
        self.ewma = self.decay * self.ewma + (1.0 - self.decay) * np.abs(x)
        self.sums.appendleft(self.sums[0] + np.stack([np.abs(x), x, x > 0]))

    def features(self):
        # Lags and EWMAs include t-1. Rolling summaries end at t-2.
        def means(window):
            count = min(window, len(self.sums) - 2)
            return (self.sums[1] - self.sums[1 + count]) / max(count, 1)

        past = list(self.recent)
        lags = past[:self.history]
        short, long = means(5), means(20)
        peak = np.max(np.abs(past[1:11]), axis=0) if len(past) > 1 else short[0]
        cols = [*lags, *np.abs(lags), *np.log(self.ewma + 1e-6),
                short[0], long[0], short[1], long[1], peak, long[2] - 0.5]
        for lag in self.extra_lags:
            # Pad unavailable long lags with the first residual.
            x = past[min(lag, len(past)) - 1]
            cols.extend([x, np.abs(x)])
        return np.stack(cols, axis=-1)


def _density(y):
    """Estimate density from local order-statistic spacings at each level."""
    ordered = np.sort(y)
    n = len(y)
    radius = max(1, round(0.02 * n))
    density = []
    for tau in LEVELS:
        k = round(tau * (n - 1))
        lo, hi = max(0, k - radius), min(n - 1, k + radius)
        width = max(ordered[hi] - ordered[lo], 1e-12)
        density.append(((hi - lo) / n) / width)
    return np.maximum(density, 1e-12)


def _projection(X, y):
    """Whiten threshold associations and retain nine spectral directions."""
    n, p = X.shape
    cov = (X.T @ X) / n
    ridge = 1e-3 * max(np.trace(cov) / p, 1e-12)
    cov += ridge * np.eye(p)
    values, vectors = np.linalg.eigh(0.5 * (cov + cov.T))
    W = (vectors * (1.0 / np.sqrt(np.maximum(values, 1e-300)))) @ vectors.T
    W = 0.5 * (W + W.T)

    associations = []
    for q in np.quantile(y, LEVELS):
        below = y <= q
        associations.append((X * (below - below.mean())[:, None]).mean(axis=0))
    C = W @ np.stack(associations).T
    weights = 1.0 / _density(y)
    M = (C * weights) @ C.T
    values, vectors = np.linalg.eigh(0.5 * (M + M.T))
    B = W @ vectors[:, np.argsort(-values)[:9]]
    spread = (X @ B).std(axis=0)
    return B / np.where(spread > 1e-12, spread, 1.0)


def _fit_head(Z, y, series, warm, valid):
    """Fit a shared slope and series-specific intercept for each output."""
    n_series, d, k = warm.shape[1], Z.shape[1], len(LEVELS)
    base = np.zeros(n_series)
    gaps = np.zeros((n_series, k - 1))
    for i in range(n_series):
        x = warm[valid[:, i], i]
        if len(x) < 30:
            x = warm[:, i]
        qs = np.quantile(x, LEVELS)
        base[i] = qs[0]
        spacing = np.clip(np.diff(qs), 1e-3 * max(x.std(), 1e-6), 20.0)
        gaps[i] = np.log(np.expm1(spacing))

    if len(y) > 60_000:
        rows = np.linspace(0, len(y) - 1, 60_000).astype(int)
        Z, y, series = Z[rows], y[rows], series[rows]
    z = torch.as_tensor(Z, dtype=torch.float64)
    target = torch.as_tensor(y, dtype=torch.float64)
    idx = torch.as_tensor(series, dtype=torch.long)
    tau = torch.as_tensor(LEVELS)[None, :]
    # Half the loss mass is uniform, the other half targets the 90% interval.
    weights = np.full(k, 0.5 / k)
    weights[(LEVELS == 0.05) | (LEVELS == 0.95)] += 0.25
    weights = torch.as_tensor(weights / weights.sum() * k)[None, :]
    initial = (base, gaps, np.zeros(d), np.zeros((k - 1, d)))
    params = [torch.tensor(a, dtype=torch.float64, requires_grad=True) for a in initial]

    def loss_fn():
        b0, bg, a0, ag = params
        first = b0[idx] + z @ a0
        steps = F.softplus(torch.clamp(bg[idx] + z @ ag.T, -20.0, 20.0))
        q = torch.cat([first[:, None], first[:, None] + steps.cumsum(1)], 1)
        error = target[:, None] - q
        pinball = error.clamp(min=0) * tau + error.clamp(max=0) * (tau - 1.0)
        return (pinball * weights).mean() + 1e-6 * ((a0 ** 2).sum() + (ag ** 2).sum())

    adam = torch.optim.Adam(params, lr=0.03)
    for _ in range(300):
        adam.zero_grad()
        loss_fn().backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        adam.step()

    lbfgs = torch.optim.LBFGS(params, max_iter=60, history_size=20,
                              line_search_fn="strong_wolfe")

    def closure():
        lbfgs.zero_grad(set_to_none=True)
        loss = loss_fn()
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Non-finite L-BFGS loss")
        loss.backward()
        return loss

    lbfgs.step(closure)
    return tuple(a.detach().numpy().copy() for a in params)


def _quantile(grid, tau):
    """Interpolate linearly, extending the nearest segment beyond the grid."""
    tau = np.clip(tau, 1e-4, 1 - 1e-4)
    j = np.clip(np.searchsorted(LEVELS, tau) - 1, 0, len(LEVELS) - 2)
    frac = (tau - LEVELS[j]) / (LEVELS[j + 1] - LEVELS[j])
    return grid[:, j] * (1.0 - frac) + grid[:, j + 1] * frac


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
        self._mean = X.mean(axis=0)
        sd = X.std(axis=0)
        self._std = np.where(sd > 1e-8, sd, 1.0)
        X = self._standardize(X)
        u = np.clip(u, -60.0, 60.0)
        keep = valid[self.history:].ravel()
        y = u[self.history:].ravel()[keep]
        series = np.tile(np.arange(r.shape[1]), len(rows))[keep]
        self.projection_ = _projection(X[keep], y)
        Z = np.clip(X @ self.projection_, -8.0, 8.0)
        self._params = _fit_head(Z[keep], y, series, u, valid)
        self.alpha_ = self.target_alpha
        self._pending = None
        return self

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
