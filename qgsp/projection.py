"""Local quantile spacings and supervised spectral projection."""

import numpy as np

from .quantiles import LEVELS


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
