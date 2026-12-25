"""Non-crossing quantile regression with an endpoint-weighted pinball loss."""

import numpy as np
import torch
import torch.nn.functional as F


LEVELS = np.array([0.005, 0.01, 0.02, 0.05, 0.10, 0.25, 0.50,
                   0.75, 0.90, 0.95, 0.98, 0.99, 0.995])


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
