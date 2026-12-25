"""Run QGSP on a synthetic series with time-varying noise."""

import numpy as np
import torch

from qgsp import QGSP


def make_series(n=3000):
    rng = np.random.default_rng(11111)
    t = np.arange(n)
    seasonal = np.sin(2 * np.pi * t / 24)
    noise = (0.6 + 0.3 * np.sin(2 * np.pi * t / 180)) * rng.standard_normal(n)
    y = np.zeros(n + 1)
    for i in range(n):
        y[i + 1] = 0.75 * y[i] + seasonal[i] + noise[i]
    # The one-step forecast uses only the previous observation and known seasonality.
    forecast = 0.6 * y[:-1] + seasonal
    return y[1:], forecast


def main():
    torch.set_num_threads(4)
    y, forecast = make_series()
    warm, burn_in = 1800, 200
    residuals = y[:warm] - forecast[:warm]
    model = QGSP().fit(residuals)

    bounds = []
    for t in range(warm, len(y)):
        lo, hi = model.predict(forecast[t])
        if t >= warm + burn_in:
            bounds.append((lo[0], hi[0]))
        model.update(y[t])

    actual = y[warm + burn_in:]
    lower, upper = np.array(bounds).T
    width = upper - lower
    coverage = ((lower <= actual) & (actual <= upper)).mean()
    penalty = np.maximum(lower - actual, 0) + np.maximum(actual - upper, 0)
    winkler = width + (2 / model.target_alpha) * penalty
    print(f"Target coverage:     {1 - model.target_alpha:.2%}")
    print(f"Empirical coverage:  {coverage:.2%}")
    print(f"Mean interval width: {width.mean():.4f}")
    print(f"Winkler score:       {winkler.mean():.4f}")


if __name__ == "__main__":
    main()
