"""Causal features for a panel of forecast errors."""

from collections import deque

import numpy as np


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
