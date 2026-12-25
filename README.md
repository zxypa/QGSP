# Quantile-Guided Spectral Projection for Time Series Prediction Intervals

## Introduction

Quantile-Guided Spectral Projection (QGSP) constructs prediction intervals around one-step point forecasts. It learns a nine-dimensional projection of residual history using associations with quantile thresholds, weighted by local quantile spacings. A non-crossing regression model estimates 13 conditional residual quantiles. After each observation, adaptive conformal inference adjusts the tail probabilities for the next interval.

This repository contains the core algorithm in `qgsp.py` and a synthetic example in `demo.py`. Running the full paper experiments also requires the corresponding forecast residuals, observation masks, and evaluation splits. These artifacts are outside the scope of this release.

## Requirements

The demo runs on a CPU. It was tested with Python 3.11, NumPy 1.26.4, and PyTorch 2.4.1.

## Installation

Use a fresh Python environment for the installation.

```bash
git clone https://github.com/zxypa/QGSP.git
cd QGSP
pip install -r requirements.txt
```

## Quick Start

```bash
python demo.py
```

The demo generates a time series with seasonal variation and changing noise levels using a fixed seed. It fits QGSP on 1,800 forecast errors, updates coverage feedback for 200 steps, and scores the final 1,000 intervals. It prints target coverage, empirical coverage, mean interval width, and the Winkler score. No data download is required.

## Usage

Fit on historical errors computed as observations minus point forecasts. At each subsequent step, call `predict` before the observation arrives and `update` once it is available.

```python
from demo import make_series
from qgsp import QGSP

y, forecast = make_series()
warm = 1800
model = QGSP(history=32).fit(y[:warm] - forecast[:warm])

for t in range(warm, len(y)):
    lower, upper = model.predict(forecast[t])
    model.update(y[t])
```

Residuals can have shape `(time,)` or `(time, series)`. Each prediction returns two arrays with one endpoint per series. The default target coverage is 90%. The projection and regression parameters remain fixed during online updates.

An optional Boolean `mask` in `fit` or `update` marks valid training targets or coverage observations. Finite errors still enter the history. Use `NaN` for unavailable values, which contribute zero to the residual history and are excluded from supervision and feedback.

## License

The MIT notice applies to portions derived from ResCP. Rights to the original QGSP implementation remain reserved. See [LICENSE](LICENSE) for details.
