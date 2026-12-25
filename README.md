# Quantile-Guided Spectral Projection for Time Series Prediction Intervals

**QGSP** converts point forecasts into adaptive prediction intervals using a history of signed forecast errors. This repository provides the algorithm, a synthetic CPU example, and a way to evaluate QGSP on **12 dataset–forecaster combinations** using the public [ResCP forecast caches](https://github.com/RobertoNeglia/reservoir-conformal-prediction).

[Method and equations](docs/method.md) · [Reproduction guide](docs/reproduction.md) · [Scenario settings](configs/scenarios.json)

## How QGSP works

A long residual history can contain many correlated features. QGSP learns a low-dimensional representation that emphasizes directions associated with changes in conditional quantiles. It estimates the interval endpoints jointly and adjusts their probability levels as new observations arrive.

```mermaid
flowchart LR
    A["Past forecast errors"] --> B["Standardized lag and volatility features"]
    B --> C["Quantile-guided spectral projection"]
    C --> D["13 non-crossing residual quantiles"]
    D --> E["Prediction interval"]
    F["Point forecast"] --> E
    E --> G["Coverage after observation"]
    G -->|"Tail levels for the next step"| E
```

During fitting, local quantile spacings weight the threshold associations used to learn nine spectral directions. A non-crossing regression model then fits the residual quantiles with a weighted pinball loss. During prediction, the projection and regression coefficients stay fixed. The history and coverage feedback update after each observation.

## Quick start

Use a fresh Python 3.11 environment. The core requires NumPy and PyTorch and runs on a CPU.

```bash
git clone https://github.com/zxypa/QGSP.git
cd QGSP
pip install -r requirements.txt
python demo.py
```

The [demo](demo.py) generates a seasonal series with time-varying noise using a fixed seed. It fits on 1,800 forecast errors, uses 200 steps for coverage feedback, and scores 1,000 intervals. It prints target coverage, empirical coverage, mean interval width, and the Winkler score. No external data is needed.

## Reproduce a benchmark

Start with Exchange–GRU (E07). Run these commands from the repository root.

```bash
pip install -r benchmarks/requirements.txt
python -m benchmarks.run --scenario E07 --download
```

The runner retrieves two files from a pinned ResCP revision, verifies their SHA-256 checksums, and reads them in memory. It fits QGSP and evaluates the official test window. The point forecaster is already trained. Replace `E07` with any ID below to run another scenario.

| Dataset | Target | Series | GRU | ARIMA | Transformer |
| --- | --- | ---: | :---: | :---: | :---: |
| Solar | Diffuse horizontal irradiance | 50 | E01 | E02 | E03 |
| Beijing | PM10 concentration | 12 | E04 | E05 | E06 |
| Exchange | Exchange rates | 8 | E07 | E08 | E09 |
| ACEA | Electricity consumption in Rome | 1 | E10 | E11 | E12 |

See the [reproduction guide](docs/reproduction.md) for offline use, split sizes, masks, history lengths and metric definitions. This release covers the main QGSP evaluation at 90% target coverage. Comparative baselines, ablations and parameter searches are outside its scope.

## Use your own forecasts

Pass the initial signed errors to `fit`. For each new time step, call `predict` using the point forecast and call `update` after the observation arrives.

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

Replace `y` and `forecast` with aligned arrays of shape `(time,)` or `(time, series)`. Each prediction returns two arrays with one endpoint per series. Supply optional extra lags with `QGSP(history=32, extra_lags=(49, 112))`.

The optional Boolean `mask` in `fit` or `update` controls training targets or feedback. Finite errors still enter the history. Use `NaN` for unavailable values so their errors contribute zero to history and are excluded from supervision and feedback.

## Repository structure

| Path | Contents |
| --- | --- |
| [qgsp/](qgsp/) | Causal features, spectral projection, quantile regression and the online API |
| [configs/](configs/) | Fixed histories, test windows, upstream file locations and checksums |
| [benchmarks/](benchmarks/) | ResCP cache reader and single-scenario evaluation |
| [docs/](docs/) | Mathematical details and the evaluation protocol |
| [tests/](tests/) | Offline tests for training, feedback, time alignment and scoring |

Run the tests with `python -m unittest discover -s tests -v`.

## Data and license

The benchmark uses the forecast errors, observation masks and splits provided by Neglia, Cini, Bronstein and Bianchi in [Reservoir Conformal Prediction for Time Series Forecasting](https://github.com/RobertoNeglia/reservoir-conformal-prediction). Please cite ResCP and the original data providers when using their resources. The data and forecast artifacts remain with their upstream providers.

The MIT notice applies to portions derived from ResCP. Rights to the original QGSP implementation remain reserved. See [LICENSE](LICENSE).
