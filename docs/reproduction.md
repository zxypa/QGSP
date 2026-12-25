# Reproducing the QGSP benchmark

The evaluation starts from the signed errors of fixed point predictors. You need their residuals, target masks and calibration/test indices. The runner retrieves these directly from [the ResCP repository at revision 1d8e560](https://github.com/RobertoNeglia/reservoir-conformal-prediction/tree/1d8e560b77890ee1fc7acad591d33b7b3e4b694f/reservoir_conformal_prediction/logs/base). No raw datasets, base-model checkpoints or ResCP training environment are required.

## 1. Prepare the environment

From the QGSP repository root, use a fresh Python 3.11 environment and install the benchmark dependencies.

```bash
pip install -r benchmarks/requirements.txt
python -m unittest discover -s tests -v
```

The benchmark requirements include the core dependencies and h5py. The tests use synthetic inputs and require no network connection. The runner uses four PyTorch CPU threads. The Solar scenarios have the largest feature matrices and require several GB of available memory.

## 2. Verify the inputs and run one scenario

For Exchange–GRU, check the inputs before fitting.

```bash
python -m benchmarks.run --scenario E07 --download --check-only
```

The check should identify 1,000 warm steps, 1,473 test steps and 11,784 valid test observations. Then run the full QGSP evaluation for this scenario.

```bash
python -m benchmarks.run --scenario E07 --download
```

Each invocation fetches only `residuals.h5` and `indices.npz` for the requested run, verifies both checksums, and processes them in memory. The script prints the sample counts, target coverage, empirical coverage, mean width and Winkler score. Numerical libraries and thread scheduling can cause small floating-point differences.

### Offline alternative

If you already have the ResCP files, use the directory containing `reservoir_conformal_prediction/` as the root. To prepare a separate checkout at the pinned revision, run the following commands while online.

```bash
git clone --filter=blob:none --sparse https://github.com/RobertoNeglia/reservoir-conformal-prediction.git ../ResCP
git -C ../ResCP checkout 1d8e560b77890ee1fc7acad591d33b7b3e4b694f
git -C ../ResCP sparse-checkout set reservoir_conformal_prediction/logs/base/exchange/rnn
```

The following command then reads only local files.

```bash
python -m benchmarks.run --scenario E07 --rescp-root ../ResCP
```

For a different scenario, include the corresponding `directory` from [scenarios.json](../configs/scenarios.json) in the checkout. The upstream folder name `rnn` denotes GRU. A checksum error indicates that the local files differ from the pinned inputs. Check the revision and paths before comparing results.

## 3. Match the experiment settings

Each row describes one fixed point forecaster. The warm length counts time steps. The test range is zero-based and half-open on the local timeline beginning at `offset`. Test steps count eligible indices, so a range with gaps can be longer than its step count. Valid pairs count individual series at eligible times after masking.

| ID | Dataset | Forecaster | Warm | History | Extra lags | Test range | Test steps | Valid pairs |
| --- | --- | --- | ---: | ---: | --- | --- | ---: | ---: |
| E01 | Solar | GRU | 3,900 | 192 | — | [8408, 13640) | 5,232 | 261,600 |
| E02 | Solar | ARIMA | 1,500 | 192 | — | [8416, 13675) | 5,259 | 262,950 |
| E03 | Solar | Transformer | 5,522 | 192 | — | [8408, 13640) | 5,232 | 261,600 |
| E04 | Beijing | GRU | 3,200 | 32 | — | [11211, 18195) | 6,984 | 82,493 |
| E05 | Beijing | ARIMA | 3,800 | 32 | — | [11219, 18230) | 7,011 | 84,132 |
| E06 | Beijing | Transformer | 8,045 | 32 | — | [11211, 18195) | 6,984 | 82,493 |
| E07 | Exchange | GRU | 1,000 | 96 | 112, 119 | [2415, 3888) | 1,473 | 11,784 |
| E08 | Exchange | ARIMA | 1,000 | 48 | — | [2416, 3932) | 1,515 | 12,120 |
| E09 | Exchange | Transformer | 1,000 | 32 | 49, 112 | [2415, 3888) | 1,473 | 11,784 |
| E10 | ACEA | GRU | 1,000 | 32 | 144, 148 | [43948, 71415) | 27,461 | 27,461 |
| E11 | ACEA | ARIMA | 1,000 | 32 | 137, 141 | [43950, 71423) | 27,472 | 27,472 |
| E12 | ACEA | Transformer | 3,000 | 32 | 140, 144 | [43948, 71415) | 27,461 | 27,461 |

The [machine-readable configuration](../configs/scenarios.json) freezes these choices. To rerun one row, change the scenario ID in the command above. The runner performs a single fit using the selected settings.

### How the history settings were selected

The contiguous history length was chosen within the warm block. Candidate lengths were 32, 48, 96 and 192. For warm length $T$ and $N$ series, eligibility required $(T-L)N/(2L+8)\geq 12$. Training prefixes of 55%, 70% and 85% were each followed by a 15% validation block. Validation metrics were pooled over valid pairs. A longer window replaced the default length 32 only when the best longer candidate improved the Winkler score and attained at least 87% validation coverage.

Extra lags were selected from the warm residual autocorrelations beyond the contiguous window, between lags 49 and 192. The two half-window median autocorrelation profiles had to correlate by at least 0.5. Candidates needed absolute median autocorrelation of at least $4/\sqrt{n_{\mathrm{med}}}$, with $n_{\mathrm{med}}$ the median valid count, and an $R^2$ of at most 0.8 when regressed on existing features. At most two lags were retained, separated by at least four steps.

## 4. Reconstruct the timeline

[The reader](../benchmarks/rescp.py) uses the signed errors in the HDF5 `input` block and the Boolean flags in `target_mask`. The HDF5 `target` block also contains residuals. It does not supply the original observations.

1. Match the residual and mask timestamps and series names. Sort the names by their uppercase representation. This preserves the series order used in the time-major training rows.
2. Keep a calibration or test index $i$ when its input exists and its target at $i+1+\mathrm{delay}$ exists. The delay is 0 for Solar and Beijing, 7 for Exchange and 6 for ACEA. Use the second retained calibration index as the local origin.
3. Restore every calendar position through the end of the test window. Put zero errors and invalid flags at gaps. Dropping gaps would shift the lagged features.
4. Fit scales, standardization, spectral directions and quantile regression using only the initial warm block. Then advance the error history up to the start of calibration, keeping coverage feedback fixed.
5. Start adaptive feedback at 90% nominal coverage 200 steps before the test window. At each step predict first, then incorporate valid observations. Accumulate scores only on the designated test indices.

**Mask convention.** In the warm block every finite cached residual is eligible for fitting. In Beijing this can include errors based on forward-filled targets. After the warm block, the upstream observation mask and finiteness determine eligibility for feedback and scores. Finite masked errors remain in the history. There is no full-series residual clipping. The [method](method.md) describes the internal clipping applied to normalized features and training targets.

## 5. Interpret the scores

[The evaluator](../benchmarks/run.py) operates in residual coordinates. For point forecast $p$, response $y$ and interval $[p+a,p+b]$, testing whether $y$ lies inside the interval is equivalent to testing whether $y-p$ lies in $[a,b]$. Subtracting $p$ preserves the width and both Winkler penalties. This lets the runner compute all three metrics without downloading the original observations. To obtain interval endpoints on the original scale, pass real point forecasts to [QGSP.predict](../qgsp/model.py).

Empirical coverage and mean width pool all valid time–series pairs. The Winkler score adds 20 times the distance outside the interval to its width at the 90% target. Lower scores are better within the same dataset and units. Coverage feedback uses the fraction of misses at each step and skips steps without valid observations.

This protocol evaluates QGSP conditional on the published point forecasts. It does not retrain or independently audit those forecasts. The target concerns pooled coverage and provides no per-series guarantee.
