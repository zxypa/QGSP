# Quantile-Guided Spectral Projection

QGSP fits an interval model around a fixed point forecaster. It learns which directions in past errors help predict whether the next error will fall below each of several thresholds. The projection and quantile model stay fixed after training. Only the residual history and a shared miscoverage level change online.

Follow the implementation from [history features](../qgsp/features.py) through [spectral projection](../qgsp/projection.py) and [quantile regression](../qgsp/quantiles.py) to the [online predictor](../qgsp/model.py).

## Residual history

For series $i$, let $r_{t,i}=y_{t,i}-\hat y_{t,i}$. Estimate $s_i$ from the 90th percentile of absolute errors in the initial training period (the warm period). If the scale is at most $10^{-8}$, use the warm standard deviation, then one if needed. The feature input and regression target use different clipping limits.

$$
x_{t,i}=\operatorname{clip}(r_{t,i}/s_i,-20,20),\qquad
u_{t,i}=\operatorname{clip}(r_{t,i}/s_i,-60,60).
$$

Each row for time $t$ contains $2L+8+2|\mathcal K|$ features, where $L$ is the contiguous history length and $\mathcal K$ lists additional lags.

| Features in column order | Latest input |
| --- | --- |
| Signed lags $1,\ldots,L$, followed by absolute lags | $t-1$ |
| Log exponentially weighted means of absolute inputs, with decays 0.94 and 0.70 | $t-1$ |
| Absolute means over 5 and 20 steps, then signed means over 5 and 20 steps | $t-2$ |
| Maximum absolute input over 10 steps and positive fraction over 20 steps minus 0.5 | $t-2$ |
| Signed and absolute input at each extra lag $k$ | $t-k$ |

The exponential means start at zero. Add $10^{-6}$ before taking their logarithms. Rolling windows truncate at the start, and unavailable long lags use the first input.

Standardize each column across series and warm times $t \ge L$ (zero-based), replacing standard deviations at most $10^{-8}$ with one. Clip standardized values to $[-12,12]$. Finite errors enter the history even when masked. Nonfinite errors contribute zero to the history and are ineligible as targets. Apply the target mask after standardization.

## Threshold associations and spectral projection

Let $X$ contain $n$ valid warm rows $X_j^\top$ with $p$ columns and targets $u_j$. The grid has $K=13$ levels.

$$
\mathcal T=(0.005,0.01,0.02,0.05,0.10,0.25,0.50,0.75,0.90,0.95,0.98,0.99,0.995).
$$

At each level $\tau$, estimate the pooled empirical quantile $q_\tau$. Center the threshold indicators by their observed mean to account for ties.

$$
b_{j\tau}=\mathbf{1}\{u_j\le q_\tau\},\qquad
c_\tau=\frac{1}{n}\sum_j X_j(b_{j\tau}-\bar b_\tau).
$$

Estimate density from the spacing of sorted targets $u_{(0)},\ldots,u_{(n-1)}$. Set $k=\mathrm{round}((n-1)\tau)$, $m=\max(1,\mathrm{round}(0.02n))$, $a=\max(0,k-m)$ and $b=\min(n-1,k+m)$.

$$
\hat f_\tau=\max\left(10^{-12},
\frac{(b-a)/n}{\max(u_{(b)}-u_{(a)},10^{-12})}\right).
$$

Wider spacings receive more weight through the inverse density. Whiten each association using the regularized second moment.

$$
S=X^\top X/n,\qquad
\epsilon=10^{-3}\max(\operatorname{tr}(S)/p,10^{-12}),\qquad
W=(S+\epsilon I)^{-1/2}.
$$

$$
M=\sum_{\tau\in\mathcal T}\frac{(Wc_\tau)(Wc_\tau)^\top}{\hat f_\tau}.
$$

Let $V_9$ contain the nine leading eigenvectors of the symmetric matrix $M$. Form $B=WV_9$ and divide each column by the warm standard deviation of the corresponding coordinate in $XB$, using one for scales at most $10^{-12}$. The projected state is $z_j=\operatorname{clip}(B^\top X_j,-8,8)$.

## Non-crossing quantile regression

Series-specific intercepts and shared slopes define the first quantile and each subsequent positive increment.

$$
Q_{i,1}(z)=b_{i,1}+a_1^\top z,
$$

$$
Q_{i,k}(z)=Q_{i,k-1}(z)+\operatorname{softplus}
\left(\operatorname{clip}(b_{i,k}+a_k^\top z,-20,20)\right).
$$

Initialize intercepts from per-series empirical quantiles and slopes at zero. If a series has fewer than 30 valid warm targets, its initialization uses the complete warm sequence. Fit on all valid rows, using 60,000 evenly spaced rows in time-major order when the count exceeds that limit. For the selected rows $J$, minimize the weighted pinball loss with a slope penalty.

$$
\mathcal L=\frac{1}{|J|}\sum_{j\in J}\sum_{k=1}^K
w_k\,\rho_{\tau_k}(u_j-Q_{i(j),k}(z_j))
+10^{-6}\sum_{k=1}^K\|a_k\|_2^2.
$$

Here $\rho_\tau(e)=e(\tau-\mathbf{1}\{e<0\})$. Every level receives weight $0.5/K$, and the 0.05 and 0.95 levels each receive an additional 0.25. These endpoint weights apply only to regression.

Run 300 Adam steps at learning rate 0.03 with gradient norm capped at 5. Then run up to 60 L-BFGS iterations with history size 20 and a strong Wolfe line search. Each closure clears gradients, recomputes the loss and backpropagates at the current parameters.

## Online intervals and evaluation

Start at $\alpha_0=0.10$. Before observing the outcome, interpolate the fitted quantiles linearly at the two requested levels. Outside the grid, extend the nearest boundary segment linearly.

$$
[\ell_{t,i},h_{t,i}]=\hat y_{t,i}+s_i
[Q_i(\alpha_t/2\mid z_{t,i}), Q_i(1-\alpha_t/2\mid z_{t,i})].
$$

After observing the outcome, let $e_t$ be the fraction of valid series missed at this step. Update the shared level, then append the error to history. When no series is valid, advance the history and leave the level unchanged.

$$
\alpha_{t+1}=\operatorname{clip}\bigl(\alpha_t+0.01(\alpha_0-e_t),0.005,0.4\bigr).
$$

Report coverage, mean width and mean Winkler score over the same valid time–series pairs. Coverage counts both endpoints as covered. The score uses the fixed nominal miscoverage.

$$
S_{\alpha_0}(\ell,h;y)=h-\ell+\frac{2}{\alpha_0}
\left[\max(\ell-y,0)+\max(y-h,0)\right].
$$

Feedback gives each valid time step one update, while pooled metrics give each valid pair equal weight. These differ when series availability changes. Clipping and pooled adaptation preclude interpreting the target as a guarantee for every series or time step.
