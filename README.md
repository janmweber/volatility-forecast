# Forecasting SPY trading-session variance

## Motivation

A risk forecast used after today's close has to say how much uncertainty to expect over the next day, week or month. This experiment asks whether price ranges, options data and nonlinear models improve on a return-based GARCH(1,1) forecast. The unit of comparison is the **average daily variance** over the next 1, 5 or 22 NYSE sessions. A linear HAR-X model and LightGBM use the same inputs so that the comparison between them holds information availability constant.

## Data and forecast timing

The default experiment uses SPY adjusted daily open, high, low and close from Yahoo Finance via `yfinance` (`auto_adjust=True`), from 2005-01-01 inclusive to 2026-01-01 exclusive. It aligns the Cboe VIX close to the same NYSE date. Each forecast is issued **after both closes have become available**. A strategy trading at the SPY closing auction would need an earlier VIX observation and a different backtest. The loader caches Parquet files under `data/raw/` and logs anomalous bars. A missing session retains its position in the exchange calendar. Inputs are never filled with later observations.

The 22-session VIX figure compares levels at the forecast origin. VIX is already in annualized percentage points. It reflects 30 calendar days of SPX option-implied risk, including overnight exposure and a variance risk premium. SPY session variance measures a different exposure. [Cboe methodology](https://cdn.cboe.com/resources/indices/Volatility_Index_Methodology_Cboe_Volatility_Index.pdf)

## Methodology

Let $r_t^{cc}=\log(C_t/C_{t-1})$, $r_t^{oc}=\log(C_t/O_t)$ and $R_t=\log(H_t/L_t)$. Three daily proxy choices are available. [Parkinson (1980)](https://doi.org/10.1086/296071) · [Garman and Klass (1980)](https://doi.org/10.1086/296072)

| Proxy $v_t$ | Daily variance | Return used by EWMA, GARCH, GJR and the sign feature |
|---|---|---|
| Squared return | $(r_t^{cc})^2$ | Close to close |
| Parkinson | $R_t^2/(4\log 2)$ | Open to close |
| Garman–Klass (default) | $\tfrac12 R_t^2-(2\log 2-1)(r_t^{oc})^2$ | Open to close |

At origin $t$, the predictors include trailing means $x_{t,w}=w^{-1}\sum_{i=0}^{w-1}v_{t-i}$ for $w\in\{1,5,22\}$. The realization is $y_{t,h}=h^{-1}\sum_{k=1}^{h}v_{t+k}$. Each model forecasts $f_{t,h}$ in squared decimal return units per session. Figures display $100\sqrt{252 f_{t,h}}$ and apply the same transformation to $y_{t,h}$. Forecasts at the end of the dataset retain an unknown realization until all $h$ outcomes are observed.

| Model | Specification |
|---|---|
| Naive | Trailing 22-session mean of the proxy, held flat over the forecast horizon. |
| EWMA | $s_{t+1}=0.94s_t+0.06r_t^2$, seeded with the first squared return in the window. |
| GARCH and GJR-GARCH | $s_{t+1}=\omega+\alpha r_t^2+\gamma \mathbf{1}_{r_t<0}r_t^2+\beta s_t$, with $\gamma=0$ for GARCH. Zero conditional mean and standardized Student-t innovations. Fits use $100r_t$. Analytic variance paths are divided by $100^2$ before averaging over the horizon. |
| HAR | OLS of $v_{s+k}$ on an intercept and the three trailing proxy means at $s$, separately for each lead $k$. The optional log specification multiplies each exponentiated prediction by the mean exponentiated training residual for that lead. [Corsi (2009)](https://doi.org/10.1093/jjfinec/nbp001) · [Duan (1983)](https://doi.org/10.1080/01621459.1983.10478017) |
| HAR-X and LightGBM | The same three HAR means, sign of the session return and VIX close. HAR-X adds these covariates to OLS. LightGBM fits a regression tree ensemble per lead with fixed settings. Both use the same eligible training rows at each lead. Direct models floor daily forecasts before averaging. |

The first forecast follows 1,000 sessions. Parameters are re-estimated every 22 sessions on an expanding window. The optional rolling window limits the observations supplied at every origin. Between refits, models update their predictors or volatility state. At a refit on $t$, a lead-$k$ regression can use a row from $s$ only when $s+k\leq t$. Hyperparameters come from the configuration file. The walk-forward loop performs no test-set tuning. [Default configuration](configs/default.yaml)

### Evaluation

All models within a horizon are scored on the same dates. MSE averages $(y-f)^2$. Normalized QLIKE averages $y/f-\log(y/f)-1$. Relative loss is the candidate's mean loss divided by GARCH's mean loss. Values below one favor the candidate. With a zero realization, normalized QLIKE levels and ratios are undefined. Paired inference still includes that date using $\log f+y/f$, whose realization-only offset cancels in differences. Robust rankings under proxy noise require conditional unbiasedness of the proxy. [Patton (2011)](https://public.econ.duke.edu/~ap172/Patton_vol_proxies_JoE_2011.pdf)

Diebold–Mariano tests use candidate minus GARCH loss, a two-sided normal reference and Bartlett Newey–West errors with $h-1$ lags for overlapping realizations. Holm adjustment covers every candidate, horizon and both losses jointly. Mincer–Zarnowitz regresses $y=a+bf+u$ and jointly tests $a=0,b=1$ with the same HAC bandwidth. Each optional 90% model confidence set uses a stationary bootstrap with 1,000 replications and mean block length 22, within one loss and horizon. An interior gap in the common sample leaves MCS inference undefined. [MCS implementation](https://arch.readthedocs.io/en/latest/multiple-comparison/generated/arch.bootstrap.MCS.html)

## Results from the latest SPY run

The default configuration produced 89,964 forecasts at 4,284 origins from 2008-12-19 through 2025-12-31. All seven models share 4,283 scored origins at one session, 4,279 at five and 4,262 at 22. Both columns for each horizon are mean losses relative to GARCH.

| Model     | 1d QLIKE   | 1d MSE   | 5d QLIKE   | 5d MSE   | 22d QLIKE   | 22d MSE   |
|:----------|:-----------|:---------|:-----------|:---------|:------------|:----------|
| Naive     | 1.155      | 1.019    | 1.235      | 1.055    | 1.384       | 1.230     |
| EWMA      | 1.131      | 1.028    | 1.238      | 1.011    | 1.480       | 0.958     |
| GARCH     | 1.000      | 1.000    | 1.000      | 1.000    | 1.000       | 1.000     |
| GJR-GARCH | 0.964      | 0.925    | 0.993      | 0.873    | 1.026       | 0.821     |
| HAR       | 0.918      | 0.848    | 0.932      | 0.808    | 0.968       | 0.866     |
| HAR-X     | 7.468e+06  | 0.839    | 1.773e+06  | 0.808    | 1.026       | 0.921     |
| LightGBM  | 0.909      | 0.817    | 0.879      | 0.870    | 1.003       | 2.024     |

LightGBM reduced one-session QLIKE by 9.1% versus GARCH (two-sided Holm-adjusted DM p = 0.0042). Its five-session ratio was 0.879 (adjusted p = 0.134). At 22 sessions its QLIKE was close to GARCH and its MSE was about twice as large. These tests compare each candidate with GARCH. They do not establish a difference between the two best candidates.

HAR-X illustrates the cost of a near-zero variance forecast. Linear OLS in variance levels hit the configured daily floor of 1e-12 on 765 of its 4,283 scored one-session origins. Its one-session relative MSE was 0.839, while its relative QLIKE exceeded seven million. The table retains these forecasts and the original floor. The optional log-HAR specification would be a separate experiment.

The two input Parquet files used for this run have these SHA-256 fingerprints.

| Input | SHA-256 |
|---|---|
| SPY | dd43f14e3059252d71f1b010775aca22083ca57b8fa3ae491322600b9e14ba5f |
| ^VIX | e3382998c03eb9a4190339c1728c37d25f116e743821dc0ad240acff2853495d |

Figures for 2020 and 2022, the VIX comparison and full horizon-by-horizon tables with raw and adjusted DM p-values, calibration and MCS are in the [research report](reports/report.md).

## Limits

- **Measurement.** Each session contributes four daily prices. Garman–Klass approximates within-session variance under restrictive price-process assumptions. High-frequency realized variance could capture more of the trading path. Opening gaps, jumps and drift can change the interpretation.
- **Generality.** The experiment has one US equity ETF. Stress years were selected retrospectively for illustration. Model differences can depend on the asset, the proxy and the market regime.
- **Data vintage.** Yahoo provides a retrospective adjusted history without an as-of release archive. Same-day OHLC ratios cancel a common adjustment factor, but later vendor corrections can still change inputs. These forecasts assume final daily bars were available before the next trading session.
- **Inference.** Walk-forward scores describe this historical sample. The review used the same history to diagnose specification problems. The rerun supplies no independent confirmation on a fresh holdout. Holm covers the reported DM family only. Dependence from volatility persistence or repeated parameter estimation can extend beyond $h-1$. The VIX plot is descriptive and the project measures forecast accuracy, without a trading or execution simulation.

## How to run

Install Python 3.12 and uv, then run from the repository root. A first backtest needs network access to populate the price cache. Subsequent runs reuse the cached files.

```sh
uv sync --locked
uv run --locked volfc backtest --config configs/default.yaml
uv run --locked volfc metrics --config configs/default.yaml
uv run --locked volfc report --config configs/default.yaml
uv run --locked streamlit run app/streamlit_app.py
```

The forecast panel, including the benchmark close at each origin and the experiment settings in Parquet metadata, is saved to `results/backtest.parquet`. The metrics command writes `results/metrics_h*.csv`. The app computes scores from the selected forecast file and keeps full-period evaluation separate from the stress-year plots.

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest
```
