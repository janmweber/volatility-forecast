"""Build daily variance proxies, HAR predictors, and forward variance targets."""

from collections.abc import Sequence
from math import log
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from volfc.data import OHLC_COLUMNS, invalid_range


def log_returns(close: pd.Series) -> pd.Series:
    """Return close-to-close log returns ln(C_t / C_{t-1}) on the original index.

    The first return and returns that require missing, nonpositive, or nonfinite
    closes are NaN.
    """
    _validate_index(close.index)
    return _log_prices(close).diff().rename("log_return")


def variance_proxies(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute daily variance proxies from ascending, date-indexed OHLC bars.

    Let O, H, L, C be the current open, high, low, and close. All logs are
    natural. The formulas give variance in squared log-return units per day.

    - Squared return = ln(C_t / C_{t-1})**2. Parkinson (1980), section V,
      describes the close-to-close estimator. https://doi.org/10.1086/296071
    - Parkinson = ln(H / L)**2 / (4 * ln(2)). Parkinson (1980), sections III and V.
      https://doi.org/10.1086/296071
    - Garman-Klass = 0.5 * ln(H / L)**2 - (2 * ln(2) - 1) * ln(C / O)**2.
      Garman and Klass (1980), eq. (19a). https://doi.org/10.1086/296072

    Missing, nonpositive, or nonfinite prices yield NaN in the proxies that
    require them. The range-based estimators use intraday prices.
    """
    squared_return = log_returns(prices["Close"]).pow(2)
    log_ohlc = _log_prices(prices.loc[:, OHLC_COLUMNS])
    squared_range = (
        (log_ohlc["High"] - log_ohlc["Low"]).pow(2).mask(invalid_range(prices))
    )
    squared_intraday_return = (log_ohlc["Close"] - log_ohlc["Open"]).pow(2)
    return pd.DataFrame(
        {
            "squared_return": squared_return,
            "parkinson": squared_range / (4 * log(2)),
            "garman_klass": 0.5 * squared_range
            - (2 * log(2) - 1) * squared_intraday_return,
        },
        index=prices.index,
    )


def har_features(variance: pd.Series, windows: Sequence[int]) -> pd.DataFrame:
    """Return `har_<window>` means over t-window+1 through t, including t.

    Each row represents one consecutive trading session. Incomplete windows
    yield NaN.
    """
    _validate_index(variance.index)
    _validate_windows(windows)
    return pd.DataFrame(
        {f"har_{window}": variance.rolling(window).mean() for window in windows},
        index=variance.index,
    )


def forward_variance_targets(
    variance: pd.Series, horizons: Sequence[int]
) -> pd.DataFrame:
    """Return `target_<horizon>` mean daily variance from t+1 through t+horizon.

    Each row represents one consecutive trading session. Incomplete windows
    yield NaN, including the final `horizon` rows of each target column.
    """
    _validate_index(variance.index)
    _validate_windows(horizons)
    return pd.DataFrame(
        {f"target_{h}": variance.rolling(h).mean().shift(-h) for h in horizons},
        index=variance.index,
    )


def build_features(
    prices: pd.DataFrame, config_path: str | Path = Path("configs/default.yaml")
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the configured HAR predictors and forward targets on the OHLC index.

    Call at the close of session t. `prices` must have one row per session in
    ascending order. Represent missing sessions with NaN OHLC rows.
    """
    with Path(config_path).open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)["features"]

    variance = variance_proxies(prices)[config["variance_proxy"]]
    return (
        har_features(variance, config["har_windows"]),
        forward_variance_targets(variance, config["target_horizons"]),
    )


def _log_prices[Prices: (pd.Series, pd.DataFrame)](prices: Prices) -> Prices:
    """Take natural logs of finite, positive prices and preserve missing values."""
    return np.log(prices.where(prices.gt(0) & np.isfinite(prices)))


def _validate_index(index: pd.Index) -> None:
    """Require a unique chronological index for positional differences and windows."""
    if not index.is_monotonic_increasing or not index.is_unique:
        raise ValueError("The session index must be unique and in ascending order")


def _validate_windows(windows: Sequence[int]) -> None:
    """Require distinct positive integer session counts."""
    if not windows or any(type(window) is not int or window < 1 for window in windows):
        raise ValueError("Session windows must be positive integers")
    if len(set(windows)) != len(windows):
        raise ValueError("Session windows must be unique")
