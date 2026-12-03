"""Verify variance formulas and the timing of predictors and targets."""

from math import log
from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from volfc.features import (
    build_features,
    forward_variance_targets,
    har_features,
    log_returns,
    variance_proxies,
)


def test_log_returns_and_variance_formulas() -> None:
    """Match hand-calculated close-to-close and intraday estimates."""
    prices = pd.DataFrame(
        {"Open": [99, 108], "High": [110, 125], "Low": [90, 95], "Close": [100, 115]},
        index=pd.date_range("2024-07-08", periods=2, name="Date"),
    )
    returns = log_returns(prices["Close"])
    variance = variance_proxies(prices)
    close_return = log(115 / 100)
    intraday_range = log(125 / 95)
    open_to_close = log(115 / 108)

    assert pd.isna(returns.iloc[0])
    assert returns.iloc[1] == pytest.approx(close_return)
    assert pd.isna(variance["squared_return"].iloc[0])
    assert variance["squared_return"].iloc[1] == pytest.approx(close_return**2)
    assert variance["parkinson"].iloc[1] == pytest.approx(
        intraday_range**2 / (4 * log(2))
    )
    assert variance["garman_klass"].iloc[1] == pytest.approx(
        0.5 * intraday_range**2 - (2 * log(2) - 1) * open_to_close**2
    )
    assert variance.iloc[0][["parkinson", "garman_klass"]].notna().all()
    assert variance.index.equals(prices.index)


def test_variance_proxies_preserve_missing_prices() -> None:
    """Invalid prices invalidate only the proxies that use them."""
    prices = pd.DataFrame(
        {
            "Open": [100, 0, 100, 100],
            "High": [110, 110, float("nan"), 110],
            "Low": [90, 90, 90, float("inf")],
            "Close": [100, 0, 105, 106],
        }
    )

    variance = variance_proxies(prices)

    assert variance["squared_return"].iloc[:3].isna().all()
    assert variance["squared_return"].iloc[3] == pytest.approx(log(106 / 105) ** 2)
    assert pd.notna(variance["parkinson"].iloc[1])
    assert variance["parkinson"].iloc[2:].isna().all()
    assert variance["garman_klass"].iloc[1:].isna().all()


def test_inconsistent_prices_cannot_become_variance_targets() -> None:
    """Inverted ranges and closes outside the bar invalidate range estimates."""
    bars = pd.DataFrame(
        {
            "Open": 100.0,
            "Close": [101.0, 110.0, 101.0],
            "High": [102.0, 102.0, 99.0],
            "Low": [99.0, 99.0, 100.0],
        }
    )
    proxies = variance_proxies(bars)
    assert proxies.iloc[1:][["parkinson", "garman_klass"]].isna().all().all()
    assert proxies.squared_return.iloc[1:].notna().all()


def test_har_and_target_window_alignment() -> None:
    """Check right-aligned HAR windows and forward targets with no overlap at t."""
    variance = pd.Series([1.0, 2.0, 4.0, 8.0, 16.0])
    missing = float("nan")

    assert_frame_equal(
        har_features(variance, [1, 2]),
        pd.DataFrame({"har_1": variance, "har_2": [missing, 1.5, 3.0, 6.0, 12.0]}),
    )
    assert_frame_equal(
        forward_variance_targets(variance, [1, 2]),
        pd.DataFrame(
            {
                "target_1": [2.0, 4.0, 8.0, 16.0, missing],
                "target_2": [3.0, 6.0, 12.0, missing, missing],
            }
        ),
    )


def test_har_and_targets_require_complete_windows() -> None:
    """Leave mean values undefined when a session within the window is missing."""
    variance = pd.Series([1.0, 2.0, float("nan"), 8.0, 16.0])

    assert har_features(variance, [2])["har_2"].isna().tolist() == [
        True,
        False,
        True,
        True,
        False,
    ]
    assert forward_variance_targets(variance, [2])["target_2"].isna().tolist() == [
        True,
        True,
        False,
        True,
        True,
    ]


def test_features_do_not_change_when_future_prices_change() -> None:
    """Change every future OHLC bar and compare all predictor rows through t."""
    close = pd.Series(
        range(100, 160), index=pd.bdate_range("2024-07-08", periods=60), dtype=float
    )
    prices = pd.DataFrame(
        {"Open": close - 1, "High": close + 2, "Low": close - 2, "Close": close}
    )
    t = prices.index[25]
    changed = prices.copy()
    changed.loc[changed.index > t] += pd.Series(
        {"Open": 5, "High": 30, "Low": -8, "Close": 7}
    )

    features, targets = build_features(prices)
    changed_features, changed_targets = build_features(changed)
    proxies = variance_proxies(prices)

    assert features.columns.tolist() == ["har_1", "har_5", "har_22"]
    assert features.loc[t].notna().all()
    assert features.loc[t, "har_1"] == pytest.approx(proxies.loc[t, "garman_klass"])
    assert_frame_equal(features.loc[:t], changed_features.loc[:t], check_exact=True)
    assert_frame_equal(
        proxies.loc[:t], variance_proxies(changed).loc[:t], check_exact=True
    )
    assert_series_equal(
        log_returns(prices["Close"]).loc[:t], log_returns(changed["Close"]).loc[:t]
    )
    assert targets.columns.tolist() == ["target_1", "target_5", "target_22"]
    assert (targets.loc[t] < changed_targets.loc[t]).all()


def test_build_features_reads_custom_settings(tmp_path: Path) -> None:
    """Use the configured proxy, target horizons, and HAR windows."""
    prices = pd.DataFrame(
        {"Open": 100, "High": [105, 110, 130], "Low": 90, "Close": 103}
    )
    config_path = tmp_path / "features.yaml"
    config_path.write_text(
        "features:\n  variance_proxy: parkinson\n  target_horizons: [2]\n  har_windows: [1, 3]\n",
        encoding="utf-8",
    )

    features, targets = build_features(prices, config_path)
    parkinson = variance_proxies(prices)["parkinson"]

    assert features.columns.tolist() == ["har_1", "har_3"]
    assert_series_equal(features["har_1"], parkinson.rename("har_1"))
    assert features["har_3"].iloc[2] == pytest.approx(parkinson.mean())
    assert targets.columns.tolist() == ["target_2"]
    assert targets["target_2"].iloc[0] == pytest.approx(parkinson.iloc[1:].mean())


@pytest.mark.parametrize("index", [[1, 0], [0, 0]])
def test_log_returns_requires_a_unique_chronological_index(index: list[int]) -> None:
    """Reject sets of observations for which a previous session is ambiguous."""
    with pytest.raises(ValueError, match="unique and in ascending order"):
        log_returns(pd.Series([100.0, 101.0], index=index))


@pytest.mark.parametrize("windows", [[], [0], [-1], [1, 1]])
def test_har_features_rejects_invalid_windows(windows: list[int]) -> None:
    """Reject nonpositive and repeated session counts, and empty windows."""
    with pytest.raises(ValueError, match="Session windows must be"):
        har_features(pd.Series([1.0, 2.0]), windows)
