"""Exercise the daily data loader without contacting Yahoo Finance."""

import logging
from datetime import date
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from volfc import data


@pytest.fixture
def daily_prices() -> pd.DataFrame:
    """Return OHLC rows around the U.S. Independence Day holiday and weekend."""
    return pd.DataFrame(
        {"Open": 100.0, "High": 102.0, "Low": 99.0, "Close": 101.0},
        index=pd.DatetimeIndex(["2024-07-03", "2024-07-05", "2024-07-08"], name="Date"),
    )


def test_load_prices_reuses_parquet_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    daily_prices: pd.DataFrame,
) -> None:
    """Download once, persist only OHLC, and read the same frame on a cache hit."""
    monkeypatch.chdir(tmp_path)
    download = Mock(return_value=daily_prices.assign(Volume=1000))
    monkeypatch.setattr(data.yf, "download", download)

    first = data.load_prices("spy", "2024-07-03", "2024-07-09")
    second = data.load_prices("SPY", date(2024, 7, 3), date(2024, 7, 9))

    cache_path = Path("data/raw/SPY_2024-07-03_2024-07-09.parquet")
    assert_frame_equal(first, daily_prices)
    assert_frame_equal(second, daily_prices)
    assert_frame_equal(pd.read_parquet(cache_path), daily_prices)
    download.assert_called_once_with(
        "SPY",
        start="2024-07-03",
        end="2024-07-09",
        interval="1d",
        auto_adjust=True,
        ignore_tz=True,
        keepna=True,
        multi_level_index=False,
        progress=False,
    )
    assert not caplog.records


def test_load_prices_warns_about_bad_rows_and_missing_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Warn on bad data while preserving the original values and duplicate rows."""
    prices = pd.DataFrame(
        {
            "Open": [0.0, 100.0],
            "High": [102.0, 102.0],
            "Low": 99.0,
            "Close": [None, 101.0],
        },
        index=pd.DatetimeIndex(["2024-07-05", "2024-07-05"], name="Date"),
    )
    download = Mock(return_value=prices)
    monkeypatch.setattr(data.yf, "download", download)

    messages = [
        "SPY: missing 2 trading session(s): 2024-07-03, 2024-07-08",
        "SPY: found 2 row(s) with duplicate dates",
        "SPY: found 1 row(s) with zero OHLC prices",
        "SPY: found 1 row(s) with missing OHLC prices",
    ]
    with caplog.at_level(logging.WARNING, logger=data.__name__):
        for _ in range(2):
            caplog.clear()
            loaded = data.load_prices(
                "SPY", "2024-07-03", "2024-07-09", cache_dir=tmp_path
            )
            assert_frame_equal(loaded, prices)
            assert caplog.messages == messages

    download.assert_called_once()


def test_load_prices_does_not_cache_empty_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, daily_prices: pd.DataFrame
) -> None:
    """Retry downloads when the provider previously returned an empty frame."""
    download = Mock(side_effect=[pd.DataFrame(), daily_prices])
    monkeypatch.setattr(data.yf, "download", download)

    with pytest.raises(RuntimeError, match="No daily OHLC data returned for SPY"):
        data.load_prices("SPY", "2024-07-03", "2024-07-09", cache_dir=tmp_path)

    assert not list(tmp_path.iterdir())
    assert_frame_equal(
        data.load_prices("SPY", "2024-07-03", "2024-07-09", cache_dir=tmp_path),
        daily_prices,
    )
    assert download.call_count == 2


def test_invalid_bars_are_reported(
    daily_prices: pd.DataFrame, caplog: pytest.LogCaptureFixture
) -> None:
    """Keep corrupted source rows visible even when their range targets are masked."""
    daily_prices.iloc[0, 0] = float("inf")
    daily_prices.iloc[1, 0] = 120
    data._validate_prices(
        daily_prices, "SPY", date(2024, 7, 3), date(2024, 7, 9), "NYSE"
    )
    assert any("inconsistent OHLC ranges" in msg for msg in caplog.messages)
    assert any("negative or infinite" in msg for msg in caplog.messages)


def test_load_market_data_downloads_and_caches_both_series(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, daily_prices: pd.DataFrame
) -> None:
    """Load both configured tickers over the same dates with independent caches."""
    monkeypatch.chdir(tmp_path)
    config_path = Path("configs/default.yaml")
    config_path.parent.mkdir()
    config_path.write_text(
        """\
data:
  ticker: SPY
  benchmark_ticker: "^VIX"
  start: "2024-07-03"
  end: "2024-07-09"
  cache_dir: custom-cache
  calendar: NYSE
  benchmark_calendar: CBOE_Index_Options
""",
        encoding="utf-8",
    )
    benchmark = daily_prices / 10
    download = Mock(side_effect=[daily_prices, benchmark])
    monkeypatch.setattr(data.yf, "download", download)

    for _ in range(2):
        prices, vix = data.load_market_data()
        assert_frame_equal(prices, daily_prices)
        assert_frame_equal(vix, benchmark)

    assert [call.args for call in download.call_args_list] == [("SPY",), ("^VIX",)]
    assert sorted(path.name for path in Path("custom-cache").glob("*.parquet")) == [
        "%5EVIX_2024-07-03_2024-07-09.parquet",
        "SPY_2024-07-03_2024-07-09.parquet",
    ]
