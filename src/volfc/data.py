"""Download, validate, and cache daily market data."""

import logging
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import yaml
import yfinance as yf

logger = logging.getLogger(__name__)
OHLC_COLUMNS = ["Open", "High", "Low", "Close"]


def invalid_range(prices: pd.DataFrame) -> pd.Series:
    """Flag inverted ranges or observed opens/closes outside the adjusted range.

    Allow one floating-point step when comparing independently adjusted prices.
    """
    high, low = prices["High"], prices["Low"]
    body = prices[["Open", "Close"]].where(prices[["Open", "Close"]].gt(0))
    return (
        high.lt(low)
        | body.max(axis=1).gt(np.nextafter(high, np.inf))
        | body.min(axis=1).lt(np.nextafter(low, -np.inf))
    )


def price_cache_path(
    ticker: str, start: str | date, end: str | date, cache_dir: Path
) -> Path:
    """Locate a cached daily price series for a ticker and half-open date range."""
    symbol = quote(ticker.strip().upper(), safe="")
    return (
        cache_dir
        / f"{symbol}_{date.fromisoformat(str(start))}_{date.fromisoformat(str(end))}.parquet"
    )


def load_prices(
    ticker: str,
    start: str | date,
    end: str | date,
    *,
    cache_dir: Path = Path("data/raw"),
    calendar: str = "NYSE",
) -> pd.DataFrame:
    """Return date-indexed adjusted daily OHLC for the half-open date range.

    Accept ISO date strings or date objects. Cache each ticker and date range
    separately. Log anomalies on both downloads and cache hits, preserving
    the original rows for inspection.
    """
    start_date = date.fromisoformat(str(start))
    end_date = date.fromisoformat(str(end))
    if start_date >= end_date:
        raise ValueError("start must be earlier than end")

    ticker = ticker.strip().upper()
    if not ticker:
        raise ValueError("ticker must not be empty")

    cache_path = price_cache_path(ticker, start_date, end_date, cache_dir)
    if cache_path.is_file():
        prices = pd.read_parquet(cache_path)
        _validate_prices(prices, ticker, start_date, end_date, calendar)
        return prices

    downloaded = yf.download(
        ticker,
        start=start_date.isoformat(),
        end=end_date.isoformat(),
        interval="1d",
        auto_adjust=True,
        ignore_tz=True,
        keepna=True,
        multi_level_index=False,
        progress=False,
    )
    if downloaded is None or downloaded.empty:
        raise RuntimeError(
            f"No daily OHLC data returned for {ticker} from {start_date} to {end_date}"
        )

    prices = downloaded.loc[:, OHLC_COLUMNS].sort_index(kind="stable")
    _validate_prices(prices, ticker, start_date, end_date, calendar)

    cache_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache_dir) as temporary_dir:
        temporary_path = Path(temporary_dir) / cache_path.name
        prices.to_parquet(temporary_path)
        temporary_path.replace(cache_path)

    return prices


def load_market_data(
    config_path: str | Path = Path("configs/default.yaml"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the configured underlying and implied-volatility benchmark in that order."""
    with Path(config_path).open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)["data"]

    start, end = config["start"], config["end"]
    cache_dir = Path(config["cache_dir"])
    prices = load_prices(
        config["ticker"], start, end, cache_dir=cache_dir, calendar=config["calendar"]
    )
    benchmark = load_prices(
        config["benchmark_ticker"],
        start,
        end,
        cache_dir=cache_dir,
        calendar=config["benchmark_calendar"],
    )
    return prices, benchmark


def _validate_prices(
    prices: pd.DataFrame, ticker: str, start: date, end: date, calendar: str
) -> None:
    """Warn about missing sessions, duplicate dates, and zero or missing OHLC values."""
    sessions = mcal.get_calendar(calendar).valid_days(
        start, end - timedelta(days=1), tz=None
    )
    missing = sessions.difference(prices.index)
    if len(missing):
        logger.warning(
            "%s: missing %d trading session(s): %s",
            ticker,
            len(missing),
            ", ".join(missing.strftime("%Y-%m-%d")),
        )

    duplicates = prices.index.duplicated(keep=False)
    if duplicates.any():
        logger.warning(
            "%s: found %d row(s) with duplicate dates", ticker, duplicates.sum()
        )

    if zero_rows := prices.eq(0).any(axis="columns").sum():
        logger.warning("%s: found %d row(s) with zero OHLC prices", ticker, zero_rows)

    if missing_rows := prices.isna().any(axis="columns").sum():
        logger.warning(
            "%s: found %d row(s) with missing OHLC prices", ticker, missing_rows
        )
    if bad := (prices.lt(0) | np.isinf(prices)).any(axis="columns").sum():
        logger.warning(
            "%s: found %d row(s) with negative or infinite prices", ticker, bad
        )
    if bad := invalid_range(prices).sum():
        logger.warning("%s: found %d inconsistent OHLC ranges", ticker, bad)
