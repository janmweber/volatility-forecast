"""Exercise the daily walk-forward schedule, CLI, and out-of-sample QLIKE."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from numpy.typing import NDArray
from pandas.testing import assert_frame_equal
from typer.testing import CliRunner

from volfc import backtest
from volfc.cli import app
from volfc.models import VolModel


@pytest.fixture
def config(tmp_path: Path) -> tuple[Path, Path, dict[str, Any]]:
    """Use isolated test outputs and run the jobs in the current process."""
    path = tmp_path / "config.yaml"
    output = tmp_path / "results" / "backtest.parquet"
    settings = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    settings["backtest"].update(n_jobs=1, output_path=str(output), show_progress=False)
    return path, output, settings


@pytest.mark.parametrize("rolling_window", [None, 2])
def test_walk_forward_refits_and_updates_on_schedule(
    config: tuple[Path, Path, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    rolling_window: int | None,
) -> None:
    """Check which observations each model sees and match horizons at every date."""
    path, output, settings = config
    settings["backtest"].update(
        initial_train_days=3,
        refit_every=2,
        rolling_window=rolling_window,
        models=["tracking"],
    )
    settings["features"]["target_horizons"] = [1, 2]
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    dates = pd.bdate_range("2024-07-08", periods=7)
    observations = pd.DataFrame(
        {"variance_proxy": np.arange(1, 8, dtype=float)}, index=dates
    )
    fits, updates = [], []

    class TrackingModel(VolModel):
        """Record the available observations and expose their effect on the forecast."""

        def __init__(self, _config: Path) -> None:
            """Initialize an origin independent of the test observations."""
            self.latest = 0.0

        def fit(self, train_data: pd.DataFrame) -> None:
            """Record the refit window and store its last observation."""
            fits.append(train_data.index.tolist())
            self.latest = train_data["variance_proxy"].iloc[-1]

        def update(self, observed_data: pd.DataFrame) -> None:
            """Record the available span and move the state to its last observation."""
            super().update(observed_data)
            updates.append(observed_data.index.tolist())
            self.latest = observed_data["variance_proxy"].iloc[-1]

        def _forecast_path(self, horizon: int) -> NDArray[np.float64]:
            """Return a distinct value at every step from the current origin."""
            return self.latest + np.arange(1, horizon + 1, dtype=float)

    monkeypatch.setitem(backtest._MODELS, "tracking", TrackingModel)
    result = backtest.run_backtest(path, observations=observations)

    starts = [0, 0, 0] if rolling_window is None else [1, 3, 5]
    assert fits == [
        dates[start:end].tolist() for start, end in zip(starts, [3, 5, 7], strict=True)
    ]
    assert updates == [
        dates[0 if rolling_window is None else end - rolling_window : end].tolist()
        for end in [4, 6]
    ]
    assert result.columns.tolist() == [
        "date",
        "horizon",
        "model",
        "forecast",
        "realization",
    ]
    assert result["date"].tolist() == dates[2:].repeat(2).tolist()
    assert result["horizon"].tolist() == [1, 2] * 5
    assert result["forecast"].tolist() == [
        4.0,
        4.5,
        5.0,
        5.5,
        6.0,
        6.5,
        7.0,
        7.5,
        8.0,
        8.5,
    ]
    np.testing.assert_allclose(
        result["realization"],
        [4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, np.nan, np.nan, np.nan],
    )
    assert_frame_equal(pd.read_parquet(output), result)


def test_backtest_command_loads_market_data_and_writes_parquet(
    config: tuple[Path, Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Drive the Typer subcommand from a config through to the saved forecast rows."""
    path, output, settings = config
    settings["data"].update(start="2024-07-08", end="2024-07-13")
    settings["backtest"].update(initial_train_days=2, refit_every=2, models=["naive"])
    settings["features"]["target_horizons"] = [1, 2]
    settings["models"]["naive"]["window"] = 2
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    dates = pd.bdate_range("2024-07-08", periods=5)
    prices = pd.DataFrame(
        {"Open": 100.0, "High": [103, 105, 107, 104, 106], "Low": 98.0, "Close": 101.0},
        index=dates,
    )
    vix = pd.DataFrame({"Close": [20.0, 21.0, 19.0, 18.0, 20.0]}, index=dates)

    def load_test_data(config_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Supply known aligned bars in place of a network download."""
        assert config_path == path
        return prices, vix

    monkeypatch.setattr(backtest, "load_market_data", load_test_data)
    invocation = CliRunner().invoke(app, ["backtest", "--config", str(path)])

    assert invocation.exit_code == 0, invocation.output
    assert "Saved 8 walk-forward forecast rows" in invocation.output
    result = pd.read_parquet(output)
    assert len(result) == 8
    assert (result["forecast"] > 0).all()
    assert result["date"].min() == dates[1]
    assert result.attrs["experiment"]["features"] == settings["features"]
    np.testing.assert_array_equal(result.benchmark_close, result.date.map(vix.Close))


def test_proxy_and_return_cover_the_same_session(
    config: tuple[Path, Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Isolate a pure overnight jump and keep a missing boundary session in the calendar."""
    path, _, settings = config
    data = settings["data"] | {"start": "2024-07-08", "end": "2024-07-12"}
    dates = pd.bdate_range("2024-07-09", periods=3)
    closes = pd.Series([100.0, 130.0, 130.0], index=dates)
    prices = pd.DataFrame(
        {"Open": closes, "Close": closes, "High": closes + 1, "Low": closes - 1}
    )
    monkeypatch.setattr(backtest, "load_market_data", lambda _: (prices, prices))
    for proxy in ("garman_klass", "parkinson", "squared_return"):
        obs = backtest._market_observations(path, proxy, data)
        assert pd.isna(obs.log_return.iloc[0])
        assert obs.index[0] == pd.Timestamp("2024-07-08")
        expected = np.log(1.3) if proxy == "squared_return" else 0
        assert obs.log_return.loc[dates[1]] == pytest.approx(expected)


def test_all_models_ignore_future_observations(
    config: tuple[Path, Path, dict[str, Any]],
) -> None:
    """Shocking future prices and VIX can change labels but never an earlier forecast."""
    path, _, settings = config
    settings["backtest"].update(initial_train_days=200, refit_every=5)
    settings["features"]["target_horizons"] = [1, 3]
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2015-01-02", periods=210)
    r = rng.standard_t(6, len(dates)) * 0.01
    obs = pd.DataFrame(
        {"log_return": r, "variance_proxy": r * r, "vix_level": 20 + 100 * abs(r)},
        index=dates,
    )
    original = backtest.run_backtest(path, observations=obs)
    cutoff = dates[-3]
    obs.loc[obs.index > cutoff] *= 2
    changed = backtest.run_backtest(path, observations=obs)
    early = original.date <= cutoff
    assert_frame_equal(
        original.loc[early].drop(columns="realization"),
        changed.loc[early].drop(columns="realization"),
        check_exact=True,
    )
    assert not original.loc[early, "realization"].equals(
        changed.loc[early, "realization"]
    )


def test_garch_beats_naive_on_simulated_returns(
    config: tuple[Path, Path, dict[str, Any]],
) -> None:
    """Compare walk-forward QLIKE on returns simulated from known GARCH(1,1) parameters."""
    path, _, settings = config
    settings["backtest"]["models"] = ["naive", "garch"]
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    omega, alpha, beta = 0.000002, 0.18, 0.79
    degrees_of_freedom = 8
    rng = np.random.default_rng(523)
    innovations = rng.standard_t(degrees_of_freedom, size=2_000)
    innovations *= np.sqrt((degrees_of_freedom - 2) / degrees_of_freedom)
    returns = np.empty_like(innovations)
    variance = omega / (1 - alpha - beta)
    for i, innovation in enumerate(innovations):
        returns[i] = np.sqrt(variance) * innovation
        variance = omega + alpha * returns[i] ** 2 + beta * variance

    observations = pd.DataFrame(
        {"log_return": returns, "variance_proxy": returns**2},
        index=pd.bdate_range("2005-01-03", periods=len(returns)),
    )
    result = backtest.run_backtest(path, observations=observations).dropna(
        subset=["realization"]
    )
    # This QLIKE form omits a realization-only term that cancels in paired comparisons.
    loss = np.log(result["forecast"]) + result["realization"] / result["forecast"]
    scores = loss.groupby([result["model"], result["horizon"]]).mean().unstack("model")

    assert (scores["garch"] < scores["naive"]).all(), scores
