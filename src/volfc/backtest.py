"""Run and persist a walk-forward comparison of daily variance models."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import yaml
from joblib import Parallel, delayed
from tqdm import tqdm

from volfc.data import load_market_data
from volfc.features import (
    _validate_index,
    _validate_windows,
    forward_variance_targets,
    log_returns,
    variance_proxies,
)
from volfc.models import (
    EWMAModel,
    GARCHModel,
    GJRGARCHModel,
    HARModel,
    HARXModel,
    LGBMModel,
    NaiveModel,
    VolModel,
)
from volfc.models.base import _DEFAULT_CONFIG_PATH

_MODELS: dict[str, type[VolModel]] = {
    "naive": NaiveModel,
    "ewma": EWMAModel,
    "garch": GARCHModel,
    "gjr_garch": GJRGARCHModel,
    "har": HARModel,
    "harx": HARXModel,
    "lgbm": LGBMModel,
}


@dataclass(frozen=True)
class _BacktestSettings:
    """Configure the training schedule, model selection, and output."""

    initial_train_days: int
    refit_every: int
    rolling_window: int | None
    models: list[str]
    n_jobs: int
    show_progress: bool
    output_path: str

    def __post_init__(self) -> None:
        """Check the settings before loading data or launching model jobs."""
        windows = [self.initial_train_days, self.refit_every]
        if self.rolling_window is not None:
            windows.append(self.rolling_window)
        if any(type(window) is not int or window < 1 for window in windows):
            raise ValueError(
                "Training, refit, and rolling window lengths must be positive integers"
            )
        if not self.models or len(set(self.models)) != len(self.models):
            raise ValueError("Select at least one model and list each model once")
        if unknown := set(self.models).difference(_MODELS):
            raise ValueError(f"Unknown backtest models: {', '.join(sorted(unknown))}")
        if type(self.n_jobs) is not int or self.n_jobs == 0:
            raise ValueError("n_jobs must be a nonzero integer")


def run_backtest(
    config_path: str | Path = _DEFAULT_CONFIG_PATH,
    *,
    observations: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Run the configured models and write a Parquet result to the configured path.

    By default, load the configured market data. Alternatively, supply a frame
    of precomputed model observations with one row per consecutive trading
    session on a chronological DatetimeIndex. The date column is the forecast
    origin. Realizations remain NaN until a complete forward window is present.
    """
    config_path = Path(config_path)
    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    settings = _BacktestSettings(**config["backtest"])
    horizons: list[int] = config["features"]["target_horizons"]
    _validate_windows(horizons)
    market_run = observations is None
    if observations is None:
        observations = _market_observations(
            config_path,
            config["features"]["variance_proxy"],
            config["data"],
        )
    if not isinstance(observations.index, pd.DatetimeIndex):
        raise TypeError(
            "Backtest observations need a DatetimeIndex of trading sessions"
        )
    _validate_index(observations.index)
    if len(observations) < settings.initial_train_days:
        raise ValueError(
            "There are fewer observations than the initial training window requires"
        )

    with Parallel(n_jobs=settings.n_jobs, return_as="generator_unordered") as parallel:
        model_results = parallel(
            delayed(_walk_model)(name, observations, horizons, settings, config_path)
            for name in settings.models
        )
        forecasts = pd.concat(
            tqdm(
                model_results,
                total=len(settings.models),
                desc="Backtesting",
                unit="model",
                disable=not settings.show_progress,
            ),
            ignore_index=True,
        )

    targets = forward_variance_targets(observations["variance_proxy"], horizons)
    targets.columns = horizons
    realizations = (
        targets.iloc[settings.initial_train_days - 1 :]
        .rename_axis("date")
        .melt(ignore_index=False, var_name="horizon", value_name="realization")
        .reset_index()
    )
    result = forecasts.merge(
        realizations, on=["date", "horizon"], validate="many_to_one"
    )
    result = result.sort_values(["date", "horizon", "model"], ignore_index=True)
    if market_run:
        result["benchmark_close"] = result.date.map(observations["vix_level"])
        result.attrs["experiment"] = {
            "data": {k: str(v) for k, v in config["data"].items() if k != "cache_dir"},
            "features": config["features"],
            "models": config["models"],
            "backtest": {
                k: v
                for k, v in config["backtest"].items()
                if k not in {"output_path", "n_jobs", "show_progress"}
            },
        }
    _write_results(result, Path(settings.output_path))
    return result


def _market_observations(config_path: Path, proxy: str, data: dict) -> pd.DataFrame:
    """Align variance proxies, returns, and same-session VIX to the asset calendar."""
    prices, vix = load_market_data(config_path)
    sessions = mcal.get_calendar(data["calendar"]).valid_days(
        data["start"], pd.Timestamp(data["end"]) - pd.Timedelta(days=1), tz=None
    )
    prices = prices.reindex(sessions)
    if proxy == "squared_return":
        returns = log_returns(prices["Close"])
    else:
        body = prices[["Open", "Close"]]
        logged = np.log(body.where(body.gt(0) & np.isfinite(body)))
        returns = logged["Close"] - logged["Open"]
    return pd.DataFrame(
        {
            "variance_proxy": variance_proxies(prices)[proxy],
            "log_return": returns,
            "vix_level": vix["Close"].reindex(sessions),
        },
        index=sessions,
    )


def _walk_model(
    name: str,
    observations: pd.DataFrame,
    horizons: list[int],
    settings: _BacktestSettings,
    config_path: Path,
) -> pd.DataFrame:
    """Fit and update one model in chronological order across forecast origins."""
    model = _MODELS[name](config_path)
    max_horizon = max(horizons)
    leads = np.array(horizons)
    start = 0
    origins = observations.index[settings.initial_train_days - 1 :]
    forecasts = np.empty((len(origins), len(horizons)))
    for offset, date in enumerate(origins):
        end = settings.initial_train_days + offset
        refit = offset % settings.refit_every == 0
        if settings.rolling_window is not None:
            start = max(0, end - settings.rolling_window)
        available = observations.iloc[start:end]
        try:
            if refit:
                model.fit(available)
            else:
                model.update(available)
            path = model.predict_path(max_horizon)
        except (ValueError, RuntimeError) as error:
            raise RuntimeError(
                f"{name} forecast failed at {date:%Y-%m-%d}: {error}"
            ) from error
        forecasts[offset] = path.cumsum()[leads - 1] / leads

    return pd.DataFrame(
        {
            "date": origins.repeat(len(horizons)),
            "horizon": np.tile(leads, len(origins)),
            "model": name,
            "forecast": forecasts.ravel(),
        }
    )


def _write_results(result: pd.DataFrame, output_path: Path) -> None:
    """Replace the output file only after the new Parquet file is complete."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as directory:
        temporary_path = Path(directory) / output_path.name
        result.to_parquet(temporary_path, index=False)
        temporary_path.replace(output_path)
