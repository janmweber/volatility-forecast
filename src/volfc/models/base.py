"""Common contract and input validation for daily variance models."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from numpy.typing import NDArray

_DEFAULT_CONFIG_PATH = Path("configs/default.yaml")


class VolModel(ABC):
    """Forecast daily variance from a chronological training window ending at t."""

    @abstractmethod
    def fit(self, train_data: pd.DataFrame) -> None:
        """Fit on rows available through t, including t.

        The schema uses `log_return` for decimal daily log returns and
        `variance_proxy` for the chosen realized variance proxy. Models can also
        read `vix_level` for the same-session VIX observation. The session index
        must be unique and ascending.
        """

    def predict(self, horizon: int) -> float:
        """Return mean daily variance from t+1 through t+horizon."""
        return float(self.predict_path(horizon).mean())

    def update(self, observed_data: pd.DataFrame) -> None:
        """Advance the forecast origin without estimating parameters again.

        The data extends the last fit window through the new origin. Models
        with a fixed forecast can retain their fitted state.
        """

    def predict_path(self, horizon: int) -> NDArray[np.float64]:
        """Return one daily variance forecast per session from t+1 through t+horizon."""
        if type(horizon) is not int or horizon < 1:
            raise ValueError("Forecast horizon must be a positive integer")

        path = self._forecast_path(horizon)
        if path.shape != (horizon,) or not np.isfinite(path).all() or (path < 0).any():
            raise RuntimeError("The model returned an invalid daily variance forecast")
        return path

    @abstractmethod
    def _forecast_path(self, horizon: int) -> NDArray[np.float64]:
        """Compute daily forecasts in squared decimal return units."""


def _read_model_config(model: str, config_path: str | Path) -> dict[str, Any]:
    """Read the specified model's settings from YAML."""
    with Path(config_path).open(encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)["models"][model]


def _training_series(train_data: pd.DataFrame, column: str) -> pd.Series:
    """Select a training column while enforcing chronological order."""
    if not train_data.index.is_monotonic_increasing or not train_data.index.is_unique:
        raise ValueError("Training data must have a unique, ascending session index")
    return train_data[column].astype("float64")


def _training_returns(train_data: pd.DataFrame) -> pd.Series:
    """Remove leading undefined returns and require observations through t."""
    returns = _training_series(train_data, "log_return")
    first = returns.first_valid_index()
    if first is None:
        raise ValueError("Training data must contain at least one log return")
    returns = returns.loc[first:]
    if not np.isfinite(returns).all():
        raise ValueError(
            "Training log returns must be finite after the first observation"
        )
    return returns
