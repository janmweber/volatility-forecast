"""Historical average and RiskMetrics variance models."""

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from volfc.models.base import (
    _DEFAULT_CONFIG_PATH,
    VolModel,
    _read_model_config,
    _training_returns,
    _training_series,
)


class _FlatVarianceModel(VolModel):
    """Repeat a fitted daily variance at every forecast step."""

    _variance: float | None = None

    def _forecast_path(self, horizon: int) -> NDArray[np.float64]:
        """Return the fitted constant daily variance path."""
        if self._variance is None:
            raise RuntimeError("Fit the model before predicting")
        return np.full(horizon, self._variance, dtype=np.float64)


class NaiveModel(_FlatVarianceModel):
    """Forecast the trailing mean of the realized variance proxy."""

    def __init__(self, config_path: str | Path = _DEFAULT_CONFIG_PATH) -> None:
        """Read the number of sessions in the trailing variance window."""
        self._window: int = _read_model_config("naive", config_path)["window"]
        if type(self._window) is not int or self._window < 1:
            raise ValueError("The naive window must be a positive integer")

    def fit(self, train_data: pd.DataFrame) -> None:
        """Initialize the trailing average through the last training day."""
        self.update(train_data)

    def update(self, observed_data: pd.DataFrame) -> None:
        """Average the configured number of observed proxy values ending at t."""
        self._variance = None
        variance = _training_series(observed_data, "variance_proxy").tail(self._window)
        if (
            len(variance) < self._window
            or not np.isfinite(variance).all()
            or (variance < 0).any()
        ):
            raise ValueError(
                f"The naive model needs {self._window} finite, nonnegative proxy values"
            )
        self._variance = float(variance.mean())


class EWMAModel(_FlatVarianceModel):
    """Forecast variance with the zero-mean RiskMetrics EWMA recursion."""

    def __init__(self, config_path: str | Path = _DEFAULT_CONFIG_PATH) -> None:
        """Read the RiskMetrics decay factor lambda."""
        self._decay: float = _read_model_config("ewma", config_path)["lambda"]
        if not isinstance(self._decay, (int, float)) or not 0 < self._decay < 1:
            raise ValueError("EWMA lambda must lie strictly between zero and one")

    def fit(self, train_data: pd.DataFrame) -> None:
        """Initialize the fixed-decay recursion on the training observations."""
        self.update(train_data)

    def update(self, observed_data: pd.DataFrame) -> None:
        """Update v[t+1] = lambda * v[t] + (1 - lambda) * r[t]**2.

        Seed the recursion with the first squared return in the training window.
        RiskMetrics Technical Document (1996), chapter 5, equation (5.37).
        https://www.msci.com/documents/10199/5915b101-4206-4ba0-aee2-3449d5c7e95a#page=113
        """
        self._variance = None
        squared_returns = _training_returns(observed_data).pow(2)
        self._variance = float(
            squared_returns.ewm(alpha=1 - self._decay, adjust=False).mean().iloc[-1]
        )
