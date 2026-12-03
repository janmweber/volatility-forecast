"""Shared training alignment for direct daily variance regressions."""

from abc import abstractmethod
from collections.abc import Callable
from math import isfinite
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from numpy.typing import NDArray

from volfc.features import _validate_windows, har_features
from volfc.models.base import _DEFAULT_CONFIG_PATH, VolModel, _training_series

type _DailyPredictor = Callable[[pd.DataFrame], float]


class _MarketPredictors:
    """Supply identical leverage and implied-volatility inputs to linear and tree models."""

    def _predictors(self, train_data: pd.DataFrame, har: pd.DataFrame) -> pd.DataFrame:
        """Append the sign of the session return and the observed VIX close."""
        returns = _training_series(train_data, "log_return")
        vix = _training_series(train_data, "vix_level")
        return har.assign(
            return_sign=np.sign(returns.where(np.isfinite(returns))),
            vix_level=vix.where(vix.gt(0) & np.isfinite(vix)),
        )


class _DirectVarianceModel(VolModel):
    """Fit one regression per daily lead on predictors known at each origin."""

    _config_section: str

    def __init__(self, config_path: str | Path = _DEFAULT_CONFIG_PATH) -> None:
        """Read the HAR window, forecast horizon, and model settings from YAML."""
        with Path(config_path).open(encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file)

        features = config["features"]
        _validate_windows(features["target_horizons"])
        self._max_horizon = max(features["target_horizons"])
        self._har_windows: list[int] = features["har_windows"]
        self._settings = config["models"][self._config_section]
        self._variance_floor: float = self._settings["variance_floor"]
        if not isfinite(self._variance_floor) or self._variance_floor <= 0:
            raise ValueError("The variance floor must be finite and positive")
        self._lead_models: list[_DailyPredictor] = []
        self._origin: pd.DataFrame | None = None

    def fit(self, train_data: pd.DataFrame) -> None:
        """Fit each daily lead through the last training session.

        Rows represent consecutive sessions. For lead k, the feature row at s
        is paired with the variance at s+k when both are in the training window.
        """
        self._lead_models = []
        self._origin = None
        predictors, variance = self._design(train_data)
        complete = np.isfinite(predictors).all(axis="columns")
        origin = _forecast_origin(predictors)
        lead_models = []
        for lead in range(1, self._max_horizon + 1):
            target = variance.shift(-lead)
            usable = complete & target.notna()
            if not usable.any():
                raise ValueError(
                    f"No complete training observations for daily lead {lead}"
                )
            lead_models.append(
                self._fit_lead(predictors.loc[usable], target.loc[usable])
            )

        self._lead_models = lead_models
        self._origin = origin

    def update(self, observed_data: pd.DataFrame) -> None:
        """Refresh the current predictor row while keeping the fitted daily models."""
        if self._origin is None:
            raise RuntimeError("Fit the model before updating")
        predictors, _ = self._design(observed_data.tail(max(self._har_windows)))
        self._origin = _forecast_origin(predictors)

    def _design(self, observations: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        """Build the HAR-based design and its aligned daily proxy series."""
        variance = _training_series(observations, "variance_proxy")
        variance = variance.where(np.isfinite(variance) & variance.ge(0))
        predictors = self._predictors(
            observations, har_features(variance, self._har_windows)
        )
        return predictors, variance

    def _predictors(self, train_data: pd.DataFrame, har: pd.DataFrame) -> pd.DataFrame:
        """Select the predictors available on each training session."""
        return har

    @abstractmethod
    def _fit_lead(self, predictors: pd.DataFrame, target: pd.Series) -> _DailyPredictor:
        """Fit one daily lead and return its predictor for any origin row."""

    def _forecast_path(self, horizon: int) -> NDArray[np.float64]:
        """Return the requested prefix of the daily forecast path."""
        origin = self._origin
        if origin is None:
            raise RuntimeError("Fit the model before predicting")
        if horizon > self._max_horizon:
            raise ValueError(
                f"Forecast horizon exceeds the configured maximum of {self._max_horizon}"
            )
        path = np.array(
            [predict(origin) for predict in self._lead_models[:horizon]],
            dtype=np.float64,
        )
        return np.maximum(path, self._variance_floor)


def _forecast_origin(predictors: pd.DataFrame) -> pd.DataFrame:
    """Return the latest row, requiring complete predictors at that session."""
    origin = predictors.iloc[-1:]
    if origin.empty or not np.isfinite(origin).all(axis=None):
        raise ValueError(
            "The final training session must have complete model predictors"
        )
    return origin
