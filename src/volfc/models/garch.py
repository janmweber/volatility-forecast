"""Student-t GARCH and GJR-GARCH models fitted with arch."""

from pathlib import Path

import numpy as np
import pandas as pd
from arch import arch_model
from arch.univariate.base import ARCHModel, ARCHModelFixedResult
from numpy.typing import NDArray

from volfc.models.base import (
    _DEFAULT_CONFIG_PATH,
    VolModel,
    _read_model_config,
    _training_returns,
)

_PERCENT_PER_UNIT = 100


class GARCHModel(VolModel):
    """Fit a zero-mean GARCH model with standardized Student-t innovations."""

    _config_section = "garch"

    def __init__(self, config_path: str | Path = _DEFAULT_CONFIG_PATH) -> None:
        """Read the model orders from the configuration."""
        self._settings = _read_model_config(self._config_section, config_path)
        self._result: ARCHModelFixedResult | None = None

    def fit(self, train_data: pd.DataFrame) -> None:
        """Fit in percentage-return units using only the supplied training window."""
        self._result = None
        returns = _training_returns(train_data)
        if not returns.any():
            raise ValueError("GARCH requires at least one nonzero training return")

        result = self._build_model(returns).fit(disp="off", show_warning=False)
        if result.convergence_flag != 0:
            message = result.optimization_result.message
            raise RuntimeError(
                f"{type(self).__name__} fit failed to converge: {message}"
            )
        self._result = result

    def update(self, observed_data: pd.DataFrame) -> None:
        """Filter returns through the new origin using the last fitted parameters."""
        if self._result is None:
            raise RuntimeError("Fit the model before updating")
        model = self._build_model(_training_returns(observed_data))
        self._result = model.fix(self._result.params)

    def _build_model(self, returns: pd.Series) -> ARCHModel:
        """Create the configured arch model on the supplied percentage returns."""
        return arch_model(
            returns * _PERCENT_PER_UNIT,
            mean="Zero",
            vol="GARCH",
            p=self._settings["p"],
            o=self._settings["o"],
            q=self._settings["q"],
            dist="t",
            rescale=False,
        )

    def _forecast_path(self, horizon: int) -> NDArray[np.float64]:
        """Forecast analytically at the latest observation and undo percent scaling."""
        if self._result is None:
            raise RuntimeError("Fit the model before predicting")
        forecast = self._result.forecast(
            horizon=horizon, method="analytic", reindex=False
        )
        daily_variance = forecast.variance.iloc[-1].to_numpy(dtype=np.float64)
        return daily_variance / _PERCENT_PER_UNIT**2


class GJRGARCHModel(GARCHModel):
    """Add the GJR asymmetry term for negative return innovations."""

    _config_section = "gjr_garch"
