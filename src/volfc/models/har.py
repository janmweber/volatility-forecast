"""Linear HAR-RV models on daily variance and log-variance scales."""

from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant

from volfc.models._direct import (
    _DailyPredictor,
    _DirectVarianceModel,
    _MarketPredictors,
)
from volfc.models.base import _DEFAULT_CONFIG_PATH


class HARModel(_DirectVarianceModel):
    """Apply Corsi's (2009) HAR-RV regression to the daily variance proxy.

    Regress each future daily variance on the trailing HAR means available at
    the forecast origin. See https://doi.org/10.1093/jjfinec/nbp001.

    The log-variance specification logs the arithmetic HAR means and the daily
    target after applying the configured positive variance floor. For each
    lead, the forecast on the variance scale is exp(x @ beta) times the mean
    of exp(training log residuals). This is Duan's smearing estimate, with a
    common retransformation factor within each lead. See Duan (1983),
    https://doi.org/10.1080/01621459.1983.10478017.
    """

    _config_section = "har"

    def __init__(self, config_path: str | Path = _DEFAULT_CONFIG_PATH) -> None:
        """Select the variance or log-variance specification in YAML."""
        super().__init__(config_path)
        self._scale: str = self._settings["scale"]
        if self._scale not in {"variance", "log_variance"}:
            raise ValueError("HAR scale must be variance or log_variance")

    def _fit_lead(self, predictors: pd.DataFrame, target: pd.Series) -> _DailyPredictor:
        """Fit OLS and retain the coefficients and optional smearing factor."""
        log_variance = self._scale == "log_variance"
        if log_variance:
            predictors = predictors.copy()
            har_columns = predictors.columns.str.startswith("har_")
            predictors.loc[:, har_columns] = np.log(
                predictors.loc[:, har_columns].clip(lower=self._variance_floor)
            )
            target = np.log(target.clip(lower=self._variance_floor))

        fitted = OLS(target, add_constant(predictors, has_constant="add")).fit()
        intercept, *weights = fitted.params.to_numpy()
        smearing_factor = np.exp(fitted.resid).mean() if log_variance else 1.0
        floor = self._variance_floor

        def predict(origin: pd.DataFrame) -> float:
            """Predict at the supplied origin in daily variance units."""
            values = origin.iloc[0].to_numpy(dtype=np.float64)
            if log_variance:
                values = values.copy()
                values[har_columns] = np.log(np.maximum(values[har_columns], floor))
            prediction = intercept + values @ weights
            if log_variance:
                prediction = np.exp(prediction) * smearing_factor
            return float(prediction)

        return predict


class HARXModel(_MarketPredictors, HARModel):
    """Linear HAR with the same predictors, leads and training rows as LightGBM."""
