"""LightGBM variance forecasts from HAR means, return sign, and VIX."""

import pandas as pd
from lightgbm import Dataset, train

from volfc.models._direct import (
    _DailyPredictor,
    _DirectVarianceModel,
    _MarketPredictors,
)


class LGBMModel(_MarketPredictors, _DirectVarianceModel):
    """Fit LightGBM with fixed settings and predictors known at the origin.

    `train_data` supplies `variance_proxy`, `log_return`, and `vix_level`.
    Align VIX levels to the session index. The forecast origin is after that
    session's VIX reading and asset close are available.
    """

    _config_section = "lgbm"

    def _fit_lead(self, predictors: pd.DataFrame, target: pd.Series) -> _DailyPredictor:
        """Fit with the configured boosting rounds and retain the trained booster."""
        training_set = Dataset(predictors, label=target)
        fitted = train(
            self._settings["params"],
            training_set,
            num_boost_round=self._settings["num_boost_round"],
        )
        num_threads = self._settings["params"]["num_threads"]

        def predict(origin: pd.DataFrame) -> float:
            """Predict daily variance at the supplied origin with fixed trees."""
            return float(fitted.predict(origin, num_threads=num_threads)[0])

        return predict
