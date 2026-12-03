"""Check model forecasts, fitting inputs, and daily variance units."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_series_equal

from volfc.models import (
    EWMAModel,
    GARCHModel,
    GJRGARCHModel,
    HARModel,
    HARXModel,
    LGBMModel,
    NaiveModel,
    VolModel,
    garch,
)


@pytest.fixture(scope="module")
def training_data() -> pd.DataFrame:
    """Simulate a reproducible daily series with asymmetric volatility and heavy tails."""
    rng = np.random.default_rng(42)
    degrees_of_freedom = 8
    innovations = rng.standard_t(degrees_of_freedom, size=1_600)
    innovations *= np.sqrt((degrees_of_freedom - 2) / degrees_of_freedom)
    returns = np.empty_like(innovations)
    variance = 0.01**2
    previous_return = 0.0
    for i, innovation in enumerate(innovations):
        shock_weight = 0.05 + 0.08 * (previous_return < 0)
        variance = 0.000008 + shock_weight * previous_return**2 + 0.83 * variance
        returns[i] = previous_return = np.sqrt(variance) * innovation

    squared_return_proxy = returns**2
    return pd.DataFrame(
        {
            "log_return": returns,
            "variance_proxy": squared_return_proxy,
            "vix_level": 20 + 100 * np.abs(returns),
        }
    )


@pytest.mark.parametrize(
    "model_type",
    [NaiveModel, EWMAModel, GARCHModel, GJRGARCHModel, HARModel, HARXModel, LGBMModel],
)
def test_forecast_lengths_and_daily_variance_scale(
    model_type: type[VolModel], training_data: pd.DataFrame
) -> None:
    """Fit each model and compare daily forecasts to the sample return variance."""
    model = model_type()
    model.fit(training_data)
    sample_variance = training_data["log_return"].var()

    for horizon in (1, 5, 22):
        path = model.predict_path(horizon)
        forecast = model.predict(horizon)

        assert path.shape == (horizon,)
        assert np.isfinite(path).all()
        assert (path > 0).all()
        assert forecast == pytest.approx(path.mean())
        assert sample_variance / 10 < forecast < 10 * sample_variance


def test_naive_uses_last_22_proxy_values() -> None:
    """Use exactly the final 22 proxy observations from the default configuration."""
    model = NaiveModel()
    proxy = pd.Series([0.02, *([0.0001] * 21), 0.0003])
    model.fit(pd.DataFrame({"variance_proxy": proxy}))

    assert model.predict(5) == pytest.approx((21 * 0.0001 + 0.0003) / 22)


def test_ewma_uses_riskmetrics_recursion() -> None:
    """Seed with the first squared return and update through the last training day."""
    model = EWMAModel()
    train = pd.DataFrame({"log_return": [float("nan"), 0.01, -0.02, 0.03]})
    model.fit(train)

    decay = 0.94
    second = decay * 0.01**2 + (1 - decay) * (-0.02) ** 2
    expected = decay * second + (1 - decay) * 0.03**2
    assert model.predict(1) == pytest.approx(expected)
    np.testing.assert_allclose(model.predict_path(5), [expected] * 5)


def test_baselines_read_custom_config(tmp_path: Path) -> None:
    """Honor a different naive window and EWMA decay from YAML."""
    config = tmp_path / "models.yaml"
    config.write_text(
        "models:\n  naive:\n    window: 2\n  ewma:\n    lambda: 0.5\n", encoding="utf-8"
    )
    train = pd.DataFrame(
        {"variance_proxy": [0.1, 0.0001, 0.0003], "log_return": [0.01, -0.02, 0.03]}
    )
    naive = NaiveModel(config)
    ewma = EWMAModel(config)

    naive.fit(train)
    ewma.fit(train)

    assert naive.predict(3) == pytest.approx(0.0002)
    assert ewma.predict(3) == pytest.approx(
        0.25 * 0.01**2 + 0.25 * 0.02**2 + 0.5 * 0.03**2
    )


@pytest.mark.parametrize(
    ("model_type", "asymmetric_order"), [(GARCHModel, 0), (GJRGARCHModel, 1)]
)
def test_arch_configuration_and_forecast_conversion(
    monkeypatch: pytest.MonkeyPatch, model_type: type[GARCHModel], asymmetric_order: int
) -> None:
    """Fit percent returns with Student-t errors and average the final daily forecast row."""
    model_result = Mock(convergence_flag=0)
    model_result.forecast.return_value.variance = pd.DataFrame(
        [[50.0, 60.0, 70.0], [1.0, 4.0, 9.0]]
    )
    arch_model = Mock(return_value=Mock(**{"fit.return_value": model_result}))
    monkeypatch.setattr(garch, "arch_model", arch_model)
    train = pd.DataFrame({"log_return": [0.01, -0.02, 0.03]})

    model = model_type()
    model.fit(train)
    forecast = model.predict(3)

    assert_series_equal(arch_model.call_args.args[0], train["log_return"] * 100)
    assert arch_model.call_args.kwargs == {
        "mean": "Zero",
        "vol": "GARCH",
        "p": 1,
        "o": asymmetric_order,
        "q": 1,
        "dist": "t",
        "rescale": False,
    }
    model_result.forecast.assert_called_once_with(
        horizon=3, method="analytic", reindex=False
    )
    assert forecast == pytest.approx((1 + 4 + 9) / (3 * 100**2))


def test_garch_rejects_nonconvergence_on_refit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Do not reuse a previous fitted model when the optimizer fails."""
    fitted = Mock(convergence_flag=0)
    fitted.forecast.return_value.variance = pd.DataFrame([[1.0]])
    failed = SimpleNamespace(
        convergence_flag=9, optimization_result=SimpleNamespace(message="Failed")
    )
    arch_model = Mock(return_value=Mock(**{"fit.side_effect": [fitted, failed]}))
    monkeypatch.setattr(garch, "arch_model", arch_model)
    train = pd.DataFrame({"log_return": [0.01, -0.02, 0.03]})
    model = GARCHModel()

    model.fit(train)
    assert model.predict(1) > 0
    with pytest.raises(RuntimeError, match="GARCHModel fit failed to converge: Failed"):
        model.fit(train)
    with pytest.raises(RuntimeError, match="Fit the model before predicting"):
        model.predict(1)


def test_garch_update_filters_new_returns_with_fixed_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use the latest return and the preceding fit parameters without optimizing again."""
    fitted_model = Mock()
    parameters = pd.Series({"omega": 0.02, "alpha[1]": 0.1, "beta[1]": 0.8, "nu": 8.0})
    fitted_model.fit.return_value = Mock(convergence_flag=0, params=parameters)
    updated_model = Mock()
    updated_model.fix.return_value.forecast.return_value.variance = pd.DataFrame(
        [[2.0]]
    )
    arch_model = Mock(side_effect=[fitted_model, updated_model])
    monkeypatch.setattr(garch, "arch_model", arch_model)
    observations = pd.DataFrame({"log_return": [0.01, -0.02, 0.03, -0.04]})

    model = GARCHModel()
    model.fit(observations.iloc[:3])
    model.update(observations)

    assert_series_equal(arch_model.call_args.args[0], observations["log_return"] * 100)
    updated_model.fix.assert_called_once_with(parameters)
    updated_model.fit.assert_not_called()
    assert model.predict(1) == pytest.approx(0.0002)


def test_ewma_rejects_missing_returns_after_the_first_observation() -> None:
    """Keep the timing of the EWMA recursion tied to consecutive sessions."""
    train = pd.DataFrame({"log_return": [0.01, float("nan"), -0.02]})

    with pytest.raises(ValueError, match="must be finite"):
        EWMAModel().fit(train)


def test_naive_requires_a_full_window_in_chronological_order() -> None:
    """Reject short or unsorted windows before computing the trailing average."""
    model = NaiveModel()
    train = pd.DataFrame({"variance_proxy": [0.0002, 0.0001]}, index=[1, 0])

    with pytest.raises(ValueError, match="ascending session index"):
        model.fit(train)
    with pytest.raises(ValueError, match="22 finite, nonnegative proxy values"):
        model.fit(train.sort_index())


def test_model_requires_positive_horizon_and_fit() -> None:
    """Reject invalid horizons and forecasts before a successful fit."""
    model = EWMAModel()

    with pytest.raises(ValueError, match="positive integer"):
        model.predict(0)
    with pytest.raises(RuntimeError, match="Fit the model before predicting"):
        model.predict(1)
