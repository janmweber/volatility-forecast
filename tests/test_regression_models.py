"""Verify regression specifications and forecast-origin alignment."""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import yaml
from pandas.testing import assert_frame_equal, assert_series_equal

from volfc.models import HARModel, HARXModel, LGBMModel, lgbm


def test_harx_and_lightgbm_share_predictors_and_log_harx_preserves_sign(
    tmp_path: Path,
) -> None:
    """Verify matched information and keep signed predictors in levels in log HAR-X."""
    config = yaml.safe_load(Path("configs/default.yaml").read_text())
    config["models"]["har"]["scale"] = "log_variance"
    config["features"].update(har_windows=[1, 5], target_horizons=[1])
    path = tmp_path / "log.yaml"
    path.write_text(yaml.safe_dump(config))
    rng = np.random.default_rng(42)
    obs = pd.DataFrame(
        {
            "variance_proxy": rng.uniform(1e-5, 1e-4, 90),
            "log_return": rng.normal(size=90),
            "vix_level": rng.uniform(10, 30, 90),
        }
    )
    linear = HARXModel(path)
    x, y = linear._design(obs)
    assert_frame_equal(x, LGBMModel(path)._design(obs)[0])
    x[["har_1", "har_5"]] = np.log(x[["har_1", "har_5"]])
    matrix = np.column_stack((np.ones(len(x)), x))
    train = matrix[4:-1]
    target = np.log(y.iloc[5:])
    beta = np.linalg.lstsq(train, target, rcond=None)[0]
    linear.fit(obs)
    expected = np.exp(matrix[-1] @ beta) * np.exp(target - train @ beta).mean()
    assert linear.predict(1) == pytest.approx(expected)


@pytest.mark.parametrize("scale", ["variance", "log_variance"])
def test_har_matches_ols_with_configured_scale(tmp_path: Path, scale: str) -> None:
    """Check direct OLS predictions including Duan's training-only correction."""
    config = tmp_path / "har.yaml"
    config.write_text(
        "features:\n  har_windows: [1, 2]\n  target_horizons: [1, 3]\n"
        f"models:\n  har:\n    scale: {scale}\n    variance_floor: 1.0e-12\n",
        encoding="utf-8",
    )
    variance = np.array([0.8, 1.5, 1.0, 2.2, 1.7, 0.6, 1.3, 0.7, 1.2]) * 0.0001
    design = np.column_stack((variance[1:], (variance[1:] + variance[:-1]) / 2))
    model = HARModel(config)
    model.fit(pd.DataFrame({"variance_proxy": variance}))

    if scale == "log_variance":
        design = np.log(design)
    design = np.column_stack((np.ones(len(design)), design))
    expected = []
    for lead in (1, 2, 3):
        predictors = design[:-lead]
        target = variance[lead + 1 :]
        if scale == "log_variance":
            target = np.log(target)
        coefficients, *_ = np.linalg.lstsq(predictors, target, rcond=None)
        prediction = design[-1] @ coefficients
        if scale == "log_variance":
            smearing_factor = np.exp(target - predictors @ coefficients).mean()
            assert smearing_factor > 1
            prediction = np.exp(prediction) * smearing_factor
        expected.append(prediction)

    np.testing.assert_allclose(model.predict_path(3), expected, atol=1e-13)
    assert model.predict(3) == pytest.approx(np.mean(expected))
    with pytest.raises(ValueError, match="configured maximum of 3"):
        model.predict(4)


def test_lgbm_uses_origin_features_and_training_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use same-session covariates and only labels observed inside the fit window."""
    config = tmp_path / "lgbm.yaml"
    settings = {"objective": "regression", "num_threads": 1, "num_leaves": 7}
    config.write_text(
        yaml.safe_dump(
            {
                "features": {"har_windows": [1], "target_horizons": [1, 3]},
                "models": {
                    "lgbm": {
                        "variance_floor": 1e-12,
                        "num_boost_round": 8,
                        "params": settings,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    dataset = Mock()
    boost = Mock()
    boost.return_value.predict.side_effect = [
        np.array([value]) for value in (1e-4, 2e-4, 3e-4)
    ]
    monkeypatch.setattr(lgbm, "Dataset", dataset)
    monkeypatch.setattr(lgbm, "train", boost)

    observations = pd.DataFrame(
        {
            "variance_proxy": [1e-4, 2e-4, 3e-4, 4e-4, 5e-4],
            "log_return": [-0.01, 0.0, 0.02, -0.02, -0.03],
            "vix_level": [17.0, 25.0, 12.0, 20.0, 42.0],
        },
        index=pd.date_range("2024-07-08", periods=5, name="Date"),
    )
    expected_features = pd.DataFrame(
        {
            "har_1": observations["variance_proxy"],
            "return_sign": [-1.0, 0.0, 1.0, -1.0, -1.0],
            "vix_level": observations["vix_level"],
        }
    )
    model = LGBMModel(config)
    model.fit(observations)
    np.testing.assert_allclose(model.predict_path(3), [1e-4, 2e-4, 3e-4])

    assert dataset.call_count == boost.call_count == 3
    for lead, (training_call, boost_call, prediction_call) in enumerate(
        zip(
            dataset.call_args_list,
            boost.call_args_list,
            boost.return_value.predict.call_args_list,
            strict=True,
        ),
        start=1,
    ):
        assert_frame_equal(training_call.args[0], expected_features.iloc[:-lead])
        expected_labels = (
            observations["variance_proxy"]
            .iloc[lead:]
            .set_axis(observations.index[:-lead])
        )
        assert_series_equal(training_call.kwargs["label"], expected_labels)
        assert boost_call.args == (settings, dataset.return_value)
        assert boost_call.kwargs == {"num_boost_round": 8}
        assert_frame_equal(prediction_call.args[0], expected_features.iloc[[-1]])

    next_date = observations.index[-1] + pd.Timedelta(days=1)
    observations.loc[next_date] = [6e-4, 0.02, 30.0]
    boost.return_value.predict.side_effect = [np.array([4e-4])]
    model.update(observations)
    assert model.predict(1) == pytest.approx(4e-4)
    assert boost.call_count == 3
    updated = boost.return_value.predict.call_args.args[0]
    assert updated.index.tolist() == [next_date]
    assert updated.iloc[0].to_dict() == {
        "har_1": 6e-4,
        "return_sign": 1.0,
        "vix_level": 30.0,
    }


def test_lgbm_requires_vix_at_forecast_origin() -> None:
    """Keep the forecast origin at the final row when that day's VIX is missing."""
    size = 60
    observations = pd.DataFrame(
        {
            "variance_proxy": [0.0001] * size,
            "log_return": [-0.01] * size,
            "vix_level": [20.0] * (size - 1) + [float("nan")],
        }
    )

    with pytest.raises(
        ValueError, match="final training session must have complete model predictors"
    ):
        LGBMModel().fit(observations)
