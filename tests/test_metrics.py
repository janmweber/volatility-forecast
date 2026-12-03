"""Numerical checks for variance loss, overlap, calibration, and saved reports."""

from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from volfc.cli import app
from volfc.metrics import (
    diebold_mariano,
    horizon_table,
    mincer_zarnowitz,
    model_confidence_set,
    mse,
    qlike,
)


def test_loss_units_and_domains() -> None:
    """A common change in variance units scales MSE quadratically and leaves QLIKE invariant."""
    y = np.array([0.0002, 0.0004])
    f = np.array([0.0002, 0.0002])
    np.testing.assert_allclose(mse(y, f), [0, 4e-8])
    np.testing.assert_allclose(qlike(y, f), [0, 1 - np.log(2)])
    np.testing.assert_allclose(mse(252 * y, 252 * f), 252**2 * mse(y, f))
    np.testing.assert_allclose(qlike(252 * y, 252 * f), qlike(y, f))
    with pytest.raises(ValueError, match="positive"):
        qlike([0], [1])
    with pytest.raises(ValueError, match="indexes"):
        mse(pd.Series([1], index=[1]), pd.Series([1], index=[2]))


def test_mcs_treats_identical_loss_paths_as_ties() -> None:
    """Aliasing a competitor must preserve its inclusion decision."""
    rng = np.random.default_rng(42)
    losses = pd.DataFrame(rng.uniform(size=(80, 2)), columns=["a", "b"])
    settings = {"size": 0.1, "reps": 50, "block_size": 3, "seed": 42}
    single = model_confidence_set(losses, **settings)
    result = model_confidence_set(losses.assign(alias=losses.a), **settings)
    assert result["a"] == result["alias"] == single["a"]
    assert result["b"] == single["b"]


@pytest.mark.parametrize("horizon", [1, 2, 3])
def test_dm_sign_overlap_and_two_sided_pvalue(horizon: int) -> None:
    """Compute Bartlett covariances by hand, preserving an internal missing origin."""
    candidate = np.array([0, 1, 2, np.nan, 3, 1, 0, 1], dtype=float)
    benchmark = np.full_like(candidate, 3)
    diff = candidate - benchmark
    centered = np.nan_to_num(diff - np.nanmean(diff))
    meat = centered @ centered
    for lag in range(1, horizon):
        meat += 2 * (1 - lag / horizon) * (centered[lag:] @ centered[:-lag])
    se = sqrt(meat) / np.isfinite(diff).sum()
    expected = np.nanmean(diff) / se
    dm = diebold_mariano(candidate, benchmark, horizon)
    assert dm.statistic == pytest.approx(expected)
    assert dm.statistic < 0
    assert dm.pvalue == pytest.approx(erfc(abs(expected) / sqrt(2)))
    reverse = diebold_mariano(benchmark, candidate, horizon)
    assert reverse.statistic == pytest.approx(-expected)
    assert reverse.pvalue == pytest.approx(dm.pvalue)


def test_joint_mz_against_explicit_hac_sandwich() -> None:
    """Check both restrictions, R-squared, and lag-one HAC against matrix algebra."""
    f = np.array([1, 3, 4, 2, 5, 6, 3, 1], dtype=float)
    y = np.array([2, 4, 3, 4, 7, 9, 6, 1], dtype=float)
    x = np.column_stack((np.ones(len(f)), f))
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    resid = y - x @ beta
    scores = x * resid[:, None]
    lag_one = scores[1:].T @ scores[:-1]
    bread = np.linalg.inv(x.T @ x)
    covariance = bread @ (scores.T @ scores + (lag_one + lag_one.T) / 2) @ bread
    delta = beta - [0, 1]
    wald = delta @ np.linalg.solve(covariance, delta)
    # A trailing unknown realization must not affect the fit or its centered R-squared.
    result = mincer_zarnowitz(np.r_[y, np.nan] * 1e-4, np.r_[f, 4] * 1e-4, 2)
    assert result.intercept == pytest.approx(beta[0] * 1e-4)
    assert result.slope == pytest.approx(beta[1])
    assert result.r2 == pytest.approx(1 - resid @ resid / np.sum((y - y.mean()) ** 2))
    assert result.wald == pytest.approx(wald)
    assert result.pvalue == pytest.approx(np.exp(-wald / 2))


def test_evaluate_command_uses_common_origins_and_runs_mcs(tmp_path: Path) -> None:
    """Write reproducible per-horizon reports from an unordered backtest panel."""
    source = tmp_path / "input.parquet"
    output = tmp_path / "metrics"
    config = tmp_path / "settings.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "backtest": {"output_path": str(source)},
                "metrics": {
                    "benchmark": "garch",
                    "output_dir": str(output),
                    "mcs": {"size": 0.1, "reps": 50, "block_size": 3, "seed": 42},
                },
            }
        ),
        encoding="utf-8",
    )
    rng = np.random.default_rng(16)
    dates = pd.bdate_range("2020-01-03", periods=48)
    rows = []
    for h in (1, 3):
        y = rng.uniform(1, 2, len(dates))
        y[-h:] = np.nan
        for model, error in [("garch", 0.2), ("other", 0.1)]:
            frame = pd.DataFrame(
                {
                    "date": dates,
                    "horizon": h,
                    "model": model,
                    "forecast": np.nan_to_num(y, nan=1) + rng.uniform(0, error, len(y)),
                    "realization": y,
                }
            )
            if model == "other" and h == 3:
                frame.loc[2, "forecast"] = np.nan
            rows.append(frame)
    panel = pd.concat(rows).sample(frac=1, random_state=5)
    panel.to_parquet(source)
    invocation = CliRunner().invoke(app, ["metrics", "--config", str(config)])
    assert invocation.exit_code == 0, invocation.exception
    for h in (1, 3):
        table = pd.read_csv(output / f"metrics_h{h}.csv", index_col="model")
        assert table.n.eq(len(dates) - h - (h == 3)).all()
        assert table.loc["garch", "qlike_relative"] == 1
        assert pd.isna(table.loc["garch", "qlike_dm_p"])
        assert table.loc["other", "mse_relative"] < 1
        assert table.loc["other", "mse_dm_stat"] < 0
        if h == 3:
            assert table.mse_mcs_p.isna().all() and table.mse_mcs_included.isna().all()
        else:
            assert table.mse_mcs_p.between(0, 1).all()
            assert table.mse_mcs_included.equals(table.mse_mcs_p.gt(0.1))
        basic = horizon_table(panel.loc[panel.horizon == h], "garch")
        assert "qlike_mcs_p" not in basic
    tables = [
        pd.read_csv(output / f"metrics_h{h}.csv", index_col="model") for h in (1, 3)
    ]
    raw = np.array(
        [t.at["other", f"{loss}_dm_p"] for t in tables for loss in ("mse", "qlike")]
    )
    adj = np.array(
        [
            t.at["other", f"{loss}_dm_p_holm"]
            for t in tables
            for loss in ("mse", "qlike")
        ]
    )
    order = raw.argsort()
    np.testing.assert_allclose(
        adj[order], np.minimum(1, np.maximum.accumulate(raw[order] * [4, 3, 2, 1]))
    )


def test_zero_realization_preserves_qlike_differentials() -> None:
    """Include flat sessions in comparative inference even when normalized levels diverge."""
    y = np.array([0.0, 1.0, 2.0, 3.0, 1.0, 5.0])
    garch, other = y + 1, y + 0.5
    rows = pd.concat(
        [
            pd.DataFrame(
                {
                    "date": range(len(y)),
                    "model": name,
                    "horizon": 1,
                    "forecast": f,
                    "realization": y,
                }
            )
            for name, f in [("garch", garch), ("other", other)]
        ]
    )
    table = horizon_table(rows, "garch")
    dm = diebold_mariano(np.log(other) + y / other, np.log(garch) + y / garch, 1)
    assert table.qlike_relative.isna().all() and table.qlike.isna().all()
    assert table.at["other", "qlike_dm_stat"] == pytest.approx(dm.statistic)
    assert table.n.eq(len(y)).all()
