"""Variance loss, comparative accuracy, and calibration on matched forecast origins."""

from numbers import Integral
from pathlib import Path
from typing import NamedTuple
from warnings import catch_warnings, filterwarnings

import numpy as np
import pandas as pd
import yaml
from arch.bootstrap import MCS
from numpy.typing import ArrayLike, NDArray
from statsmodels.regression.linear_model import WLS, RegressionResultsWrapper
from statsmodels.stats.multitest import multipletests

from volfc.models.base import _DEFAULT_CONFIG_PATH


def _paired(left: ArrayLike, right: ArrayLike) -> tuple[NDArray, NDArray]:
    """Require paired vectors and respect the dates of labeled inputs."""
    if (
        isinstance(left, pd.Series)
        and isinstance(right, pd.Series)
        and not left.index.equals(right.index)
    ):
        raise ValueError("Series must have identical ordered indexes")
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if a.ndim != 1 or a.shape != b.shape or np.isinf(a).any() or np.isinf(b).any():
        raise ValueError("Expected equal-length vectors with finite or missing values")
    return a, b


def mse(realized: ArrayLike, forecast: ArrayLike) -> NDArray:
    """Return observation-wise squared variance errors. Their mean is MSE."""
    y, f = _paired(realized, forecast)
    if (y < 0).any() or (f < 0).any():
        raise ValueError("Variances must be nonnegative")
    return (y - f) ** 2


def qlike(realized: ArrayLike, forecast: ArrayLike) -> NDArray:
    """Return normalized QLIKE, y/f - log(y/f) - 1, for positive variances.

    Both QLIKE and MSE preserve expected forecast rankings under a conditionally
    unbiased proxy (Patton, 2011, https://doi.org/10.1016/j.jeconom.2010.03.034).
    Normalization makes QLIKE dimensionless and zero for a perfect forecast.
    """
    y, f = _paired(realized, forecast)
    if (y <= 0).any() or (f <= 0).any():
        raise ValueError("Normalized QLIKE requires strictly positive variances")
    ratio = y / f
    delta = (y - f) / f
    loss = ratio - 1 - np.log(ratio)
    near = np.abs(delta) < 0.5
    loss[near] = delta[near] - np.log1p(delta[near])
    return loss


def _hac_fit(
    y: NDArray, x: NDArray, valid: NDArray, horizon: int
) -> RegressionResultsWrapper:
    """Use Bartlett HAC with missing origins retained as zero-weight score rows."""
    if isinstance(horizon, bool) or not isinstance(horizon, Integral) or horizon < 1:
        raise ValueError("The forecast horizon must be a positive integer")
    if valid.sum() < max(horizon, x.shape[1] + 1):
        raise ValueError("Insufficient paired origins for the requested HAC regression")
    return WLS(
        np.where(valid, y, 0),
        np.where(valid[:, None], x, 0),
        weights=valid.astype(float),
        hasconst=True,
    ).fit(
        cov_type="HAC",
        cov_kwds={
            "maxlags": horizon - 1,
            "kernel": "bartlett",
            "use_correction": False,
        },
        use_t=False,
    )


class DMResult(NamedTuple):
    """Signed asymptotic DM statistic and two-sided normal p-value."""

    statistic: float
    pvalue: float


def diebold_mariano(
    model_loss: ArrayLike, benchmark_loss: ArrayLike, horizon: int
) -> DMResult:
    """Test equal expected losses. Negative statistics favor the candidate."""
    model, benchmark = _paired(model_loss, benchmark_loss)
    diff = model - benchmark
    valid = np.isfinite(diff)
    fit = _hac_fit(diff, np.ones((len(diff), 1)), valid, horizon)
    if np.ptp(diff[valid]) == 0 or fit.bse[0] == 0:
        return DMResult(np.nan, np.nan)
    return DMResult(float(fit.tvalues[0]), float(fit.pvalues[0]))


class MZResult(NamedTuple):
    """Calibration coefficients, R-squared, and joint HAC Wald test."""

    intercept: float
    slope: float
    r2: float
    wald: float
    pvalue: float


def mincer_zarnowitz(
    realized: ArrayLike, forecast: ArrayLike, horizon: int
) -> MZResult:
    """Regress realization on forecast and test (intercept, slope) = (0, 1)."""
    y, f = _paired(realized, forecast)
    if (y < 0).any() or (f < 0).any():
        raise ValueError("Variances must be nonnegative")
    valid = np.isfinite(y) & np.isfinite(f)
    # A common unit change improves the conditioning of the two restrictions.
    scale = np.max(f[valid], initial=0.0) or 1.0
    design = np.column_stack((np.ones(len(f)), f / scale))
    fit = _hac_fit(y / scale, design, valid, horizon)
    if np.linalg.matrix_rank(design[valid]) < 2:
        return MZResult(*(np.nan,) * 5)
    intercept, slope = fit.params
    r2 = float(fit.rsquared) if np.ptp(y[valid]) else np.nan
    stat, p = np.nan, np.nan
    if np.linalg.matrix_rank(fit.cov_params()) == 2 and not np.allclose(
        fit.resid[valid], 0, atol=np.finfo(float).eps * 10
    ):
        test = fit.wald_test((np.eye(2), [0, 1]), use_f=False, scalar=True)
        stat, p = float(test.statistic), float(test.pvalue)
    return MZResult(float(intercept * scale), float(slope), r2, stat, p)


def model_confidence_set(
    losses: pd.DataFrame, *, size: float, reps: int, block_size: int, seed: int
) -> pd.Series:
    """Return stationary-bootstrap MCS inclusion p-values from arch (max statistic)."""
    # Unknown tail realizations are expected. Deleting an internal gap would
    # splice distant sessions into one bootstrap block.
    losses = losses.loc[losses.first_valid_index() : losses.last_valid_index()]
    if losses.isna().any().any():
        return pd.Series(np.nan, index=losses.columns)
    representatives: dict[str, str] = {}
    for model in losses:
        representatives[model] = next(
            (
                other
                for other in representatives.values()
                if losses[other].equals(losses[model])
            ),
            model,
        )
    unique = losses[list(dict.fromkeys(representatives.values()))]
    if unique.shape[1] == 1:
        return pd.Series(1.0, index=losses.columns)
    test = MCS(
        unique, size=size, reps=reps, block_size=block_size, seed=seed, method="max"
    )
    with catch_warnings():
        filterwarnings(
            "error",
            message="During computation of a step of the MCS.*",
            category=RuntimeWarning,
        )
        try:
            test.compute()
        except RuntimeWarning:
            return pd.Series(np.nan, index=losses.columns)
    return pd.Series(representatives).map(test.pvalues.iloc[:, 0])


def horizon_table(
    rows: pd.DataFrame, benchmark: str, *, mcs: dict | None = None
) -> pd.DataFrame:
    """Score one horizon on the same dated realizations for every model."""
    (horizon,) = rows["horizon"].unique()
    forecasts = rows.pivot(
        index="date", columns="model", values="forecast"
    ).sort_index()
    if benchmark not in forecasts:
        raise ValueError(f"Missing benchmark model {benchmark}")
    realized = rows.pivot(
        index="date", columns="model", values="realization"
    ).reindex_like(forecasts)
    if realized.nunique(axis=1).gt(1).any():
        raise ValueError(
            "Realizations must agree across models on each forecast origin"
        )
    actual = realized.max(axis=1).where(
        realized.notna().all(axis=1) & forecasts.notna().all(axis=1)
    )
    table = pd.DataFrame(index=forecasts.columns)
    table["n"] = actual.count()
    for metric in (mse, qlike):
        absolute_defined = metric is not qlike or not actual.eq(0).any()
        predictions = forecasts.where(actual.notna(), axis=0)
        if absolute_defined:
            losses = pd.DataFrame(
                {name: metric(actual, predictions[name]) for name in forecasts},
                index=forecasts.index,
            )
        else:
            # At y=0 the normalized level diverges. Its pairwise differentials
            # remain finite because the realization-only term cancels.
            if predictions.le(0).any().any() or actual.lt(0).any():
                raise ValueError(
                    "QLIKE requires positive forecasts and nonnegative realizations"
                )
            losses = np.log(predictions) + predictions.rdiv(actual, axis=0)
        mean = losses.mean()
        key = metric.__name__
        table[key] = mean if absolute_defined else np.nan
        table[f"{key}_relative"] = (
            mean / mean[benchmark]
            if absolute_defined and mean[benchmark] > 0
            else np.nan
        )
        dm = [
            diebold_mariano(losses[name], losses[benchmark], horizon)
            for name in forecasts
        ]
        table[f"{key}_dm_stat"] = [test.statistic for test in dm]
        table[f"{key}_dm_p"] = [test.pvalue for test in dm]
        if mcs is not None:
            p = model_confidence_set(losses, **mcs)
            table[f"{key}_mcs_p"] = p
            table[f"{key}_mcs_included"] = (
                p.gt(mcs["size"]).astype("boolean").where(p.notna())
            )
    mz = pd.DataFrame(
        [mincer_zarnowitz(actual, forecasts[name], horizon) for name in forecasts],
        index=forecasts.columns,
    )
    return table.join(mz.rename(columns={"pvalue": "joint_p"}).add_prefix("mz_"))


def evaluation_tables(
    results: pd.DataFrame, benchmark: str, *, mcs: dict | None = None
) -> dict[int, pd.DataFrame]:
    """Score common origins and Holm-adjust all candidate DM tests across losses and horizons."""
    tables = {
        int(h): horizon_table(rows, benchmark, mcs=mcs)
        for h, rows in results.groupby("horizon")
    }
    candidates = sorted(set(results.model) - {benchmark})
    tests = []
    for h, table in tables.items():
        if set(table.index) != {benchmark, *candidates}:
            raise ValueError("All horizons must contain the same model roster")
        for loss in ("mse", "qlike"):
            table[f"{loss}_dm_p_holm"] = np.nan
            tests.extend((h, loss, model) for model in candidates)
    if tests:
        raw = np.array([tables[h].at[m, f"{loss}_dm_p"] for h, loss, m in tests])
        corrected = multipletests(np.nan_to_num(raw, nan=1.0), method="holm")[1]
        for (h, loss, m), p in zip(
            tests, np.where(np.isnan(raw), np.nan, corrected), strict=True
        ):
            tables[h].at[m, f"{loss}_dm_p_holm"] = p
    return tables


def evaluate(config_path: str | Path = _DEFAULT_CONFIG_PATH) -> dict[int, pd.DataFrame]:
    """Read the saved backtest and write a CSV comparison for every horizon."""
    with Path(config_path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    settings = config["metrics"]
    results = pd.read_parquet(config["backtest"]["output_path"])
    tables = evaluation_tables(results, settings["benchmark"], mcs=settings["mcs"])
    directory = Path(settings["output_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    for horizon, table in tables.items():
        table.to_csv(directory / f"metrics_h{horizon}.csv")
    return tables
