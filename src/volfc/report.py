"""Render the saved walk-forward experiment as figures and a Markdown report."""

from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml
from matplotlib import dates as mdates
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from volfc.data import price_cache_path
from volfc.metrics import evaluation_tables
from volfc.models.base import _DEFAULT_CONFIG_PATH

MODEL_LABELS = {
    "naive": "Naive",
    "ewma": "EWMA",
    "garch": "GARCH",
    "gjr_garch": "GJR-GARCH",
    "har": "HAR",
    "harx": "HAR-X",
    "lgbm": "LightGBM",
}
COLORS = ("#0072B2", "#C35300", "#009176", "#A34D83", "#80621D", "#6757A0", "#5687A1")


def volatility_series(rows: pd.DataFrame, annualization_days: int) -> pd.DataFrame:
    """Return one horizon's forecast and forward realized volatility in percent at origin t."""
    if rows["horizon"].nunique() != 1 or annualization_days <= 0:
        raise ValueError("Select one horizon and a positive annualization factor")
    panel = rows.pivot(index="date", columns="model", values="forecast").sort_index()
    realized = rows.groupby("date")["realization"]
    if realized.nunique().gt(1).any():
        raise ValueError("Models must share the same realization at each origin")
    panel["Realized"] = realized.first()
    if panel.lt(0).any().any():
        raise ValueError("Daily variance must be nonnegative")
    return 100 * np.sqrt(panel * annualization_days)


def cached_vix(data: dict) -> pd.Series:
    """Read the benchmark close in its original annualized percentage points."""
    path = price_cache_path(
        data["benchmark_ticker"], data["start"], data["end"], Path(data["cache_dir"])
    )
    return pd.read_parquet(path, columns=["Close"])["Close"].rename(
        data["benchmark_ticker"]
    )


def benchmark_at_origin(rows: pd.DataFrame, data: dict) -> pd.Series:
    """Read the benchmark stored with the run, falling back to the cache for legacy files."""
    if "benchmark_close" not in rows:
        return cached_vix(data)
    closes = rows.groupby("date")["benchmark_close"]
    if closes.nunique().gt(1).any():
        raise ValueError("Benchmark closes disagree at the same origin")
    return closes.first().rename(data["benchmark_ticker"])


def _style(ax: Axes) -> None:
    """Keep the scale and grid readable across report panels."""
    ax.grid(axis="y", color="#DAE1E5", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#BBC5CC")
    ax.tick_params(length=0, pad=5, labelcolor="#394955")


def _stress_figure(rows: pd.DataFrame, days: int, year: int, ticker: str) -> Figure:
    """Compare projected and subsequently realized volatility for each horizon in a year."""
    groups = rows.groupby("horizon")
    fig = Figure(figsize=(12, 3 * len(groups) + 1), layout="constrained")
    axes = fig.subplots(len(groups), sharex=True, squeeze=False)[:, 0]
    fig.suptitle(f"{ticker}  /  {year} stress period", fontsize=18, fontweight="bold")
    for ax, (h, group) in zip(axes, groups, strict=True):
        panel = volatility_series(group, days)
        ax.plot(
            panel.index,
            panel["Realized"],
            color="#15242F",
            linewidth=2,
            label="Realized",
        )
        for i, model in enumerate(panel.drop(columns="Realized")):
            ax.plot(
                panel.index,
                panel[model],
                linewidth=1.2,
                color=COLORS[i % len(COLORS)],
                label=MODEL_LABELS.get(model, model),
            )
        ax.set_title(f"{h}-session horizon", loc="left")
        ax.set_ylabel("Annualized vol. (%)")
        ax.set_ylim(bottom=0)
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncols=len(labels),
        frameon=False,
        fontsize=9,
    )
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axes[-1].set_xlabel("Forecast origin")
    return fig


def loss_figure(
    tables: dict[int, pd.DataFrame], benchmark: str, detail_limit: float | None = None
) -> Figure:
    """Plot all relative QLIKE scores against the benchmark value of one."""
    scores = pd.DataFrame({f"h = {h}": t["qlike_relative"] for h, t in tables.items()})
    detail = detail_limit is not None and scores.gt(detail_limit).any().any()
    fig = Figure(figsize=(10, 8 if detail else 5), layout="constrained")
    axes = fig.subplots(2 if detail else 1, squeeze=False)[:, 0]
    fig.suptitle("Relative QLIKE by forecast horizon", fontweight="bold")
    for ax in axes:
        scores.rename(index=MODEL_LABELS).plot.bar(
            ax=ax, rot=0, width=0.75, color=list(COLORS), zorder=2
        )
        ax.axhline(1, color="#263238", linestyle="--", linewidth=1)
        ax.set_ylabel(f"Mean loss / {MODEL_LABELS.get(benchmark, benchmark)} mean loss")
        ax.set_xlabel("")
        _style(ax)
    axes[0].legend(frameon=False, ncols=len(tables))
    if detail:
        axes[0].set_ylim(0, detail_limit)
        axes[0].set_title(
            "Detail near the benchmark · higher bars continue beyond the axis",
            loc="left",
        )
        axes[1].get_legend().remove()
        if scores.min().min() > 0:
            axes[1].set_yscale("log")
        axes[1].set_title(f"Full range · {axes[1].get_yscale()} scale", loc="left")
    return fig


def _vix_figure(panel: pd.DataFrame, vix: pd.Series, horizon: int) -> Figure:
    """Compare each model with the VIX close at the same origin on shared axes."""
    aligned = vix.reindex(panel.index)
    if not aligned.notna().any():
        raise ValueError("No benchmark closes overlap the forecast origins")
    models = panel.drop(columns="Realized").columns
    fig = Figure(figsize=(12, 2.6 * ceil(len(models) / 2) + 1), layout="constrained")
    axes = fig.subplots(
        ceil(len(models) / 2), 2, sharex=True, sharey=True, squeeze=False
    ).ravel()
    fig.suptitle(
        f"{horizon}-session forecasts and {vix.name} at the forecast origin",
        fontsize=16,
        fontweight="bold",
    )
    for i, model in enumerate(models):
        ax = axes[i]
        ax.plot(
            panel.index,
            aligned,
            color="#89969D",
            alpha=0.9,
            linewidth=1.1,
            label=f"{vix.name} close",
        )
        ax.plot(
            panel.index,
            panel[model],
            color=COLORS[i % len(COLORS)],
            linewidth=0.9,
            label="Forecast",
        )
        ax.set_title(MODEL_LABELS.get(model, model), loc="left")
        ax.set_ylim(bottom=0)
        _style(ax)
    for ax in axes[len(models) :]:
        ax.set_visible(False)
    axes[0].legend(frameon=False)
    fig.supylabel("Annualized volatility (%)")
    fig.supxlabel("Forecast origin")
    return fig


def generate_report(config_path: str | Path = _DEFAULT_CONFIG_PATH) -> Path:
    """Build the report from a single saved backtest and cached benchmark snapshot."""
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    settings, metrics, data = config["report"], config["metrics"], config["data"]
    directory = Path(settings["output_dir"])
    rows = pd.read_parquet(config["backtest"]["output_path"])
    data = data | rows.attrs.get("experiment", {}).get("data", {})
    tables = evaluation_tables(rows, metrics["benchmark"], mcs=metrics["mcs"])
    days, horizon = settings["annualization_days"], settings["vix_horizon"]
    sections = [
        f"# {data['ticker']} volatility forecast report",
        (
            f"Forecast origins span {rows.date.min():%Y-%m-%d} through {rows.date.max():%Y-%m-%d}. "
            f"Volatility is shown as 100 × √({days} × mean daily variance). "
            "Each realized series uses the subsequent trading sessions and is plotted at the forecast origin."
        ),
    ]
    if "experiment" not in rows.attrs:
        sections.append(
            "This file has no recorded experiment settings. Asset labels use the current configuration."
        )
    if "benchmark_close" not in rows:
        sections.append(
            "The benchmark comparison uses the current market-data cache because the file contains no benchmark snapshot."
        )
    sections.append("## Stress periods")
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp)
        for year in settings["stress_years"]:
            group = rows.loc[rows.date.dt.year == year]
            if group.empty:
                sections.append(f"The backtest contains no forecast origins in {year}.")
                continue
            name = f"stress_{year}.png"
            _stress_figure(group, days, year, data["ticker"]).savefig(
                stage / name, dpi=150
            )
            sections.append(f"![Forecasts and realizations in {year}]({name})")
        loss_figure(
            tables, metrics["benchmark"], settings.get("qlike_detail_limit")
        ).savefig(stage / "relative_qlike.png", dpi=150)
        sections.extend(
            [
                "## Relative QLIKE",
                "Values below one indicate a lower mean loss than the benchmark.",
                "![Relative QLIKE by model and horizon](relative_qlike.png)",
                "## Implied volatility comparison",
            ]
        )
        if horizon in tables:
            panel = volatility_series(rows.loc[rows.horizon == horizon], days)
            _vix_figure(panel, benchmark_at_origin(rows, data), horizon).savefig(
                stage / "vix_comparison.png", dpi=150
            )
            sections.extend(
                [
                    f"Model forecasts cover {horizon} trading sessions. The benchmark close is in annualized percentage points. For SPY, VIX measures 30-calendar-day SPX option-implied volatility including overnight risk. Both series use the same origin date.",
                    "![Forecast volatility and benchmark close](vix_comparison.png)",
                ]
            )
        else:
            sections.append(f"The backtest contains no {horizon}-session forecast.")
        sections.extend(
            [
                "## Evaluation",
                f"Loss ratios and two-sided DM tests use {metrics['benchmark']} as benchmark. Negative DM statistics favor the candidate. The MZ joint p-value tests intercept zero and slope one. A dash denotes an undefined statistic.",
                "Holm-adjusted DM p-values cover both losses, all horizons and all challengers. MCS uses a separate family per loss and horizon. An internal gap in the common sample leaves its MCS undefined.",
            ]
        )
        for h, table in tables.items():
            sections.append(
                f"### {h}-session horizon · {int(table.n.iloc[0]):,} common origins"
            )
            for prefix, title in [
                ("mse", "Squared error"),
                ("qlike", "QLIKE"),
                ("mz", "Mincer–Zarnowitz"),
            ]:
                subset = table.filter(regex=f"^{prefix}(_|$)").copy()
                for col in subset.filter(like="_included"):
                    subset[col] = (
                        subset[col].map({True: "yes", False: "no"}).fillna("—")
                    )
                for col in subset.select_dtypes(include="number"):
                    subset[col] = subset[col].map(
                        lambda value: "—" if pd.isna(value) else format(value, ".5g")
                    )
                sections.extend(
                    [f"**{title}**", subset.to_markdown(disable_numparse=True)]
                )
        report = "report.md"
        (stage / report).write_text("\n\n".join(sections) + "\n", encoding="utf-8")
        for file in stage.iterdir():
            file.replace(directory / file.name)
    return directory / report
