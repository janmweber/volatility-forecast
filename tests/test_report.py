"""Verify offline reporting, variance units, date alignment and interactive filters."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

from volfc.cli import app
from volfc.data import price_cache_path
from volfc.metrics import evaluate
from volfc.report import (
    _vix_figure,
    benchmark_at_origin,
    cached_vix,
    loss_figure,
    volatility_series,
)


def test_loss_plot_retains_extreme_scores_and_benchmark_detail() -> None:
    """Keep both near-benchmark differences and a severe forecast failure visible."""
    tables = {
        1: pd.DataFrame(
            {"qlike_relative": [1.0, 0.9, 1e6]}, index=["garch", "har", "harx"]
        )
    }
    detail, full = loss_figure(tables, "garch", 2.0).axes
    assert detail.get_ylim()[1] == 2.0
    assert full.get_yscale() == "log"
    assert full.patches[-1].get_height() == 1e6


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def experiment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Write a small offline experiment with two stress years and a sparse VIX cache."""
    monkeypatch.chdir(tmp_path)
    config = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))
    config["metrics"]["mcs"] = None
    config_path = Path("configs/default.yaml")
    config_path.parent.mkdir()
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    dates = pd.bdate_range("2020-03-02", periods=30).append(
        pd.bdate_range("2022-03-01", periods=30)
    )
    rng = np.random.default_rng(42)
    parts = []
    for h in config["features"]["target_horizons"]:
        actual = rng.uniform(0.00005, 0.0004, len(dates))
        for model in ["garch", "har"]:
            parts.append(
                pd.DataFrame(
                    {
                        "date": dates,
                        "model": model,
                        "horizon": h,
                        "forecast": actual * rng.uniform(0.8, 1.2, len(dates)),
                        "realization": actual,
                    }
                )
            )
    target = Path(config["backtest"]["output_path"])
    target.parent.mkdir()
    pd.concat(parts, ignore_index=True).to_parquet(target)
    data = config["data"]
    cache = price_cache_path(
        data["benchmark_ticker"], data["start"], data["end"], Path(data["cache_dir"])
    )
    cache.parent.mkdir(parents=True)
    pd.DataFrame({"Close": [30.0, 20.0]}, index=dates[[2, 0]]).to_parquet(cache)
    return config_path


def test_units_and_origin_alignment(experiment: Path) -> None:
    """A missing close remains a gap and an annualized VIX quote retains its units."""
    config = yaml.safe_load(experiment.read_text())
    dates = pd.bdate_range("2020-03-02", periods=3)
    rows = pd.DataFrame(
        {
            "date": dates,
            "horizon": 22,
            "model": "garch",
            "forecast": 0.0001,
            "realization": [0.0004, 0.0004, np.nan],
        }
    )
    panel = volatility_series(rows, 252)
    np.testing.assert_allclose(panel["garch"], np.sqrt(252))
    np.testing.assert_allclose(panel["Realized"], [2 * np.sqrt(252)] * 2 + [np.nan])
    fig = _vix_figure(panel, cached_vix(config["data"]), 22)
    np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(), [20, np.nan, 30])
    np.testing.assert_allclose(fig.axes[0].lines[1].get_ydata(), np.sqrt(252))
    snapshot = benchmark_at_origin(
        rows.assign(benchmark_close=[11.0, 12.0, 13.0]), config["data"]
    )
    np.testing.assert_allclose(snapshot, [11.0, 12.0, 13.0])


def test_report_command(experiment: Path) -> None:
    """Generate the figures and match the rendered QLIKE values to the metrics module."""
    scores = evaluate(experiment)
    result = CliRunner().invoke(app, ["report", "--config", str(experiment)])
    assert result.exit_code == 0, result.exception
    directory = Path("reports")
    document = (directory / "report.md").read_text(encoding="utf-8")
    for name in ["stress_2020", "stress_2022", "relative_qlike", "vix_comparison"]:
        assert f"({name}.png)" in document
        assert (directory / f"{name}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    for h, table in scores.items():
        section = document.split(f"### {h}-session horizon")[1].split("###")[0]
        assert format(table.loc["har", "qlike_relative"], ".5g") in section
        assert all(column in section for column in table if column != "n")


def test_explorer_filters_saved_rows(experiment: Path) -> None:
    """Select a stress year, horizon and model through the real Streamlit widgets."""
    evaluate(experiment)
    Path("results/metrics_h22.csv").write_text("stale file", encoding="utf-8")
    view = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=30)
    view.run()
    assert not view.exception
    view.selectbox[0].set_value(22)
    view.multiselect[0].set_value(["har"])
    view.selectbox[1].set_value("2022")
    view.run()
    assert not view.exception
    assert "Option-implied volatility comparison" in [s.value for s in view.subheader]
    metrics, raw = (widget.value for widget in view.dataframe)
    assert list(metrics.index) == ["har"]
    assert len(raw) == 30
    assert raw.date.dt.year.eq(2022).all() and raw.horizon.eq(22).all()
    assert raw.model.eq("har").all()
    view.multiselect[0].set_value([]).run()
    assert not view.exception and not view.dataframe
    assert "Select a model" in view.info[0].value
