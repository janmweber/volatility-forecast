"""Explore saved forecasts and evaluation metrics from the repository root."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from volfc.metrics import evaluation_tables
from volfc.report import (
    MODEL_LABELS,
    benchmark_at_origin,
    loss_figure,
    volatility_series,
)


@st.cache_data(show_spinner="Scoring saved forecasts")
def saved_scores(
    digest: str, benchmark: str, mcs: dict | None, _rows: pd.DataFrame
) -> dict:
    """Cache full-family inference by the exact Parquet bytes and evaluation settings."""
    return evaluation_tables(_rows, benchmark, mcs=mcs)


st.set_page_config(page_title="Volatility forecasts", layout="wide")
config = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
data, settings = config["data"], config["report"]
source = Path(config["backtest"]["output_path"])
if not source.is_file():
    st.info(
        "Run `volfc backtest` from the repository root to generate the forecast data."
    )
    st.stop()

payload = source.read_bytes()
rows = pd.read_parquet(BytesIO(payload))
data = data | rows.attrs.get("experiment", {}).get("data", {})
st.title(f"{data['ticker']} volatility forecasts")
if "experiment" not in rows.attrs:
    st.caption("Legacy forecast file. Asset labels use the current configuration.")
metrics = config["metrics"]
tables = saved_scores(
    sha256(payload).hexdigest(), metrics["benchmark"], metrics["mcs"], rows
)
horizon = st.sidebar.selectbox(
    "Horizon (trading sessions)", sorted(rows.horizon.unique())
)
rows = rows.loc[rows.horizon == horizon]
available = sorted(rows.model.unique())
selected = st.sidebar.multiselect(
    "Models",
    available,
    default=available,
    format_func=lambda name: MODEL_LABELS.get(name, name),
)
years = [
    str(year) for year in settings["stress_years"] if rows.date.dt.year.eq(year).any()
]
period = st.sidebar.selectbox("Forecast origins", ["Full backtest", *years])
if not selected:
    st.info("Select a model to view its forecasts.")
    st.stop()
rows = rows.loc[rows.model.isin(selected)]
if period != "Full backtest":
    rows = rows.loc[rows.date.dt.year == int(period)]
panel = volatility_series(rows, settings["annualization_days"]).rename(
    columns=MODEL_LABELS
)
st.subheader("Forecast and realized volatility")
st.caption(
    "Realized volatility covers the subsequent trading sessions. Each point is dated at the forecast origin."
)
st.line_chart(panel, x_label="Forecast origin", y_label="Annualized volatility (%)")

if horizon == settings["vix_horizon"]:
    st.subheader("Option-implied volatility comparison")
    try:
        vix = benchmark_at_origin(rows, data).reindex(panel.index)
    except FileNotFoundError:
        st.info("The benchmark price cache is missing.")
    else:
        if "benchmark_close" not in rows:
            st.caption("This legacy comparison uses the current benchmark cache.")
        st.caption(
            f"Forecasts cover {horizon} trading sessions. The VIX close covers 30 calendar days."
        )
        st.line_chart(
            panel.drop(columns="Realized").join(vix),
            x_label="Forecast origin",
            y_label="Annualized volatility (%)",
        )

st.subheader("Full-backtest evaluation")
scores = tables[horizon].loc[selected]
st.pyplot(
    loss_figure(
        {horizon: scores}, metrics["benchmark"], settings.get("qlike_detail_limit")
    )
)
st.dataframe(scores)
with st.expander("Daily variance observations"):
    st.dataframe(rows.sort_values(["date", "model"]), hide_index=True)
