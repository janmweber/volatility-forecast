"""Command-line entry point for volatility forecasting."""

from pathlib import Path
from typing import Annotated

import typer

from volfc.backtest import run_backtest
from volfc.metrics import evaluate
from volfc.models.base import _DEFAULT_CONFIG_PATH
from volfc.report import generate_report

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    """Run volatility forecasting workflows."""


@app.command()
def backtest(
    config: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, readable=True)
    ] = _DEFAULT_CONFIG_PATH,
) -> None:
    """Run the configured walk-forward backtest and save the forecast rows."""
    result = run_backtest(config)
    typer.echo(f"Saved {len(result):,} walk-forward forecast rows.")


@app.command()
def metrics(
    config: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, readable=True)
    ] = _DEFAULT_CONFIG_PATH,
) -> None:
    """Evaluate the saved forecasts and write one comparison table per horizon."""
    tables = evaluate(config)
    typer.echo(f"Saved metrics tables for horizons {list(tables)}.")


@app.command()
def report(
    config: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, readable=True)
    ] = _DEFAULT_CONFIG_PATH,
) -> None:
    """Render the saved backtest as a Markdown report with figures."""
    typer.echo(f"Saved {generate_report(config)}")
