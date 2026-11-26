"""Supporto alla dashboard Streamlit: calcoli in `core`, grafici Plotly in `charts`.

`core` non importa Streamlit né Plotly; `charts` richiede l'extra `app`
(pip install -e ".[app]").
"""

from etf_backtester.dashboard.core import (
    BENCHMARKS,
    STRATEGY_KEYS,
    PriceData,
    backtest_benchmark,
    backtest_strategy,
    ensure_prices,
    latest_targets,
    trading_summary,
    window,
    yearly_returns,
)

__all__ = [
    "BENCHMARKS",
    "STRATEGY_KEYS",
    "PriceData",
    "backtest_benchmark",
    "backtest_strategy",
    "ensure_prices",
    "latest_targets",
    "trading_summary",
    "window",
    "yearly_returns",
]
