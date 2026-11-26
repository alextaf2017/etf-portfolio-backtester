"""Esegue il backtest delle strategie e stampa la tabella di confronto con i benchmark.

Uso:
    python scripts/run_backtest.py
    python scripts/run_backtest.py --cost-bps 20 --risk-free 0.015
"""

from __future__ import annotations

import argparse

import pandas as pd

from etf_backtester.backtest import BacktestResult, run_backtest
from etf_backtester.config import BENCHMARK, universe_tickers
from etf_backtester.data import load_prices
from etf_backtester.metrics import align_equities, compare
from etf_backtester.strategies import (
    EqualWeight,
    FixedWeights,
    MinimumVariance,
    RiskParity,
    Strategy,
)

PCT_ROWS = ["CAGR", "Volatility", "Max Drawdown", "Excess CAGR", "Tracking Error"]
MAIN_BENCHMARK = "60/40"


def _fmt_table(table: pd.DataFrame) -> pd.DataFrame:
    out = table.copy().astype(object)
    for row in table.index:
        out.loc[row] = [f"{v:.2%}" if row in PCT_ROWS else f"{v:.2f}" for v in table.loc[row]]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--risk-free", type=float, default=0.0, help="Tasso annuo, es. 0.02")
    args = parser.parse_args()

    universe = universe_tickers()
    bm = BENCHMARK.ticker
    prices = load_prices([*universe, bm], common_start=True)

    strategies: list[Strategy] = [
        EqualWeight(),
        MinimumVariance(),
        MinimumVariance(max_weight=0.4),
        RiskParity(),
    ]
    benchmarks: list[tuple[Strategy, list[str]]] = [
        (FixedWeights({bm: 0.6, "SEGA.MI": 0.4}, name=MAIN_BENCHMARK), [bm, "SEGA.MI"]),
        (FixedWeights({bm: 1.0}, name="100% MSCI World"), [bm]),
    ]
    results: list[BacktestResult] = [
        run_backtest(prices[universe], s, cost_bps=args.cost_bps) for s in strategies
    ] + [run_backtest(prices[cols], s, cost_bps=args.cost_bps) for s, cols in benchmarks]

    # Le strategie basate sulla covarianza partono dopo un anno di storia: si confrontano
    # tutte le serie sullo stesso periodo comune.
    aligned = align_equities({r.name: r.equity for r in results})
    start, end = next(iter(aligned.values())).index[[0, -1]]
    table = compare(aligned, benchmark=MAIN_BENCHMARK, risk_free=args.risk_free)

    print(f"Periodo: {start.date()} -> {end.date()}  |  costi {args.cost_bps:g} bps per lato")
    print(f"Metriche relative calcolate rispetto al {MAIN_BENCHMARK}\n")
    print(_fmt_table(table).to_string(), "\n")

    print("Pesi medi nel periodo (dopo la deriva tra un ribilanciamento e l'altro):")
    avg_w = pd.DataFrame(
        {r.name: r.weights.loc[start:].mean() for r in results[: len(strategies)]}
    )
    print(avg_w.map(lambda v: f"{v:.1%}").to_string(), "\n")

    print("Turnover medio annuo e costi totali:")
    for r in results[: len(strategies)]:
        trades = r.turnover.loc[start:].iloc[1:]  # escluso l'acquisto iniziale
        yearly = trades.groupby(trades.index.year).sum().mean()
        print(f"  {r.name:<24} turnover {yearly:6.1%}/anno   costi {r.costs.sum():.2%}")

    print("\nRendimenti per anno solare:")
    yearly_ret = pd.DataFrame(
        {name: eq.resample("YE").last().pct_change().dropna() for name, eq in aligned.items()}
    )
    yearly_ret.index = yearly_ret.index.year
    print(yearly_ret.map(lambda v: f"{v:+.1%}").to_string())


if __name__ == "__main__":
    main()
