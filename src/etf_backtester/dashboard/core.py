"""Logica della dashboard, indipendente da Streamlit (quindi testabile con pytest).

L'app Streamlit (`streamlit_app.py`) si occupa solo di widget e layout e chiama
queste funzioni.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from etf_backtester.alerts import target_weights_asof
from etf_backtester.backtest import BacktestResult, run_backtest
from etf_backtester.config import BENCHMARK, PRICES_PATH, universe_tickers
from etf_backtester.data import load_prices, update_prices
from etf_backtester.metrics import align_equities
from etf_backtester.strategies import FixedWeights, make_strategy

# Benchmark a pesi fissi, ribilanciati ogni mese come le strategie.
BENCHMARKS: dict[str, dict[str, float]] = {
    "60/40": {BENCHMARK.ticker: 0.6, "SEGA.MI": 0.4},
    "100% MSCI World": {BENCHMARK.ticker: 1.0},
}

# Chiavi del registro strategie, nell'ordine in cui compaiono nella UI.
STRATEGY_KEYS: tuple[str, ...] = (
    "equal_weight",
    "min_variance",
    "min_variance_capped",
    "risk_parity",
)


@dataclass(frozen=True)
class PriceData:
    """Prezzi più informazioni sulla loro provenienza, da mostrare all'utente."""

    prices: pd.DataFrame
    downloaded: bool  # True se scaricati ora, False se letti dalla cache
    warning: str | None = None  # es. download fallito, uso dati vecchi


def ensure_prices(
    path: Path = PRICES_PATH,
    max_age: dt.timedelta = dt.timedelta(hours=20),
    updater: Callable[[Path], object] | None = None,
    now: dt.datetime | None = None,
) -> PriceData:
    """Restituisce i prezzi, scaricandoli se la cache manca o è più vecchia di `max_age`.

    Su Streamlit Cloud il Parquet non è nel repository (è in .gitignore): al primo
    avvio viene scaricato. Se il download fallisce ma una cache esiste, si usa quella
    con un avviso invece di mandare in errore la dashboard.
    """
    update = updater if updater is not None else (lambda p: update_prices(path=p))
    now = now if now is not None else dt.datetime.now()

    if path.exists():
        age = now - dt.datetime.fromtimestamp(path.stat().st_mtime)
        if age <= max_age:
            return PriceData(load_prices(path=path), downloaded=False)

    try:
        update(path)
    except Exception as exc:  # rete assente, Yahoo che limita le richieste, ...
        if not path.exists():
            raise RuntimeError(f"Download dei prezzi non riuscito e nessuna cache: {exc}") from exc
        warning = f"Download non riuscito ({type(exc).__name__}): uso i prezzi in cache."
        return PriceData(load_prices(path=path), downloaded=False, warning=warning)
    return PriceData(load_prices(path=path), downloaded=True)


def backtest_strategy(prices: pd.DataFrame, key: str, cost_bps: float) -> BacktestResult:
    """Backtest di una strategia del registro sull'universo, dalla prima data comune."""
    data = _common_start(prices)[universe_tickers()]
    return run_backtest(data, make_strategy(key), cost_bps=cost_bps)


def backtest_benchmark(prices: pd.DataFrame, name: str, cost_bps: float) -> BacktestResult:
    """Backtest di un benchmark a pesi fissi (vedi `BENCHMARKS`)."""
    weights = BENCHMARKS[name]
    data = _common_start(prices)[list(weights)]
    return run_backtest(data, FixedWeights(weights, name=name), cost_bps=cost_bps)


def _common_start(prices: pd.DataFrame) -> pd.DataFrame:
    """Taglia i prezzi alla prima data in cui TUTTI i ticker (benchmark compreso) quotano.

    Così strategie e benchmark partono dalla stessa data, ed evitiamo i periodi
    iniziali poco liquidi di alcuni ETF (es. SEGA.MI nel 2010-2013).
    """
    started = prices.notna().cummax().all(axis=1).to_numpy()  # tutti hanno già quotato?
    if not started.any():
        raise ValueError("Nessuna data in cui tutti i ticker hanno un prezzo.")
    return prices.iloc[int(np.flatnonzero(started)[0]) :]


def window(
    results: Sequence[BacktestResult], start: pd.Timestamp | None = None
) -> dict[str, pd.Series]:
    """Equity di tutti i risultati sulle date comuni (da `start`), riportate a 1.

    Tagliare un backtest già eseguito è equivalente a rieseguirlo da `start`, perché
    le decisioni di ogni strategia dipendono solo dal passato. Unica differenza: al
    taglio il portafoglio è già investito, quindi non si paga il costo d'ingresso.
    """
    equities = {r.name: r.equity.loc[start:] if start is not None else r.equity for r in results}
    return align_equities(equities)


def yearly_returns(equities: Mapping[str, pd.Series]) -> pd.DataFrame:
    """Rendimento per anno solare (righe = anni, colonne = serie).

    Il primo e l'ultimo anno possono essere parziali: si misura dal primo all'ultimo
    giorno disponibile in quell'anno.
    """
    df = pd.DataFrame(dict(equities))
    year_end = df.groupby(pd.DatetimeIndex(df.index).year).last()
    # Valore di partenza di ogni anno = chiusura dell'anno prima (o primo valore della serie).
    year_start = year_end.shift(1)
    year_start.iloc[0] = df.iloc[0]
    out = year_end / year_start - 1.0
    out.index.name = "year"
    return out


def trading_summary(
    results: Sequence[BacktestResult], start: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Turnover medio annuo, costi totali e numero di ribilanciamenti per strategia.

    Il primo acquisto (dalla cassa al portafoglio) è escluso: è uguale per tutti e
    non dice nulla su quanto la strategia "lavora".
    """
    rows = {}
    for r in results:
        keep = r.turnover.index > r.turnover.index[0]  # escluso il primo acquisto
        if start is not None:
            keep &= r.turnover.index >= start
        trades, costs = r.turnover[keep], r.costs[keep]
        years = max(len(trades), 1) / 12  # un ribilanciamento al mese
        rows[r.name] = {
            "Turnover annuo": trades.sum() / years,
            "Costi totali": costs.sum(),
            "Ribilanciamenti": len(trades),
        }
    return pd.DataFrame(rows).T


def latest_targets(prices: pd.DataFrame, keys: Sequence[str]) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Pesi target di ogni strategia all'ultimo fine mese concluso (come negli alert)."""
    data = _common_start(prices)[universe_tickers()]
    columns: dict[str, pd.Series] = {}
    signal_date = pd.Timestamp(data.index[-1])
    for key in keys:
        strategy = make_strategy(key)
        weights, signal_date = target_weights_asof(strategy, data)
        columns[strategy.name] = weights
    return pd.DataFrame(columns), signal_date
