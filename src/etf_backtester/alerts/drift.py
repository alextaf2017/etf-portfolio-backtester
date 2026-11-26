"""Drift: quanto i pesi attuali del portafoglio si sono allontanati dai pesi target."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from etf_backtester.backtest import month_end_dates
from etf_backtester.strategies import Strategy, validate_weights


def current_weights(holdings: Mapping[str, float], last_prices: pd.Series) -> pd.Series:
    """Pesi attuali = valore di ogni posizione / valore totale.

    Nota: l'ultimo prezzo aggiustato coincide con il prezzo di mercato reale
    (gli aggiustamenti per dividendi modificano solo i prezzi passati).
    """
    quantities = pd.Series(dict(holdings), dtype="float64")
    unknown = quantities.index.difference(last_prices.index)
    if len(unknown) > 0:
        raise KeyError(f"Nessun prezzo per gli ETF in portafoglio: {unknown.tolist()}")
    prices = last_prices[quantities.index]
    if prices.isna().any():
        raise ValueError(f"Prezzo mancante per: {prices.index[prices.isna()].tolist()}")
    values = quantities * prices
    return values / values.sum()


def last_completed_month_end(index: pd.DatetimeIndex, asof: pd.Timestamp) -> pd.Timestamp:
    """Ultimo giorno di borsa dell'ultimo mese CONCLUSO prima di `asof`.

    Il mese in corso non conta: finché non è finito non sappiamo quale sarà
    il suo ultimo giorno di borsa. Stessa regola del motore di backtest.
    """
    ends = month_end_dates(index[index <= asof])
    ends = ends[ends.to_period("M") < asof.to_period("M")]
    if len(ends) == 0:
        raise ValueError("Nessun mese concluso nei dati disponibili.")
    return pd.Timestamp(ends[-1])


def target_weights_asof(
    strategy: Strategy, prices: pd.DataFrame, asof: pd.Timestamp | None = None
) -> tuple[pd.Series, pd.Timestamp]:
    """Pesi target decisi dalla strategia all'ultimo ribilanciamento mensile concluso.

    Restituisce (pesi, data della decisione). Come nel backtest, la strategia
    vede solo i prezzi fino alla data della decisione.
    """
    asof = pd.Timestamp(asof) if asof is not None else pd.Timestamp(prices.index[-1])
    signal_date = last_completed_month_end(pd.DatetimeIndex(prices.index), asof)
    history = prices.loc[:signal_date]
    if len(history) < strategy.min_history:
        raise ValueError(
            f"{strategy.name}: servono {strategy.min_history} giorni di storia, "
            f"disponibili {len(history)}."
        )
    return validate_weights(strategy.weights(history), prices.columns), signal_date


def drift_report(current: pd.Series, target: pd.Series, threshold: float = 0.05) -> pd.DataFrame:
    """Tabella: peso attuale, target, differenza e superamento della soglia.

    ETF presenti solo nel target o solo in portafoglio sono trattati con peso 0
    dall'altra parte. Ordinata per differenza assoluta decrescente.
    """
    tickers = current.index.union(target.index)
    cur = current.reindex(tickers).fillna(0.0)
    tgt = target.reindex(tickers).fillna(0.0)
    report = pd.DataFrame({"current": cur, "target": tgt, "diff": cur - tgt})
    report["breach"] = report["diff"].abs() > threshold
    report.index.name = "ticker"
    return report.reindex(report["diff"].abs().sort_values(ascending=False).index)
