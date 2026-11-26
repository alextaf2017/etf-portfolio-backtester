"""Punto di accesso ai prezzi per tutto il progetto.

- `update_prices`: sorgente -> pulizia -> validazione -> Parquet. Unica funzione che usa la rete.
- `load_prices`:   Parquet -> DataFrame. Unica funzione che il resto del codice deve chiamare.

Separare download e lettura rende i backtest riproducibili e i test indipendenti da internet.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from etf_backtester.config import DEFAULT_START, PRICES_PATH, all_tickers
from etf_backtester.data.cleaning import clean_prices, validate_prices
from etf_backtester.data.sources import PriceSource, YFinanceSource


def save_prices(prices: pd.DataFrame, path: Path = PRICES_PATH) -> None:
    """Salva i prezzi in Parquet con scrittura atomica.

    Si scrive prima su un file temporaneo e poi lo si rinomina: se il processo
    si interrompe a metà, il vecchio file resta intatto invece di essere corrotto.
    """
    validate_prices(prices)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    prices.to_parquet(tmp)
    tmp.replace(path)


def update_prices(
    tickers: Sequence[str] | None = None,
    start: str | None = DEFAULT_START,
    end: str | None = None,
    source: PriceSource | None = None,
    path: Path = PRICES_PATH,
    max_ffill_days: int = 5,
) -> pd.DataFrame:
    """Scarica i prezzi, li pulisce e li salva in `path`. Restituisce i prezzi salvati.

    Scarica sempre l'intero storico: con pochi ETF costa pochi secondi ed evita
    incoerenze se il fornitore ricalcola i prezzi aggiustati del passato
    (succede a ogni nuovo dividendo).
    """
    tickers = list(tickers) if tickers is not None else all_tickers()
    source = source if source is not None else YFinanceSource()

    raw = source.fetch(tickers, start=start, end=end)
    prices = clean_prices(raw, max_ffill_days=max_ffill_days)
    save_prices(prices, path)
    return prices


def load_prices(
    tickers: Sequence[str] | None = None,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    path: Path = PRICES_PATH,
    common_start: bool = False,
) -> pd.DataFrame:
    """Legge i prezzi dalla cache Parquet locale.

    Args:
        tickers: sottoinsieme di ticker; None = tutti quelli salvati.
        start, end: filtro sulle date, entrambi INCLUSI.
        path: file Parquet da leggere.
        common_start: se True, taglia l'inizio alla prima data in cui *tutti* i ticker
            hanno un prezzo (utile per confrontare strategie sullo stesso periodo).

    Returns:
        DataFrame wide: indice = date, colonne = ticker, valori = prezzi aggiustati.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Cache prezzi non trovata in {path}. Esegui prima: python scripts/download_data.py"
        )

    prices = pd.read_parquet(path)

    if tickers is not None:
        missing = [t for t in tickers if t not in prices.columns]
        if missing:
            raise KeyError(f"Ticker non presenti nella cache: {missing}")
        prices = prices[list(tickers)]

    prices = prices.loc[start:end]  # slicing per data: con .loc entrambi gli estremi sono inclusi

    if common_start:
        first_dates = pd.Series({t: prices[t].first_valid_index() for t in prices.columns})
        if first_dates.isna().any():
            raise ValueError("Almeno un ticker non ha prezzi nell'intervallo richiesto.")
        prices = prices.loc[first_dates.max() :]

    prices = prices.dropna(how="all")
    validate_prices(prices, allow_empty_columns=True)
    return prices
