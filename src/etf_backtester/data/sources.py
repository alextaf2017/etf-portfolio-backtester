"""Sorgenti di prezzi.

Il resto del progetto dipende solo dal protocollo `PriceSource`, non da yfinance.
Per cambiare fornitore dati basta scrivere una nuova classe con lo stesso metodo `fetch`.

Formato dati "canonico" restituito da ogni sorgente (formato *wide*):
    - index: DatetimeIndex giornaliero, senza timezone, nome "date", ordinato
    - colonne: un ticker per colonna
    - valori: prezzo di chiusura aggiustato (dividendi e split), float
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import pandas as pd


@runtime_checkable
class PriceSource(Protocol):
    """Qualunque oggetto che sappia scaricare prezzi giornalieri."""

    def fetch(
        self, tickers: Sequence[str], start: str | None = None, end: str | None = None
    ) -> pd.DataFrame: ...


class YFinanceSource:
    """Prezzi da Yahoo Finance tramite la libreria `yfinance`.

    Nota: Yahoo è gratuito ma non è una fonte "istituzionale": può avere buchi,
    prezzi errati o cambiare API senza preavviso. Per questo i dati passano sempre
    da `cleaning.validate_prices` e vengono salvati in cache locale.
    """

    def fetch(
        self, tickers: Sequence[str], start: str | None = None, end: str | None = None
    ) -> pd.DataFrame:
        import yfinance as yf  # import locale: chi usa un'altra sorgente non ne ha bisogno

        if not tickers:
            raise ValueError("Nessun ticker richiesto.")

        raw = yf.download(
            list(tickers),
            start=start,
            end=end,  # attenzione: in yfinance `end` è ESCLUSO
            auto_adjust=True,  # Close già aggiustato per dividendi e split
            progress=False,
            threads=True,
        )
        if raw is None or raw.empty:
            raise RuntimeError(f"yfinance non ha restituito dati per {list(tickers)}.")

        # Le versioni recenti restituiscono colonne MultiIndex (campo, ticker).
        if isinstance(raw.columns, pd.MultiIndex):
            prices = raw["Close"]
        else:  # versioni vecchie con un solo ticker
            prices = raw[["Close"]].rename(columns={"Close": tickers[0]})

        missing = set(tickers) - set(prices.columns[prices.notna().any()])
        if missing:
            raise RuntimeError(f"Nessun prezzo scaricato per: {sorted(missing)}")

        return to_canonical(prices)


def to_canonical(prices: pd.DataFrame) -> pd.DataFrame:
    """Porta un DataFrame di prezzi nel formato canonico descritto nel modulo."""
    out = prices.copy()
    out.index = pd.DatetimeIndex(pd.to_datetime(out.index))
    if out.index.tz is not None:
        out.index = out.index.tz_localize(None)
    out.index = out.index.normalize()  # solo la data, niente orario
    out.index.name = "date"
    out.columns = pd.Index([str(c) for c in out.columns], name="ticker")
    return out.sort_index().astype("float64")
