"""Pulizia e validazione dei prezzi.

Principio guida: si usa solo informazione disponibile *fino a quel giorno*.
- Forward fill (ultimo prezzo noto) = ammesso, e solo per buchi brevi.
- Backward fill (prezzo futuro usato nel passato) = vietato: è look-ahead bias.
- I NaN prima della quotazione di un ETF restano NaN: l'ETF "non esisteva ancora".
"""

from __future__ import annotations

import pandas as pd


class DataQualityError(ValueError):
    """Errore sollevato quando i prezzi non rispettano il formato atteso."""


def fill_short_gaps(prices: pd.DataFrame, max_gap: int) -> pd.DataFrame:
    """Forward fill solo dei buchi lunghi al massimo `max_gap` righe consecutive.

    A differenza di `ffill(limit=n)`, un buco più lungo di `max_gap` viene lasciato
    interamente NaN invece di essere riempito a metà: è meglio sapere che il dato
    manca che inventarsi settimane di prezzi piatti (che abbatterebbero la volatilità).
    """
    if max_gap < 0:
        raise ValueError("max_gap deve essere >= 0")
    filled = prices.ffill()
    is_na = prices.isna()
    # Per ogni colonna: (~na).cumsum() è un identificativo che cambia a ogni valore valido,
    # quindi raggruppa ogni blocco consecutivo di NaN; la somma dei True = lunghezza del buco.
    gap_len = is_na.apply(lambda s: s.groupby((~s).cumsum()).transform("sum"))
    # Teniamo il valore riempito solo dove il buco è corto; altrove torniamo all'originale.
    keep_fill = is_na & (gap_len <= max_gap)
    return prices.where(~keep_fill, filled)


def clean_prices(prices: pd.DataFrame, max_ffill_days: int = 5) -> pd.DataFrame:
    """Pulisce un DataFrame di prezzi in formato canonico.

    Passi:
    1. ordina per data ed elimina date duplicate (tiene l'ultima);
    2. prezzi <= 0 diventano NaN (impossibili per un ETF);
    3. riempie con forward fill solo i buchi brevi;
    4. elimina le righe in cui *tutti* i ticker sono NaN (es. festività registrate per errore).
    """
    out = prices.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    out = out.where(out > 0)
    out = fill_short_gaps(out, max_ffill_days)
    out = out.dropna(how="all")
    return out


def validate_prices(prices: pd.DataFrame, allow_empty_columns: bool = False) -> None:
    """Controlla che il DataFrame rispetti il formato canonico. Solleva DataQualityError.

    `allow_empty_columns=True` accetta ticker senza prezzi: serve quando si legge una
    finestra temporale precedente alla quotazione di un ETF.
    """
    if prices.empty:
        raise DataQualityError("DataFrame dei prezzi vuoto.")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise DataQualityError("L'indice deve essere un DatetimeIndex.")
    if prices.index.tz is not None:
        raise DataQualityError("L'indice non deve avere timezone.")
    if not prices.index.is_monotonic_increasing:
        raise DataQualityError("Le date devono essere in ordine crescente.")
    if prices.index.has_duplicates:
        raise DataQualityError("Ci sono date duplicate.")
    if prices.columns.has_duplicates:
        raise DataQualityError("Ci sono ticker duplicati.")
    if (prices <= 0).any().any():
        raise DataQualityError("Ci sono prezzi <= 0.")
    empty_cols = prices.columns[prices.isna().all()].tolist()
    if empty_cols and not allow_empty_columns:
        raise DataQualityError(f"Ticker senza alcun prezzo: {empty_cols}")


def suspicious_returns(prices: pd.DataFrame, threshold: float = 0.15) -> pd.DataFrame:
    """Rendimenti giornalieri in valore assoluto sopra `threshold`.

    Un ETF diversificato raramente si muove più del 10-15% in un giorno: valori
    del genere sono spesso errori del fornitore (prezzo sbagliato, split non gestito).
    La funzione non corregge nulla, segnala soltanto: decidere è compito umano.
    """
    rets = prices.pct_change(fill_method=None)
    rets.index.name, rets.columns.name = "date", "ticker"
    # Da wide (una colonna per ticker) a long (righe date, ticker, return).
    long = rets.reset_index().melt(id_vars="date", var_name="ticker", value_name="return")
    flagged = long[long["return"].abs() > threshold]
    return flagged.sort_values(["date", "ticker"]).reset_index(drop=True)
