"""Ranking momentum: quali ETF sono saliti di più negli ultimi 6 e 12 mesi.

Il momentum è una delle anomalie più documentate in finanza: gli asset che hanno
sovraperformato negli ultimi 6-12 mesi tendono, in media, a continuare a farlo
nei mesi successivi (Jegadeesh & Titman 1993; Moskowitz, Ooi & Pedersen 2012).
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

DEFAULT_LOOKBACKS: dict[str, int] = {"6M": 126, "12M": 252}  # giorni di borsa


def momentum_table(
    prices: pd.DataFrame, lookbacks: Mapping[str, int] | None = None, skip: int = 0
) -> pd.DataFrame:
    """Rendimenti su più orizzonti, punteggio medio e posizione in classifica.

    Args:
        lookbacks: etichetta -> numero di giorni di borsa.
        skip: giorni più recenti da escludere. In letteratura si usa spesso skip=21
            ("12-1 momentum") perché sull'ultimo mese c'è un leggero effetto inverso
            (short-term reversal). Default 0: rendimento fino all'ultima chiusura.

    Returns:
        DataFrame ordinato per `rank` (1 = momentum più forte). ETF senza storia
        sufficiente hanno NaN e finiscono in fondo.
    """
    lookbacks = dict(lookbacks or DEFAULT_LOOKBACKS)
    filled = prices.ffill()  # solo valori passati: nessun look-ahead
    end = len(filled) - 1 - skip
    if end < 0:
        raise ValueError("Storia insufficiente per lo skip richiesto.")

    table = pd.DataFrame(index=prices.columns)
    for label, n in lookbacks.items():
        if end - n < 0:
            table[label] = float("nan")
            continue
        table[label] = filled.iloc[end] / filled.iloc[end - n] - 1.0
    table["score"] = table[list(lookbacks)].mean(axis=1, skipna=False)
    table["rank"] = table["score"].rank(ascending=False, method="min").astype("Int64")
    table.index.name = "ticker"
    return table.sort_values("rank", na_position="last")
