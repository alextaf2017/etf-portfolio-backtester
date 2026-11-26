"""Strategie che non richiedono stime statistiche."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd


class EqualWeight:
    """1/N su tutti gli ETF che hanno un prezzo alla data di ribilanciamento.

    Sembra ingenua, ma è un benchmark difficile da battere (DeMiguel, Garlappi e Uppal, 2009):
    non stima nulla, quindi non commette errori di stima.
    """

    name = "Equal Weight"
    min_history = 1

    def weights(self, history: pd.DataFrame) -> pd.Series:
        available = history.iloc[-1].dropna().index
        if len(available) == 0:
            raise ValueError("Nessun ETF con prezzo disponibile alla data di ribilanciamento.")
        return pd.Series(1.0 / len(available), index=available)


class FixedWeights:
    """Pesi costanti decisi a priori, ad esempio 100% MSCI World o un 60/40.

    Utile per i benchmark: passando dallo stesso motore pagano gli stessi costi
    e seguono le stesse regole delle strategie, quindi il confronto è equo.
    """

    min_history = 1

    def __init__(self, weights: Mapping[str, float], name: str = "Fixed Weights") -> None:
        self._weights = pd.Series(dict(weights), dtype="float64")
        self.name = name

    def weights(self, history: pd.DataFrame) -> pd.Series:
        return self._weights.copy()
