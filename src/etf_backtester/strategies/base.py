"""Interfaccia comune delle strategie di allocazione.

Una strategia riceve SOLO la storia dei prezzi fino alla data di ribilanciamento
(inclusa) e restituisce i pesi target. È il motore di backtest a tagliare la storia:
la strategia non ha alcun modo di vedere il futuro.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

_TOL = 1e-9


@runtime_checkable
class Strategy(Protocol):
    """Qualunque oggetto con un nome, una storia minima richiesta e un metodo `weights`."""

    name: str
    min_history: int  # numero minimo di giorni di prezzi per poter calcolare i pesi

    def weights(self, history: pd.DataFrame) -> pd.Series:
        """Pesi target (ticker -> peso). Somma <= 1: il resto è cassa."""
        ...


def validate_weights(weights: pd.Series, universe: pd.Index) -> pd.Series:
    """Controlla i pesi e li riallinea all'universo (ticker mancanti = peso 0).

    Il portafoglio è long-only (niente vendite allo scoperto) e senza leva (somma <= 1).
    """
    unknown = weights.index.difference(universe)
    if len(unknown) > 0:
        raise ValueError(f"Pesi su ticker fuori dall'universo: {unknown.tolist()}")
    w = weights.reindex(universe).fillna(0.0).astype("float64")
    if not np.isfinite(w.to_numpy()).all():
        raise ValueError("Pesi non finiti (NaN o infinito).")
    if (w < -_TOL).any():
        raise ValueError("Pesi negativi non ammessi (portafoglio long-only).")
    if w.sum() > 1 + _TOL:
        raise ValueError(f"La somma dei pesi ({w.sum():.6f}) supera 1: leva non ammessa.")
    return w.clip(lower=0.0)
