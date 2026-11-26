"""Stima della matrice di covarianza dei rendimenti.

La covarianza campionaria stimata su pochi dati è rumorosa e gli ottimizzatori
(soprattutto la minima varianza) tendono a "fidarsi" proprio degli errori di stima.
Lo shrinkage di Ledoit-Wolf la combina con un target semplice e stabile:

    Sigma_shrunk = (1 - delta) * S + delta * mu * I

dove S è la covarianza campionaria, mu * I è una matrice diagonale con la varianza
media sulla diagonale, e delta in [0, 1] è scelto dai dati per minimizzare l'errore
atteso di stima (Ledoit & Wolf, 2004, "A well-conditioned estimator for
large-dimensional covariance matrices").
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from etf_backtester.metrics import TRADING_DAYS

CovMethod = Literal["sample", "ledoit_wolf"]


def ledoit_wolf(returns: np.ndarray) -> tuple[np.ndarray, float]:
    """Covarianza con shrinkage di Ledoit-Wolf verso mu * I.

    Args:
        returns: matrice n_osservazioni x n_asset.

    Returns:
        (matrice di covarianza, intensità di shrinkage delta in [0, 1]).
    """
    x = returns - returns.mean(axis=0)
    n, p = x.shape
    sample = x.T @ x / n
    mu = np.trace(sample) / p
    target = mu * np.eye(p)

    # delta^2: quanto S è lontana dal target (norma di Frobenius al quadrato)
    d2 = float(((sample - target) ** 2).sum())
    # beta^2: varianza stimata di S, cioè quanto è rumorosa la stima campionaria
    b2 = sum(float(((np.outer(row, row) - sample) ** 2).sum()) for row in x) / n**2
    b2 = min(b2, d2)
    shrinkage = 0.0 if d2 == 0 else b2 / d2
    return (1 - shrinkage) * sample + shrinkage * target, shrinkage


def estimate_covariance(returns: pd.DataFrame, method: CovMethod = "ledoit_wolf") -> pd.DataFrame:
    """Covarianza annualizzata dei rendimenti giornalieri (righe = giorni, colonne = ticker)."""
    if returns.isna().any().any():
        raise ValueError("I rendimenti non devono contenere NaN.")
    if len(returns) < 2:
        raise ValueError("Servono almeno 2 osservazioni.")
    values = returns.to_numpy()
    if method == "sample":
        cov = np.cov(values, rowvar=False, ddof=1)
    elif method == "ledoit_wolf":
        cov, _ = ledoit_wolf(values)
    else:
        raise ValueError(f"Metodo di stima sconosciuto: {method}")
    cov = np.atleast_2d(cov) * TRADING_DAYS
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)
