"""Strategie basate sul rischio: minima varianza e risk parity.

Entrambe usano SOLO la matrice di covarianza (volatilità e correlazioni), mai i
rendimenti attesi: stimare i rendimenti futuri è molto più difficile e rumoroso
che stimarne il rischio.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from etf_backtester.strategies.covariance import CovMethod, estimate_covariance


def risk_contributions(weights: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Quota del rischio (varianza) del portafoglio dovuta a ciascun asset. Somma a 1.

    RC_i = w_i * (Sigma w)_i / (w' Sigma w)
    """
    marginal = cov @ weights
    total = float(weights @ marginal)
    return np.asarray(weights * marginal / total)


def min_variance_weights(cov: np.ndarray, max_weight: float = 1.0) -> np.ndarray:
    """Pesi long-only che minimizzano w' Sigma w con somma 1 e 0 <= w_i <= max_weight."""
    n = cov.shape[0]
    if max_weight * n < 1 - 1e-12:
        raise ValueError(
            f"max_weight={max_weight} troppo basso per {n} asset: somma 1 impossibile."
        )
    # Riscalare la matrice non cambia la soluzione ma porta la funzione obiettivo a ~1:
    # i criteri di arresto dell'ottimizzatore diventano più precisi.
    cov = cov / np.mean(np.diag(cov))
    result = minimize(
        fun=lambda w: w @ cov @ w,
        jac=lambda w: 2 * cov @ w,
        x0=np.full(n, 1.0 / n),
        method="SLSQP",
        bounds=[(0.0, max_weight)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(n)}],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    if not result.success:
        raise RuntimeError(f"Ottimizzazione minima varianza fallita: {result.message}")
    w = np.clip(result.x, 0.0, None)
    return np.asarray(w / w.sum())


def risk_parity_weights(cov: np.ndarray, max_iter: int = 100) -> np.ndarray:
    """Pesi a contributo di rischio uguale (Equal Risk Contribution).

    Formulazione convessa di Spinu (2013): si minimizza
        f(y) = 1/2 y' Sigma y - b' log(y),   con b_i = 1/n e y > 0
    Al minimo il gradiente è zero: (Sigma y)_i = b_i / y_i, cioè y_i (Sigma y)_i è
    uguale per tutti gli asset. Normalizzando y a somma 1 si ottengono i pesi.

    Si risolve con il metodo di Newton smorzato (gradiente g = Sigma y - b/y, hessiana
    H = Sigma + diag(b/y^2), sempre definita positiva). Criterio di arresto: il
    "decremento di Newton" lambda^2 = g' H^-1 g, che stima il doppio della distanza
    f(y) - f(ottimo) (Boyd & Vandenberghe, Convex Optimization, par. 9.5).
    """
    n = cov.shape[0]
    b = np.full(n, 1.0 / n)

    def f(y: np.ndarray) -> float:
        return float(0.5 * y @ cov @ y - b @ np.log(y))

    # Partenza: inverso della volatilità, scalato in modo che y' Sigma y = 1
    # (all'ottimo vale sum(b) = 1, quindi partiamo già alla scala giusta).
    y = 1.0 / np.sqrt(np.diag(cov))
    y /= np.sqrt(y @ cov @ y)

    for _ in range(max_iter):
        grad = cov @ y - b / y
        step = np.linalg.solve(cov + np.diag(b / y**2), grad)
        decrement = float(grad @ step)
        if decrement < 1e-14:
            # Già nella zona di convergenza quadratica: ultimo passo pieno e fine.
            # (Il line search qui fallirebbe: f è esatta fino alla precisione macchina.)
            y = y - step
            break
        # Backtracking: dimezza il passo finché y resta positivo e f scende abbastanza.
        t = 1.0
        while np.any(y - t * step <= 0):
            t *= 0.5
        f0 = f(y)
        while f(y - t * step) > f0 - 1e-4 * t * decrement:
            t *= 0.5
        y = y - t * step
    else:
        raise RuntimeError(f"Risk parity: Newton non converge in {max_iter} iterazioni.")

    w = y / y.sum()
    # Verifica finale: meglio un errore esplicito che pesi sbagliati in silenzio.
    rc = risk_contributions(w, cov)
    if np.any(y <= 0) or np.max(np.abs(rc * n - 1)) > 1e-8:
        raise RuntimeError("Risk parity: soluzione non valida (contributi di rischio diversi).")
    return np.asarray(w)


class _CovarianceStrategy:
    """Logica comune: finestra di stima, selezione degli asset, stima della covarianza."""

    name = "Covariance Strategy"

    def __init__(self, lookback: int = 252, cov_method: CovMethod = "ledoit_wolf") -> None:
        if lookback < 2:
            raise ValueError("lookback deve essere >= 2")
        self.lookback = lookback
        self.cov_method: CovMethod = cov_method
        self.min_history = lookback + 1  # servono lookback+1 prezzi per lookback rendimenti

    def weights(self, history: pd.DataFrame) -> pd.Series:
        window = history.iloc[-(self.lookback + 1) :]
        returns = window.pct_change(fill_method=None).iloc[1:]
        # Solo ETF con dati completi nella finestra (esclusi quelli quotati da poco).
        returns = returns.dropna(axis=1, how="any")
        if returns.shape[1] == 0:
            raise ValueError(f"{self.name}: nessun ETF con {self.lookback} giorni di dati.")
        if returns.shape[1] == 1:
            return pd.Series(1.0, index=returns.columns)
        cov = estimate_covariance(returns, self.cov_method)
        return pd.Series(self._optimize(cov.to_numpy()), index=returns.columns)

    def _optimize(self, cov: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class MinimumVariance(_CovarianceStrategy):
    """Portafoglio long-only a varianza minima.

    `max_weight` limita la concentrazione: senza limite la strategia tende a mettere
    quasi tutto sugli asset meno volatili (qui le obbligazioni).
    """

    name = "Min Variance"

    def __init__(
        self, lookback: int = 252, cov_method: CovMethod = "ledoit_wolf", max_weight: float = 1.0
    ) -> None:
        super().__init__(lookback, cov_method)
        self.max_weight = max_weight
        if max_weight < 1.0:
            self.name = f"Min Variance (max {max_weight:.0%})"

    def _optimize(self, cov: np.ndarray) -> np.ndarray:
        return min_variance_weights(cov, self.max_weight)


class RiskParity(_CovarianceStrategy):
    """Ogni ETF contribuisce in egual misura alla varianza del portafoglio."""

    name = "Risk Parity"

    def _optimize(self, cov: np.ndarray) -> np.ndarray:
        return risk_parity_weights(cov)
