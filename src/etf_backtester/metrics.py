"""Metriche di performance e rischio.

Convenzioni:
- `equity`: serie del valore del portafoglio (il primo valore è il capitale iniziale).
- `returns`: rendimenti giornalieri semplici.
- Annualizzazione con 252 giorni di borsa; `risk_free` è un tasso ANNUO.
- Se una metrica non è definita (es. volatilità zero) si restituisce NaN.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def _daily_rate(annual_rate: float) -> float:
    return float((1.0 + annual_rate) ** (1.0 / TRADING_DAYS) - 1.0)


def returns_from_equity(equity: pd.Series) -> pd.Series:
    return equity.pct_change().dropna()


def cagr(equity: pd.Series) -> float:
    """Compound Annual Growth Rate, sugli anni di calendario effettivi."""
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    if years <= 0:
        return float("nan")
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0)


def annualized_volatility(returns: pd.Series) -> float:
    return float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS))


def sharpe_ratio(returns: pd.Series, risk_free: float = 0.0) -> float:
    """(media rendimenti in eccesso / dev. standard) x radice(252)."""
    excess = returns - _daily_rate(risk_free)
    std = excess.std(ddof=1)
    if not std > 0:
        return float("nan")
    return float(excess.mean() / std * np.sqrt(TRADING_DAYS))


def sortino_ratio(returns: pd.Series, risk_free: float = 0.0) -> float:
    """Come lo Sharpe, ma al denominatore c'è solo la deviazione al ribasso.

    Downside deviation = radice(media(min(eccesso, 0)^2)), calcolata su TUTTI i giorni.
    """
    excess = returns - _daily_rate(risk_free)
    downside = np.sqrt((excess.clip(upper=0.0) ** 2).mean())
    if not downside > 0:
        return float("nan")
    return float(excess.mean() / downside * np.sqrt(TRADING_DAYS))


def drawdown_series(equity: pd.Series) -> pd.Series:
    """Distanza percentuale (<= 0) dal massimo storico raggiunto fino a quel giorno."""
    return equity / equity.cummax() - 1.0


def max_drawdown(equity: pd.Series) -> float:
    return float(drawdown_series(equity).min())


def summary(equity: pd.Series, risk_free: float = 0.0) -> pd.Series:
    """Metriche assolute di una singola linea di equity."""
    rets = returns_from_equity(equity)
    return pd.Series(
        {
            "CAGR": cagr(equity),
            "Volatility": annualized_volatility(rets),
            "Sharpe": sharpe_ratio(rets, risk_free),
            "Sortino": sortino_ratio(rets, risk_free),
            "Max Drawdown": max_drawdown(equity),
        },
        name=equity.name,
    )


def relative_metrics(equity: pd.Series, benchmark: pd.Series) -> pd.Series:
    """Confronto con un benchmark sulle date comuni.

    - Excess CAGR: differenza di CAGR.
    - Tracking error: volatilità annua della differenza di rendimenti giornalieri.
    - Information ratio: rendimento attivo medio annuo / tracking error.
    - Beta: sensibilità ai movimenti del benchmark (1 = si muove come lui).
    """
    eq, bm = align_equities({"p": equity, "b": benchmark}).values()
    rp, rb = returns_from_equity(eq), returns_from_equity(bm)
    active = rp - rb
    te = annualized_volatility(active)
    var_b = rb.var(ddof=1)
    return pd.Series(
        {
            "Excess CAGR": cagr(eq) - cagr(bm),
            "Tracking Error": te,
            "Information Ratio": (active.mean() * TRADING_DAYS / te if te > 0 else float("nan")),
            "Beta": rp.cov(rb) / var_b if var_b > 0 else float("nan"),
            "Correlation": rp.corr(rb),
        },
        name=equity.name,
    )


def align_equities(equities: Mapping[str, pd.Series]) -> dict[str, pd.Series]:
    """Taglia tutte le serie sulle date comuni e le riporta a 1 alla prima data.

    Indispensabile per confronti equi: stesse date di inizio e fine per tutti.
    """
    df = pd.DataFrame(dict(equities)).dropna()
    if df.empty:
        raise ValueError("Le serie di equity non hanno date in comune.")
    df = df / df.iloc[0]
    return {name: df[name].rename(name) for name in df.columns}


def compare(
    equities: Mapping[str, pd.Series],
    benchmark: str | None = None,
    risk_free: float = 0.0,
) -> pd.DataFrame:
    """Tabella di confronto: una riga per metrica, una colonna per portafoglio.

    Se `benchmark` è il nome di una delle serie, aggiunge le metriche relative a quella.
    """
    aligned = align_equities(equities)
    table = pd.DataFrame({name: summary(eq, risk_free) for name, eq in aligned.items()})
    if benchmark is not None:
        if benchmark not in aligned:
            raise KeyError(f"Benchmark '{benchmark}' non presente tra le serie.")
        rel = pd.DataFrame(
            {name: relative_metrics(eq, aligned[benchmark]) for name, eq in aligned.items()}
        )
        table = pd.concat([table, rel])
    return table
