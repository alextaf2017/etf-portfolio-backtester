"""Registro delle strategie per nome: permette di sceglierle da file di configurazione o UI."""

from __future__ import annotations

from collections.abc import Callable

from etf_backtester.strategies.base import Strategy
from etf_backtester.strategies.risk_based import MinimumVariance, RiskParity
from etf_backtester.strategies.simple import EqualWeight

STRATEGY_FACTORIES: dict[str, Callable[[], Strategy]] = {
    "equal_weight": EqualWeight,
    "min_variance": MinimumVariance,
    "min_variance_capped": lambda: MinimumVariance(max_weight=0.4),
    "risk_parity": RiskParity,
}


def make_strategy(key: str) -> Strategy:
    """Crea una strategia dal suo nome (es. "risk_parity")."""
    try:
        return STRATEGY_FACTORIES[key]()
    except KeyError:
        valid = ", ".join(sorted(STRATEGY_FACTORIES))
        raise KeyError(f"Strategia sconosciuta '{key}'. Valori ammessi: {valid}") from None
