"""Strategie di allocazione."""

from etf_backtester.strategies.base import Strategy, validate_weights
from etf_backtester.strategies.covariance import estimate_covariance, ledoit_wolf
from etf_backtester.strategies.registry import STRATEGY_FACTORIES, make_strategy
from etf_backtester.strategies.risk_based import (
    MinimumVariance,
    RiskParity,
    min_variance_weights,
    risk_contributions,
    risk_parity_weights,
)
from etf_backtester.strategies.simple import EqualWeight, FixedWeights

__all__ = [
    "STRATEGY_FACTORIES",
    "EqualWeight",
    "FixedWeights",
    "MinimumVariance",
    "RiskParity",
    "Strategy",
    "make_strategy",
    "estimate_covariance",
    "ledoit_wolf",
    "min_variance_weights",
    "risk_contributions",
    "risk_parity_weights",
    "validate_weights",
]
