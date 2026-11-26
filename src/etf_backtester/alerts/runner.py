"""Mette insieme drift, momentum, messaggio e invio."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import pandas as pd

from etf_backtester.alerts.drift import current_weights, drift_report, target_weights_asof
from etf_backtester.alerts.message import build_message
from etf_backtester.alerts.momentum import momentum_table
from etf_backtester.alerts.portfolio import PortfolioConfig
from etf_backtester.strategies import make_strategy, validate_weights

SendMode = Literal["breach", "weekly", "always"]


@dataclass(frozen=True)
class AlertResult:
    message: str
    drift: pd.DataFrame
    momentum: pd.DataFrame
    has_breach: bool
    sent: bool


def should_send(mode: SendMode, has_breach: bool, today: dt.date) -> bool:
    """Quando inviare il messaggio.

    - "breach": solo se almeno un ETF supera la soglia di drift;
    - "weekly": come "breach", più un riepilogo ogni lunedì;
    - "always": sempre.
    """
    if mode == "always":
        return True
    if mode == "weekly":
        return has_breach or today.weekday() == 0
    return has_breach


def run_alerts(
    portfolio: PortfolioConfig,
    prices: pd.DataFrame,
    send: Callable[[str], None] | None = None,
    mode: SendMode = "breach",
    today: dt.date | None = None,
) -> AlertResult:
    """Calcola gli alert sui `prices` (universo di ETF) e, se previsto, invia il messaggio.

    Con `send=None` non invia nulla (dry run): utile per i test e per provare in locale.
    """
    last_prices = prices.ffill().iloc[-1]
    current = current_weights(portfolio.holdings, last_prices)

    if portfolio.target is not None:
        target = validate_weights(pd.Series(portfolio.target), prices.columns)
        target_label = "pesi fissi da configurazione"
    else:
        strategy = make_strategy(portfolio.strategy)
        target, signal_date = target_weights_asof(strategy, prices)
        target_label = f"{strategy.name} (ribilanciamento del {signal_date:%d/%m/%Y})"

    drift = drift_report(current, target, portfolio.drift_threshold)
    momentum = momentum_table(prices)
    has_breach = bool(drift["breach"].any())
    message = build_message(
        drift, momentum, pd.Timestamp(prices.index[-1]), target_label, portfolio.drift_threshold
    )

    sent = False
    if send is not None and should_send(mode, has_breach, today or dt.date.today()):
        send(message)
        sent = True
    return AlertResult(message, drift, momentum, has_breach, sent)
