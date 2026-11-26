from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest


class FakeSource:
    """Sorgente finta: restituisce un DataFrame prefissato e registra le chiamate."""

    def __init__(self, prices: pd.DataFrame) -> None:
        self.prices = prices
        self.calls: list[tuple[list[str], str | None, str | None]] = []

    def fetch(
        self, tickers: Sequence[str], start: str | None = None, end: str | None = None
    ) -> pd.DataFrame:
        self.calls.append((list(tickers), start, end))
        return self.prices[list(tickers)]


@pytest.fixture
def sample_prices() -> pd.DataFrame:
    """60 giorni lavorativi di prezzi sintetici per 3 ticker; 'CCC' quota dal 21esimo giorno."""
    dates = pd.bdate_range("2024-01-01", periods=60, name="date")
    rng = np.random.default_rng(42)
    rets = rng.normal(0.0003, 0.01, size=(len(dates), 3))
    prices = pd.DataFrame(
        100 * np.exp(np.cumsum(rets, axis=0)),
        index=dates,
        columns=pd.Index(["AAA", "BBB", "CCC"], name="ticker"),
    )
    prices.iloc[:20, 2] = np.nan  # CCC non esisteva ancora
    return prices


@pytest.fixture
def fake_source(sample_prices: pd.DataFrame) -> FakeSource:
    return FakeSource(sample_prices)
