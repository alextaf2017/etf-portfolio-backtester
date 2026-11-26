from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from etf_backtester.backtest import month_end_dates, run_backtest
from etf_backtester.strategies import (
    EqualWeight,
    FixedWeights,
    MinimumVariance,
    RiskParity,
    Strategy,
)


class InverseVolSpy:
    """Strategia di test che USA davvero la storia (pesi ~ 1/volatilità recente)
    e registra l'ultima data che le è stata mostrata."""

    name = "Spy"
    min_history = 21

    def __init__(self) -> None:
        self.seen_last_dates: list[pd.Timestamp] = []

    def weights(self, history: pd.DataFrame) -> pd.Series:
        self.seen_last_dates.append(history.index[-1])
        vol = history.pct_change(fill_method=None).iloc[-20:].std()
        inv = 1 / vol
        return inv / inv.sum()


@pytest.fixture
def toy_prices() -> pd.DataFrame:
    """Esempio calcolabile a mano: A fermo, B raddoppia il 2 febbraio."""
    idx = pd.DatetimeIndex(
        ["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02", "2024-02-29", "2024-03-01"],
        name="date",
    )
    return pd.DataFrame(
        {"A": [100.0] * 6, "B": [100, 100, 100, 200, 200, 200]}, index=idx, dtype="float64"
    )


def test_month_end_dates(toy_prices: pd.DataFrame) -> None:
    expected = pd.DatetimeIndex(["2024-01-31", "2024-02-29", "2024-03-01"])
    assert month_end_dates(toy_prices.index).equals(expected)


def test_hand_computed_example_without_costs(toy_prices: pd.DataFrame) -> None:
    res = run_backtest(toy_prices, EqualWeight(), cost_bps=0, initial_capital=1.0)

    # Segnale 31/01 -> esecuzione 01/02; segnale 29/02 -> esecuzione 01/03;
    # segnale 01/03 (fine marzo nei dati) -> nessun giorno per eseguire, saltato.
    assert res.target_weights.index.tolist() == [
        pd.Timestamp("2024-02-01"),
        pd.Timestamp("2024-03-01"),
    ]
    # La serie parte il giorno prima della prima esecuzione, tutta in cassa.
    assert res.equity.index[0] == pd.Timestamp("2024-01-31")
    # B raddoppia con peso 50% -> portafoglio +50%.
    assert res.equity.iloc[-1] == pytest.approx(1.5)
    # Dopo il rialzo i pesi derivano a 1/3 - 2/3.
    np.testing.assert_allclose(res.weights.loc["2024-02-29"], [1 / 3, 2 / 3])
    # Turnover: 100% per entrare, poi |0.5-1/3| + |0.5-2/3| = 1/3 per ribilanciare.
    np.testing.assert_allclose(res.turnover.to_numpy(), [1.0, 1 / 3])
    np.testing.assert_allclose(res.weights.iloc[-1], [0.5, 0.5])


def test_costs_are_turnover_times_rate(toy_prices: pd.DataFrame) -> None:
    res = run_backtest(toy_prices, EqualWeight(), cost_bps=10, initial_capital=1.0)
    expected = (1 - 0.001) * 1.5 * (1 - 0.001 / 3)
    assert res.equity.iloc[-1] == pytest.approx(expected)
    np.testing.assert_allclose(res.costs.to_numpy(), [0.001, 0.001 / 3])


def test_execution_lag_zero_trades_on_signal_day(toy_prices: pd.DataFrame) -> None:
    res = run_backtest(toy_prices, EqualWeight(), cost_bps=0, execution_lag=0)
    assert res.target_weights.index[0] == pd.Timestamp("2024-01-31")


def test_buy_and_hold_tracks_price(sample_prices: pd.DataFrame) -> None:
    res = run_backtest(sample_prices, FixedWeights({"AAA": 1.0}), cost_bps=0, initial_capital=1.0)
    # Si compra alla chiusura del giorno di esecuzione (seconda data della serie):
    # da lì in poi l'equity replica il prezzo.
    price = sample_prices["AAA"].loc[res.equity.index]
    np.testing.assert_allclose(res.equity.iloc[1:], (price / price.iloc[1]).iloc[1:])


def test_strategy_only_sees_history_up_to_month_end(sample_prices: pd.DataFrame) -> None:
    spy = InverseVolSpy()
    run_backtest(sample_prices[["AAA", "BBB"]], spy)
    month_ends = set(month_end_dates(sample_prices.index))
    assert spy.seen_last_dates
    assert all(d in month_ends for d in spy.seen_last_dates)


@pytest.mark.parametrize(
    "make_strategy",
    [
        EqualWeight,
        InverseVolSpy,
        lambda: MinimumVariance(lookback=60),
        lambda: RiskParity(lookback=60),
    ],
    ids=["equal_weight", "spy", "min_variance", "risk_parity"],
)
def test_no_look_ahead_future_poisoning(make_strategy: Callable[[], Strategy]) -> None:
    """Stravolgere i prezzi DOPO una data non deve cambiare le decisioni prese fino ad essa."""
    idx = pd.bdate_range("2023-01-01", "2023-12-31", name="date")
    rng = np.random.default_rng(0)
    prices = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, (len(idx), 3)), axis=0)),
        index=idx,
        columns=["A", "B", "C"],
    )
    cutoff = pd.Timestamp("2023-06-30")  # ultimo giorno di borsa di giugno
    poisoned = prices.copy()
    poisoned.loc[poisoned.index > cutoff] *= rng.uniform(0.2, 5.0, (int((idx > cutoff).sum()), 3))

    clean = run_backtest(prices, make_strategy())
    dirty = run_backtest(poisoned, make_strategy())

    # Le decisioni sui segnali <= cutoff vengono eseguite al massimo il giorno dopo il cutoff.
    last_safe_exec = idx[idx.get_loc(cutoff) + 1]
    pd.testing.assert_frame_equal(
        clean.target_weights.loc[:last_safe_exec], dirty.target_weights.loc[:last_safe_exec]
    )
    pd.testing.assert_series_equal(clean.equity.loc[:cutoff], dirty.equity.loc[:cutoff])


@pytest.fixture
def late_listing(sample_prices: pd.DataFrame) -> pd.DataFrame:
    """Come sample_prices, ma CCC quota solo da febbraio."""
    out = sample_prices.copy()
    out.loc[:"2024-01-31", "CCC"] = np.nan
    return out


def test_rejects_weights_on_untradable_asset(late_listing: pd.DataFrame) -> None:
    # CCC non è quotato a fine gennaio: dargli peso deve essere un errore.
    with pytest.raises(ValueError, match="senza prezzo"):
        run_backtest(late_listing, FixedWeights({"CCC": 1.0}))


def test_equal_weight_ignores_assets_not_yet_listed(late_listing: pd.DataFrame) -> None:
    res = run_backtest(late_listing, EqualWeight())
    first = res.target_weights.iloc[0]
    assert first["CCC"] == 0.0
    assert first[["AAA", "BBB"]].tolist() == [0.5, 0.5]


@pytest.mark.parametrize(
    ("weights", "match"),
    [({"AAA": 0.8, "BBB": 0.5}, "leva"), ({"AAA": -0.1}, "negativi"), ({"ZZZ": 1.0}, "universo")],
)
def test_invalid_weights_rejected(
    sample_prices: pd.DataFrame, weights: dict[str, float], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        run_backtest(sample_prices, FixedWeights(weights))
