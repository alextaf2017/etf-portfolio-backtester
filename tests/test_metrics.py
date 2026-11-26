from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from etf_backtester import metrics as m


def _equity(values: list[float], start: str = "2024-01-01") -> pd.Series:
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype="float64")


def test_cagr_two_years() -> None:
    eq = pd.Series([100.0, 121.0], index=pd.to_datetime(["2020-01-01", "2022-01-01"]))
    # 731 giorni / 365.25 = 2.0014 anni -> poco meno del 10%
    assert m.cagr(eq) == pytest.approx(1.21 ** (365.25 / 731) - 1)
    assert m.cagr(eq) == pytest.approx(0.10, abs=1e-3)


def test_max_drawdown() -> None:
    eq = _equity([100, 120, 60, 90, 130])
    assert m.max_drawdown(eq) == pytest.approx(-0.5)  # da 120 a 60
    assert m.drawdown_series(eq).iloc[-1] == 0.0  # nuovo massimo


def test_volatility_and_sharpe_annualization() -> None:
    rets = pd.Series([0.01, -0.005, 0.002, 0.004])
    std = np.std(rets, ddof=1)
    assert m.annualized_volatility(rets) == pytest.approx(std * np.sqrt(252))
    assert m.sharpe_ratio(rets) == pytest.approx(rets.mean() / std * np.sqrt(252))


def test_risk_free_lowers_sharpe() -> None:
    rets = pd.Series([0.01, -0.005, 0.002, 0.004])
    assert m.sharpe_ratio(rets, risk_free=0.03) < m.sharpe_ratio(rets)


def test_sortino_only_penalizes_downside() -> None:
    rets = pd.Series([0.02, -0.01, 0.03, -0.01])
    downside = np.sqrt(np.mean(np.minimum(rets, 0) ** 2))
    assert m.sortino_ratio(rets) == pytest.approx(rets.mean() / downside * np.sqrt(252))
    # Aumentare un rendimento positivo non deve peggiorare il Sortino.
    better = rets.copy()
    better.iloc[0] = 0.10
    assert m.sortino_ratio(better) > m.sortino_ratio(rets)


def test_undefined_metrics_are_nan() -> None:
    flat = pd.Series([0.001] * 5)
    assert np.isnan(m.sharpe_ratio(flat))  # volatilità zero
    assert np.isnan(m.sortino_ratio(flat))  # nessun giorno negativo


def test_align_equities_uses_common_dates_and_rebases() -> None:
    a = _equity([100, 110, 121, 133.1], start="2024-01-01")
    b = _equity([50, 55, 60], start="2024-01-02")
    aligned = m.align_equities({"a": a, "b": b})
    assert aligned["a"].index.equals(aligned["b"].index)
    assert aligned["a"].iloc[0] == aligned["b"].iloc[0] == 1.0
    assert aligned["a"].iloc[-1] == pytest.approx(133.1 / 110)


def test_relative_metrics_against_itself() -> None:
    eq = _equity([100, 101, 99, 102, 104])
    rel = m.relative_metrics(eq, eq)
    assert rel["Beta"] == pytest.approx(1.0)
    assert rel["Tracking Error"] == pytest.approx(0.0)
    assert rel["Excess CAGR"] == pytest.approx(0.0)


def test_compare_table_shape() -> None:
    eqs = {"p": _equity([100, 101, 99, 102, 104]), "bm": _equity([100, 100.5, 99.5, 101, 102])}
    table = m.compare(eqs, benchmark="bm")
    assert table.columns.tolist() == ["p", "bm"]
    assert {"CAGR", "Sharpe", "Max Drawdown", "Information Ratio"} <= set(table.index)
    with pytest.raises(KeyError):
        m.compare(eqs, benchmark="missing")
