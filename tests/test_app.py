"""Test di fumo: l'app Streamlit si avvia e reagisce ai widget, senza rete."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

import etf_backtester.dashboard as dashboard  # noqa: E402
from etf_backtester.config import all_tickers  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> AppTest:
    dates = pd.bdate_range("2019-01-01", "2023-06-30", name="date")
    rng = np.random.default_rng(3)
    rets = rng.normal(0.0002, 0.01, size=(len(dates), len(all_tickers())))
    prices = pd.DataFrame(
        100 * np.exp(np.cumsum(rets, axis=0)),
        index=dates,
        columns=pd.Index(all_tickers(), name="ticker"),
    )
    # L'app importa `ensure_prices` dal pacchetto: lo sostituiamo con dati sintetici.
    monkeypatch.setattr(
        dashboard, "ensure_prices", lambda: dashboard.PriceData(prices, downloaded=False)
    )
    return AppTest.from_file(str(APP), default_timeout=120)


def test_app_runs_and_reacts(app: AppTest) -> None:
    import streamlit as st

    st.cache_data.clear()  # niente risultati in cache da altri test
    app.run()
    assert not app.exception
    metrics = app.dataframe[0].value
    assert {"Equal Weight", "Risk Parity", "60/40"} <= set(metrics.index)

    # Costi più alti -> rendimento più basso per una strategia che ribilancia
    cagr_10 = metrics.loc["Risk Parity", "CAGR"]
    app.sidebar.slider[0].set_value(50).run()
    assert not app.exception
    assert app.dataframe[0].value.loc["Risk Parity", "CAGR"] < cagr_10

    # Cambio di periodo
    period = next(s for s in app.slider if s.label == "Periodo di analisi")
    period.set_value(dt.date(2021, 1, 4)).run()
    assert not app.exception
