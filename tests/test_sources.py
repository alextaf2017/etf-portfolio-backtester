from __future__ import annotations

import pandas as pd
import pytest

from etf_backtester.data.cleaning import validate_prices
from etf_backtester.data.sources import YFinanceSource, to_canonical


def test_to_canonical_strips_timezone_and_time() -> None:
    idx = pd.DatetimeIndex(["2024-01-02 09:00", "2024-01-01 09:00"], tz="Europe/Rome")
    df = pd.DataFrame({"X": [2, 1]}, index=idx)
    out = to_canonical(df)
    assert out.index.tz is None
    assert out.index.tolist() == [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02")]
    assert out.index.name == "date"
    assert out.dtypes.eq("float64").all()


@pytest.mark.network
def test_yfinance_real_download() -> None:
    prices = YFinanceSource().fetch(["SWDA.MI", "EIMI.MI"], start="2024-01-01", end="2024-02-01")
    assert prices.columns.tolist() == ["EIMI.MI", "SWDA.MI"]
    assert len(prices) > 15
    validate_prices(prices.dropna(how="all"))
