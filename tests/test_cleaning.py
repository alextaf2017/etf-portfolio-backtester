from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from etf_backtester.data.cleaning import (
    DataQualityError,
    clean_prices,
    fill_short_gaps,
    suspicious_returns,
    validate_prices,
)


def _series_df(values: list[float]) -> pd.DataFrame:
    idx = pd.bdate_range("2024-01-01", periods=len(values), name="date")
    return pd.DataFrame({"X": values}, index=idx, dtype="float64")


def test_short_gap_is_forward_filled() -> None:
    df = _series_df([1, 2, np.nan, np.nan, 5])
    out = fill_short_gaps(df, max_gap=2)
    assert out["X"].tolist() == [1, 2, 2, 2, 5]


def test_long_gap_is_left_entirely_nan() -> None:
    df = _series_df([1, np.nan, np.nan, np.nan, 5])
    out = fill_short_gaps(df, max_gap=2)
    # Il buco è lungo 3 > 2: nessun valore inventato, nemmeno parzialmente.
    assert out["X"].isna().sum() == 3


def test_no_backfill_before_first_price() -> None:
    """Look-ahead: prima della quotazione non deve comparire nessun prezzo."""
    df = _series_df([np.nan, np.nan, 3, 4]).assign(Y=[1.0, 2.0, 3.0, 4.0])
    out = clean_prices(df, max_ffill_days=5)
    assert len(out) == 4
    assert out["X"].iloc[:2].isna().all()


def test_clean_drops_non_positive_duplicates_and_empty_rows() -> None:
    idx = pd.DatetimeIndex(
        ["2024-01-03", "2024-01-01", "2024-01-02", "2024-01-02", "2024-01-04"], name="date"
    )
    df = pd.DataFrame(
        {"X": [3.0, 1.0, 99.0, 2.0, np.nan], "Y": [3.0, 1.0, 99.0, -2.0, np.nan]}, index=idx
    )
    out = clean_prices(df, max_ffill_days=0)
    assert out.index.is_monotonic_increasing
    assert not out.index.has_duplicates
    assert out.loc["2024-01-02", "X"] == 2.0  # tenuto l'ultimo duplicato
    assert np.isnan(out.loc["2024-01-02", "Y"])  # prezzo negativo -> NaN
    assert pd.Timestamp("2024-01-04") not in out.index  # riga tutta NaN eliminata


def test_validate_accepts_clean_data(sample_prices: pd.DataFrame) -> None:
    validate_prices(sample_prices)


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda df: df.iloc[::-1],  # date non ordinate
        lambda df: pd.concat([df, df.iloc[[-1]]]),  # date duplicate
        lambda df: df.assign(AAA=-1.0),  # prezzi negativi
        lambda df: df.assign(DDD=np.nan),  # ticker vuoto
        lambda df: df.iloc[0:0],  # vuoto
        lambda df: df.tz_localize("UTC"),  # timezone
    ],
)
def test_validate_rejects_bad_data(sample_prices: pd.DataFrame, corrupt) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(DataQualityError):
        validate_prices(corrupt(sample_prices))


def test_suspicious_returns_flags_spike() -> None:
    df = _series_df([100, 101, 150, 151])
    flagged = suspicious_returns(df, threshold=0.15)
    assert len(flagged) == 1
    assert flagged.iloc[0]["ticker"] == "X"
    assert flagged.iloc[0]["return"] == pytest.approx(150 / 101 - 1)
