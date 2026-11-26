from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from etf_backtester.data import PriceSource, load_prices, update_prices
from tests.conftest import FakeSource


@pytest.fixture
def cache(tmp_path: Path, fake_source: FakeSource) -> Path:
    path = tmp_path / "prices.parquet"
    update_prices(["AAA", "BBB", "CCC"], start="2024-01-01", source=fake_source, path=path)
    return path


def test_fake_source_satisfies_protocol(fake_source: FakeSource) -> None:
    assert isinstance(fake_source, PriceSource)


def test_update_passes_arguments_to_source(tmp_path: Path, fake_source: FakeSource) -> None:
    update_prices(
        ["AAA"], start="2024-01-01", end="2024-02-01", source=fake_source, path=tmp_path / "p.pq"
    )
    assert fake_source.calls == [(["AAA"], "2024-01-01", "2024-02-01")]


def test_roundtrip_preserves_data(cache: Path, sample_prices: pd.DataFrame) -> None:
    loaded = load_prices(path=cache)
    pd.testing.assert_frame_equal(loaded, sample_prices, check_freq=False)


def test_no_temp_file_left_behind(cache: Path) -> None:
    assert [p.name for p in cache.parent.iterdir()] == ["prices.parquet"]


def test_filter_tickers(cache: Path) -> None:
    assert load_prices(["BBB", "AAA"], path=cache).columns.tolist() == ["BBB", "AAA"]


def test_unknown_ticker_raises(cache: Path) -> None:
    with pytest.raises(KeyError, match="ZZZ"):
        load_prices(["AAA", "ZZZ"], path=cache)


def test_date_filter_is_inclusive(cache: Path) -> None:
    out = load_prices(start="2024-01-02", end="2024-01-05", path=cache)
    assert out.index[0] == pd.Timestamp("2024-01-02")
    assert out.index[-1] == pd.Timestamp("2024-01-05")


def test_common_start_aligns_to_latest_inception(cache: Path, sample_prices: pd.DataFrame) -> None:
    out = load_prices(path=cache, common_start=True)
    assert out.index[0] == sample_prices["CCC"].first_valid_index()
    assert not out.isna().any().any()


def test_missing_cache_gives_helpful_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="download_data"):
        load_prices(path=tmp_path / "missing.parquet")
