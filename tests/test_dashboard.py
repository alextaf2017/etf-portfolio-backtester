from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from etf_backtester.config import BENCHMARK, universe_tickers
from etf_backtester.dashboard import (
    BENCHMARKS,
    STRATEGY_KEYS,
    backtest_benchmark,
    backtest_strategy,
    ensure_prices,
    latest_targets,
    trading_summary,
    window,
    yearly_returns,
)
from etf_backtester.data import save_prices


@pytest.fixture
def universe_prices() -> pd.DataFrame:
    """~2 anni e mezzo di prezzi sintetici per universo + benchmark."""
    tickers = [*universe_tickers(), BENCHMARK.ticker]
    dates = pd.bdate_range("2021-01-01", "2023-06-30", name="date")
    rng = np.random.default_rng(7)
    vols = np.linspace(0.004, 0.015, len(tickers))
    rets = rng.normal(0.0002, vols, size=(len(dates), len(tickers)))
    return pd.DataFrame(
        100 * np.exp(np.cumsum(rets, axis=0)),
        index=dates,
        columns=pd.Index(tickers, name="ticker"),
    )


def _age_file(path: Path, hours: float) -> None:
    ts = (dt.datetime.now() - dt.timedelta(hours=hours)).timestamp()
    os.utime(path, (ts, ts))


class TestEnsurePrices:
    def test_fresh_cache_is_not_downloaded(
        self, tmp_path: Path, universe_prices: pd.DataFrame
    ) -> None:
        path = tmp_path / "p.parquet"
        save_prices(universe_prices, path)
        calls: list[Path] = []
        data = ensure_prices(path, updater=calls.append)
        assert calls == []
        assert not data.downloaded
        pd.testing.assert_frame_equal(data.prices, universe_prices, check_freq=False)

    def test_stale_cache_is_refreshed(self, tmp_path: Path, universe_prices: pd.DataFrame) -> None:
        path = tmp_path / "p.parquet"
        save_prices(universe_prices, path)
        _age_file(path, hours=30)
        calls: list[Path] = []
        data = ensure_prices(path, updater=calls.append)
        assert calls == [path]
        assert data.downloaded and data.warning is None

    def test_failed_download_falls_back_to_cache(
        self, tmp_path: Path, universe_prices: pd.DataFrame
    ) -> None:
        path = tmp_path / "p.parquet"
        save_prices(universe_prices, path)
        _age_file(path, hours=30)

        def broken(_: Path) -> None:
            raise ConnectionError("rete assente")

        data = ensure_prices(path, updater=broken)
        assert data.warning is not None and "ConnectionError" in data.warning
        assert len(data.prices) == len(universe_prices)

    def test_failed_download_without_cache_raises(self, tmp_path: Path) -> None:
        def broken(_: Path) -> None:
            raise ConnectionError("rete assente")

        with pytest.raises(RuntimeError, match="nessuna cache"):
            ensure_prices(tmp_path / "missing.parquet", updater=broken)


class TestBacktests:
    @pytest.mark.parametrize("key", STRATEGY_KEYS)
    def test_every_strategy_runs(self, universe_prices: pd.DataFrame, key: str) -> None:
        res = backtest_strategy(universe_prices, key, cost_bps=10)
        assert res.equity.notna().all()
        assert res.weights.columns.tolist() == universe_tickers()

    @pytest.mark.parametrize("name", list(BENCHMARKS))
    def test_benchmarks(self, universe_prices: pd.DataFrame, name: str) -> None:
        res = backtest_benchmark(universe_prices, name, cost_bps=0)
        assert res.name == name
        assert set(res.weights.columns) == set(BENCHMARKS[name])

    def test_window_rebases_on_common_dates(self, universe_prices: pd.DataFrame) -> None:
        ew = backtest_strategy(universe_prices, "equal_weight", 10)
        rp = backtest_strategy(universe_prices, "risk_parity", 10)  # parte un anno dopo
        start = pd.Timestamp("2022-09-01")
        eq = window([ew, rp], start)
        a, b = eq["Equal Weight"], eq["Risk Parity"]
        assert a.index.equals(b.index)
        assert a.index[0] >= start
        assert a.iloc[0] == b.iloc[0] == 1.0


def test_yearly_returns_chain_to_total() -> None:
    idx = pd.to_datetime(["2020-06-30", "2020-12-31", "2021-06-30", "2021-12-31", "2022-03-31"])
    eq = pd.Series([100.0, 110.0, 99.0, 121.0, 133.1], index=idx)
    out = yearly_returns({"x": eq})["x"]
    assert out.loc[2020] == pytest.approx(0.10)  # anno parziale: da giugno
    assert out.loc[2021] == pytest.approx(0.10)
    assert out.loc[2022] == pytest.approx(0.10)
    assert (1 + out).prod() == pytest.approx(eq.iloc[-1] / eq.iloc[0])


def test_trading_summary_excludes_initial_purchase(universe_prices: pd.DataFrame) -> None:
    res = backtest_strategy(universe_prices, "equal_weight", cost_bps=10)
    table = trading_summary([res])
    row = table.loc["Equal Weight"]
    assert row["Ribilanciamenti"] == len(res.turnover) - 1
    assert row["Costi totali"] == pytest.approx(res.costs.iloc[1:].sum())
    # Equal weight ribilancia solo la deriva: turnover molto sotto il 100% iniziale.
    assert row["Turnover annuo"] < 1.0


def test_latest_targets_uses_last_completed_month(universe_prices: pd.DataFrame) -> None:
    prices = universe_prices.loc[:"2023-06-15"]  # giugno non ancora concluso
    targets, signal_date = latest_targets(prices, ["equal_weight", "risk_parity"])
    assert signal_date == pd.Timestamp("2023-05-31")
    assert list(targets.columns) == ["Equal Weight", "Risk Parity"]
    np.testing.assert_allclose(targets.sum().to_numpy(), 1.0)


def test_charts_build(universe_prices: pd.DataFrame) -> None:
    pytest.importorskip("plotly")
    from etf_backtester.dashboard.charts import (
        drawdown_figure,
        equity_figure,
        series_style,
        weights_figure,
        yearly_heatmap,
    )

    ew = backtest_strategy(universe_prices, "equal_weight", 10)
    bm = backtest_benchmark(universe_prices, "60/40", 10)
    eq = window([ew, bm])
    assert len(equity_figure(eq).data) == 2
    assert len(drawdown_figure(eq).data) == 2
    assert len(weights_figure(ew.weights).data) == len(universe_tickers())
    assert yearly_heatmap(yearly_returns(eq)).data[0].z.shape == (2, 3)
    # il colore dipende dal nome, non dalla posizione
    assert series_style("Risk Parity") != series_style("Equal Weight")
    assert series_style("60/40")[1] == "dash"
