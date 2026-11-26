from __future__ import annotations

import datetime as dt
import io
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import numpy as np
import pandas as pd
import pytest

from etf_backtester.alerts import (
    PortfolioConfig,
    TelegramError,
    build_message,
    current_weights,
    drift_report,
    last_completed_month_end,
    load_portfolio,
    momentum_table,
    parse_portfolio,
    run_alerts,
    send_telegram,
    should_send,
    target_weights_asof,
    telegram_sender_from_env,
)
from etf_backtester.alerts.portfolio import EXAMPLE_PORTFOLIO_PATH
from etf_backtester.config import universe_tickers
from etf_backtester.strategies import EqualWeight


@pytest.fixture
def two_years() -> pd.DataFrame:
    """~2 anni di prezzi sintetici per 3 ETF fino a metà novembre 2024."""
    idx = pd.bdate_range("2022-11-01", "2024-11-15", name="date")
    rng = np.random.default_rng(3)
    data = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, (len(idx), 3)), axis=0))
    return pd.DataFrame(data, index=idx, columns=["AAA", "BBB", "CCC"])


# --- Drift ---------------------------------------------------------------------------


def test_current_weights_from_quantities_and_prices() -> None:
    w = current_weights({"A": 10, "B": 5}, pd.Series({"A": 30.0, "B": 40.0, "C": 1.0}))
    # 300 e 200 su un totale di 500
    assert w.to_dict() == pytest.approx({"A": 0.6, "B": 0.4})


def test_current_weights_unknown_ticker() -> None:
    with pytest.raises(KeyError, match="ZZZ"):
        current_weights({"ZZZ": 1}, pd.Series({"A": 1.0}))


def test_drift_report_flags_only_beyond_threshold() -> None:
    current = pd.Series({"A": 0.36, "B": 0.30, "C": 0.34})
    target = pd.Series({"A": 0.30, "B": 0.30, "C": 0.30, "D": 0.10})
    report = drift_report(current, target, threshold=0.05)
    assert report.index[0] == "D"  # ordinata per |diff| decrescente (D: -10 punti)
    assert report.loc["A", "breach"]  # +6 punti
    assert not report.loc["C", "breach"]  # +4 punti
    assert report.loc["D", "current"] == 0.0  # nel target ma non posseduto
    assert report["breach"].sum() == 2


def test_last_completed_month_end_ignores_current_month(two_years: pd.DataFrame) -> None:
    idx = pd.DatetimeIndex(two_years.index)
    assert last_completed_month_end(idx, pd.Timestamp("2024-11-15")) == pd.Timestamp("2024-10-31")
    # L'ultimo giorno di borsa del mese, visto quel giorno stesso, non è "concluso".
    assert last_completed_month_end(idx, pd.Timestamp("2024-10-31")) == pd.Timestamp("2024-09-30")


def test_target_weights_use_only_data_until_signal(two_years: pd.DataFrame) -> None:
    class Spy(EqualWeight):
        last_seen: pd.Timestamp | None = None

        def weights(self, history: pd.DataFrame) -> pd.Series:
            Spy.last_seen = history.index[-1]
            return super().weights(history)

    w, signal = target_weights_asof(Spy(), two_years)
    assert signal == pd.Timestamp("2024-10-31")
    assert Spy.last_seen == signal
    assert w.sum() == pytest.approx(1.0)


# --- Momentum --------------------------------------------------------------------------


def test_momentum_returns_and_ranking() -> None:
    idx = pd.bdate_range("2024-01-01", periods=300)
    t = np.arange(300)
    prices = pd.DataFrame(
        {"UP": 100 * 1.001**t, "FLAT": np.full(300, 50.0), "DOWN": 100 * 0.999**t}, index=idx
    )
    table = momentum_table(prices)
    assert table.index.tolist() == ["UP", "FLAT", "DOWN"]
    assert table.loc["UP", "6M"] == pytest.approx(1.001**126 - 1)
    assert table.loc["UP", "12M"] == pytest.approx(1.001**252 - 1)
    assert table.loc["FLAT", "score"] == pytest.approx(0.0)
    assert table["rank"].tolist() == [1, 2, 3]


def test_momentum_skip_excludes_recent_days() -> None:
    idx = pd.bdate_range("2024-01-01", periods=300)
    prices = pd.DataFrame({"X": np.r_[np.full(279, 100.0), np.full(21, 200.0)]}, index=idx)
    assert momentum_table(prices)["6M"].iloc[0] == pytest.approx(1.0)  # raddoppio recente
    assert momentum_table(prices, skip=21)["6M"].iloc[0] == pytest.approx(0.0)  # escluso


def test_momentum_insufficient_history_is_nan_and_last() -> None:
    idx = pd.bdate_range("2024-01-01", periods=200)
    prices = pd.DataFrame({"A": np.linspace(100, 120, 200)}, index=idx)
    table = momentum_table(prices)
    assert np.isnan(table.loc["A", "12M"])
    assert pd.isna(table.loc["A", "rank"])


# --- Configurazione ---------------------------------------------------------------------


def test_parse_portfolio_and_defaults() -> None:
    cfg = parse_portfolio('[holdings]\n"A" = 10\n"B" = 2.5\n')
    assert cfg.holdings == {"A": 10.0, "B": 2.5}
    assert cfg.strategy == "risk_parity"
    assert cfg.drift_threshold == 0.05


@pytest.mark.parametrize(
    ("toml", "match"),
    [
        ('drift_treshold = 0.1\n[holdings]\n"A" = 1\n', "sconosciute"),  # refuso
        ("[holdings]\n", "vuoto"),
        ('[holdings]\n"A" = -1\n', ">= 0"),
        ('strategy = "magic"\n[holdings]\n"A" = 1\n', "sconosciuta"),
        ('[holdings]\n"A" = 1\n[target]\n"A" = 0.5\n', "sommare a 1"),
        ('drift_threshold = 5\n[holdings]\n"A" = 1\n', "tra 0 e 1"),
    ],
)
def test_parse_portfolio_rejects_invalid(toml: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        parse_portfolio(toml)


def test_example_portfolio_is_valid_and_matches_universe() -> None:
    cfg = parse_portfolio(EXAMPLE_PORTFOLIO_PATH.read_text(encoding="utf-8"))
    assert set(cfg.holdings) == set(universe_tickers())


def test_env_var_takes_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PORTFOLIO_TOML", '[holdings]\n"ENV" = 1\n')
    cfg, source = load_portfolio(EXAMPLE_PORTFOLIO_PATH)
    assert cfg.holdings == {"ENV": 1.0}
    assert "PORTFOLIO_TOML" in source


# --- Messaggio e invio ------------------------------------------------------------------


def test_should_send_modes() -> None:
    monday, tuesday = dt.date(2024, 11, 18), dt.date(2024, 11, 19)
    assert should_send("always", False, tuesday)
    assert not should_send("breach", False, monday)
    assert should_send("breach", True, tuesday)
    assert should_send("weekly", False, monday)
    assert not should_send("weekly", False, tuesday)


def test_message_escapes_html_and_fits_telegram_limit() -> None:
    drift = drift_report(pd.Series({"A<&>": 0.6, "B": 0.4}), pd.Series({"A<&>": 0.5, "B": 0.5}))
    mom = pd.DataFrame(
        {"6M": [0.1], "12M": [-0.05], "score": [0.025], "rank": pd.array([1], dtype="Int64")},
        index=pd.Index(["A<&>"], name="ticker"),
    )
    msg = build_message(drift, mom, pd.Timestamp("2024-11-15"), "Test", 0.05)
    assert "A&lt;&amp;&gt;" in msg
    assert "A<&>" not in msg
    assert "2 ETF oltre ±5 punti" in msg
    assert "12 mesi negativo" in msg
    assert len(msg) < 4096


def test_run_alerts_sends_on_breach(two_years: pd.DataFrame) -> None:
    sent: list[str] = []
    cfg = PortfolioConfig(holdings={"AAA": 100, "BBB": 1, "CCC": 1}, strategy="equal_weight")
    result = run_alerts(cfg, two_years, send=sent.append, mode="breach")
    assert result.has_breach  # quasi tutto su AAA contro un target di 1/3
    assert result.sent and sent == [result.message]


def test_run_alerts_dry_run_never_sends(two_years: pd.DataFrame) -> None:
    cfg = PortfolioConfig(holdings={"AAA": 1}, target={"AAA": 0.5, "BBB": 0.5})
    result = run_alerts(cfg, two_years, send=None, mode="always")
    assert not result.sent
    assert "pesi fissi" in result.message


class _FakeResponse(io.BytesIO):
    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def test_send_telegram_builds_correct_request(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_urlopen(request: urllib.request.Request, timeout: float) -> _FakeResponse:
        captured["url"] = request.full_url
        captured["data"] = urllib.parse.parse_qs(request.data.decode())  # type: ignore[union-attr]
        return _FakeResponse(json.dumps({"ok": True}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    send_telegram("<b>ciao</b>", token="SECRET123", chat_id="42")
    assert captured["url"] == "https://api.telegram.org/botSECRET123/sendMessage"
    assert captured["data"]["chat_id"] == ["42"]
    assert captured["data"]["parse_mode"] == ["HTML"]
    assert captured["data"]["text"] == ["<b>ciao</b>"]


def test_send_telegram_error_does_not_leak_token(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(request: urllib.request.Request, timeout: float) -> _FakeResponse:
        raise urllib.error.HTTPError(
            request.full_url,
            401,
            "Unauthorized",
            {},
            io.BytesIO(b'{"ok":false}'),  # type: ignore[arg-type]
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(TelegramError) as excinfo:
        send_telegram("x", token="SECRET123", chat_id="42")
    assert "SECRET123" not in str(excinfo.value)
    assert excinfo.value.__cause__ is None and excinfo.value.__suppress_context__


def test_send_telegram_rejects_api_error_and_long_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout: _FakeResponse(b'{"ok": false, "description": "chat not found"}'),
    )
    with pytest.raises(TelegramError, match="chat not found"):
        send_telegram("x", token="t", chat_id="c")
    with pytest.raises(ValueError, match="troppo lungo"):
        send_telegram("x" * 5000, token="t", chat_id="c")


def test_sender_from_env_requires_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    with pytest.raises(RuntimeError, match="TELEGRAM_BOT_TOKEN"):
        telegram_sender_from_env()
