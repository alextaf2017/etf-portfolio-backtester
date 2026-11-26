from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from etf_backtester.strategies import (
    MinimumVariance,
    RiskParity,
    estimate_covariance,
    ledoit_wolf,
    min_variance_weights,
    risk_contributions,
    risk_parity_weights,
)


def _random_cov(n: int, seed: int = 0) -> np.ndarray:
    """Matrice di covarianza casuale, simmetrica e definita positiva."""
    a = np.random.default_rng(seed).normal(size=(n, n))
    return a @ a.T / n + 0.01 * np.eye(n)


# --- Minima varianza -------------------------------------------------------------


def test_min_variance_uncorrelated_is_inverse_variance() -> None:
    variances = np.array([0.01, 0.04, 0.09])
    expected = (1 / variances) / (1 / variances).sum()
    np.testing.assert_allclose(min_variance_weights(np.diag(variances)), expected, atol=1e-6)


def test_min_variance_two_assets_closed_form() -> None:
    s1, s2, rho = 0.10, 0.20, 0.3
    cov = np.array([[s1**2, rho * s1 * s2], [rho * s1 * s2, s2**2]])
    w1 = (s2**2 - rho * s1 * s2) / (s1**2 + s2**2 - 2 * rho * s1 * s2)
    np.testing.assert_allclose(min_variance_weights(cov), [w1, 1 - w1], atol=1e-6)


def test_min_variance_beats_any_other_portfolio() -> None:
    cov = _random_cov(5)
    w = min_variance_weights(cov)
    rng = np.random.default_rng(1)
    for _ in range(200):
        other = rng.dirichlet(np.ones(5))  # pesi casuali long-only a somma 1
        assert w @ cov @ w <= other @ cov @ other + 1e-12


def test_min_variance_respects_max_weight() -> None:
    w = min_variance_weights(np.diag([0.01, 1.0, 1.0]), max_weight=0.5)
    np.testing.assert_allclose(w, [0.5, 0.25, 0.25], atol=1e-6)
    with pytest.raises(ValueError, match="max_weight"):
        min_variance_weights(np.eye(3), max_weight=0.3)


# --- Risk parity -----------------------------------------------------------------


def test_risk_parity_uncorrelated_is_inverse_volatility() -> None:
    vols = np.array([0.1, 0.2, 0.3])
    expected = (1 / vols) / (1 / vols).sum()
    np.testing.assert_allclose(risk_parity_weights(np.diag(vols**2)), expected, atol=1e-6)


@pytest.mark.parametrize("seed", range(5))
def test_risk_parity_equalizes_risk_contributions(seed: int) -> None:
    cov = _random_cov(6, seed)
    w = risk_parity_weights(cov)
    assert w.sum() == pytest.approx(1.0)
    assert (w > 0).all()
    np.testing.assert_allclose(risk_contributions(w, cov), np.full(6, 1 / 6), atol=1e-6)


def test_risk_parity_penalizes_correlated_assets() -> None:
    """A e B sono quasi la stessa cosa (corr 0.9), C è indipendente: C pesa di più."""
    vol = 0.15
    corr = np.array([[1, 0.9, 0], [0.9, 1, 0], [0, 0, 1]])
    w = risk_parity_weights(corr * vol**2)
    assert w[2] > w[0]
    assert w[0] == pytest.approx(w[1])


def test_risk_contributions_sum_to_one() -> None:
    cov = _random_cov(4)
    assert risk_contributions(np.full(4, 0.25), cov).sum() == pytest.approx(1.0)


# --- Covarianza --------------------------------------------------------------------


def test_ledoit_wolf_fixes_singular_sample_covariance() -> None:
    """Con meno osservazioni che asset la covarianza campionaria è singolare
    (non invertibile); quella con shrinkage resta definita positiva."""
    x = np.random.default_rng(0).normal(size=(5, 10))
    sample = np.cov(x, rowvar=False)
    assert np.linalg.eigvalsh(sample).min() < 1e-10
    shrunk, delta = ledoit_wolf(x)
    assert 0 < delta <= 1
    np.testing.assert_allclose(shrunk, shrunk.T)
    assert np.linalg.eigvalsh(shrunk).min() > 0


def test_ledoit_wolf_shrinks_less_with_more_data() -> None:
    rng = np.random.default_rng(0)
    true_cov = _random_cov(5)
    chol = np.linalg.cholesky(true_cov)
    _, delta_small = ledoit_wolf(rng.normal(size=(30, 5)) @ chol.T)
    _, delta_large = ledoit_wolf(rng.normal(size=(5000, 5)) @ chol.T)
    assert delta_large < delta_small


def test_estimate_covariance_sample_is_annualized(sample_prices: pd.DataFrame) -> None:
    rets = sample_prices[["AAA", "BBB"]].pct_change().dropna()
    cov = estimate_covariance(rets, method="sample")
    np.testing.assert_allclose(cov.to_numpy(), np.cov(rets.to_numpy(), rowvar=False) * 252)
    with pytest.raises(ValueError, match="NaN"):
        estimate_covariance(sample_prices.pct_change(fill_method=None))


# --- Strategie su DataFrame ---------------------------------------------------------


@pytest.mark.parametrize("strategy", [MinimumVariance(lookback=20), RiskParity(lookback=20)])
def test_strategies_skip_assets_without_full_window(
    sample_prices: pd.DataFrame, strategy: MinimumVariance | RiskParity
) -> None:
    # Ai primi 30 giorni CCC ha solo 10 prezzi: meno della finestra di 20 rendimenti.
    w = strategy.weights(sample_prices.iloc[:30])
    assert set(w.index) == {"AAA", "BBB"}
    assert w.sum() == pytest.approx(1.0)
    # Con tutta la storia CCC rientra.
    assert set(strategy.weights(sample_prices).index) == {"AAA", "BBB", "CCC"}


def test_min_history_matches_lookback() -> None:
    assert MinimumVariance(lookback=252).min_history == 253
    assert MinimumVariance(max_weight=0.4).name == "Min Variance (max 40%)"
