"""Configurazione del portafoglio reale da monitorare (file TOML).

Ordine di lettura:
1. variabile d'ambiente PORTFOLIO_TOML (contenuto del file): usata su GitHub Actions,
   dove arriva da un secret cifrato, così le quote reali non finiscono nel repository;
2. il file indicato (di default config/portfolio.toml, escluso da git).
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

from etf_backtester.config import PROJECT_ROOT
from etf_backtester.strategies import STRATEGY_FACTORIES

PORTFOLIO_PATH = PROJECT_ROOT / "config" / "portfolio.toml"
EXAMPLE_PORTFOLIO_PATH = PROJECT_ROOT / "config" / "portfolio.example.toml"
PORTFOLIO_ENV_VAR = "PORTFOLIO_TOML"


@dataclass(frozen=True)
class PortfolioConfig:
    """Quote possedute e regole per gli alert."""

    holdings: dict[str, float]  # ticker -> numero di quote
    strategy: str = "risk_parity"  # strategia che fornisce i pesi target
    target: dict[str, float] | None = None  # pesi target fissi (se presenti, prevalgono)
    drift_threshold: float = 0.05  # 5 punti percentuali assoluti

    def __post_init__(self) -> None:
        if not self.holdings:
            raise ValueError("Il portafoglio non contiene posizioni ([holdings] vuoto).")
        if any(q < 0 for q in self.holdings.values()):
            raise ValueError("Le quote devono essere >= 0.")
        if sum(self.holdings.values()) <= 0:
            raise ValueError("Il portafoglio ha valore nullo.")
        if not 0 < self.drift_threshold < 1:
            raise ValueError("drift_threshold deve essere tra 0 e 1 (es. 0.05 = 5 punti).")
        if self.target is None and self.strategy not in STRATEGY_FACTORIES:
            raise ValueError(
                f"Strategia '{self.strategy}' sconosciuta. Ammesse: {sorted(STRATEGY_FACTORIES)}"
            )
        if self.target is not None:
            if any(w < 0 for w in self.target.values()):
                raise ValueError("I pesi target devono essere >= 0.")
            if abs(sum(self.target.values()) - 1) > 1e-6:
                raise ValueError("I pesi target devono sommare a 1.")


def parse_portfolio(text: str) -> PortfolioConfig:
    data = tomllib.loads(text)
    known = {"holdings", "strategy", "target", "drift_threshold"}
    unknown = set(data) - known
    if unknown:
        # Meglio un errore che ignorare in silenzio un refuso (es. "drift_treshold").
        raise ValueError(f"Chiavi sconosciute nel portafoglio: {sorted(unknown)}")
    return PortfolioConfig(
        holdings={str(k): float(v) for k, v in data.get("holdings", {}).items()},
        strategy=str(data.get("strategy", "risk_parity")),
        target=(
            {str(k): float(v) for k, v in data["target"].items()} if "target" in data else None
        ),
        drift_threshold=float(data.get("drift_threshold", 0.05)),
    )


def load_portfolio(path: Path | None = None) -> tuple[PortfolioConfig, str]:
    """Carica la configurazione. Restituisce (config, descrizione della sorgente usata)."""
    from_env = os.environ.get(PORTFOLIO_ENV_VAR, "").strip()
    if from_env:
        return parse_portfolio(from_env), f"variabile d'ambiente {PORTFOLIO_ENV_VAR}"
    if path is None:
        path = PORTFOLIO_PATH if PORTFOLIO_PATH.exists() else EXAMPLE_PORTFOLIO_PATH
    return parse_portfolio(path.read_text(encoding="utf-8")), str(path)
