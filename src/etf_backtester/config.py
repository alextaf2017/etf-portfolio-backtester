"""Configurazione centrale: universo di ETF, benchmark e percorsi dei file.

Tenere queste informazioni in un unico posto evita "numeri magici" sparsi nel codice:
per cambiare universo basta modificare questo file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# src/etf_backtester/config.py -> parents[2] = radice del progetto
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Sovrascrivibile da variabile d'ambiente (utile in CI o su Streamlit Cloud).
DATA_DIR = Path(os.environ.get("ETF_DATA_DIR", PROJECT_ROOT / "data"))
PRICES_PATH = DATA_DIR / "prices.parquet"


@dataclass(frozen=True)
class Etf:
    """Anagrafica minima di un ETF."""

    ticker: str
    name: str
    asset_class: str


# Tutti quotati su Borsa Italiana in EUR: un solo calendario e nessun rischio di cambio
# da gestire nei calcoli. Gli indici sottostanti possono comunque essere in altre valute.
UNIVERSE: tuple[Etf, ...] = (
    Etf("CSSPX.MI", "iShares Core S&P 500", "Azioni USA"),
    Etf("SMEA.MI", "iShares Core MSCI Europe", "Azioni Europa"),
    Etf("EIMI.MI", "iShares Core MSCI EM IMI", "Azioni Emergenti"),
    Etf("SEGA.MI", "iShares Core EUR Govt Bond", "Titoli di Stato EUR"),
    Etf("IEAC.MI", "iShares Core EUR Corp Bond", "Obbligazioni Corporate EUR"),
    Etf("PHAU.MI", "WisdomTree Physical Gold", "Oro"),
)

BENCHMARK = Etf("SWDA.MI", "iShares Core MSCI World", "Azioni Globali")

DEFAULT_START = "2009-01-01"


def universe_tickers() -> list[str]:
    """Ticker degli ETF investibili."""
    return [etf.ticker for etf in UNIVERSE]


def all_tickers() -> list[str]:
    """Ticker da scaricare: universo + benchmark."""
    return [*universe_tickers(), BENCHMARK.ticker]
