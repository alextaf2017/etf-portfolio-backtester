"""Scarica i prezzi dell'universo + benchmark e li salva in data/prices.parquet.

Uso:
    python scripts/download_data.py
    python scripts/download_data.py --start 2015-01-01
"""

from __future__ import annotations

import argparse

from etf_backtester.config import DEFAULT_START, PRICES_PATH
from etf_backtester.data import suspicious_returns, update_prices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", default=DEFAULT_START, help="Data iniziale (YYYY-MM-DD)")
    parser.add_argument("--end", default=None, help="Data finale, esclusa (YYYY-MM-DD)")
    args = parser.parse_args()

    prices = update_prices(start=args.start, end=args.end)
    print(f"Salvati {prices.shape[0]} giorni x {prices.shape[1]} ticker in {PRICES_PATH}\n")

    summary = (
        prices.agg(["first_valid_index", "last_valid_index", "count"])
        .T.rename(columns={"first_valid_index": "inizio", "last_valid_index": "fine"})
        .assign(nan_residui=prices.isna().sum() - prices.isna().cumprod().sum())
    )
    print(summary.to_string(), "\n")

    flagged = suspicious_returns(prices)
    if flagged.empty:
        print("Nessun rendimento giornaliero sospetto.")
    else:
        print("Rendimenti giornalieri sospetti (da verificare a mano):")
        print(flagged.to_string(index=False))


if __name__ == "__main__":
    main()
