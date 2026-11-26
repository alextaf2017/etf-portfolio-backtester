"""Controlla drift e momentum del portafoglio e invia l'alert su Telegram.

Uso:
    python scripts/alerts.py --dry-run              # stampa il messaggio, non invia
    python scripts/alerts.py --send always          # invia sempre
    python scripts/alerts.py --send weekly          # invia se c'è drift, o se è lunedì

Variabili d'ambiente per l'invio: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID.
Opzionale: PORTFOLIO_TOML (contenuto del file portafoglio, usato su GitHub Actions).
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import sys
from pathlib import Path

from etf_backtester.alerts import load_portfolio, run_alerts, telegram_sender_from_env
from etf_backtester.config import DATA_DIR, universe_tickers
from etf_backtester.data import load_prices, update_prices

# Cache separata da quella del backtest: qui basta una storia breve.
ALERT_PRICES_PATH = DATA_DIR / "prices_alerts.parquet"
HISTORY_YEARS = 3  # >= 12 mesi di momentum + 1 anno di stima per la strategia


def main() -> None:
    # La console di Windows usa cp1252, che non supporta le emoji del messaggio.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--portfolio", type=Path, default=None, help="File TOML del portafoglio")
    parser.add_argument(
        "--send", choices=["breach", "weekly", "always"], default="breach", help="Quando inviare"
    )
    parser.add_argument("--dry-run", action="store_true", help="Non inviare, stampa soltanto")
    parser.add_argument("--no-download", action="store_true", help="Usa la cache esistente")
    args = parser.parse_args()

    portfolio, source = load_portfolio(args.portfolio)
    print(f"Portafoglio letto da: {source}")
    if source.endswith("portfolio.example.toml"):
        print("ATTENZIONE: stai usando il portafoglio di ESEMPIO con quote fittizie.")

    tickers = universe_tickers()
    if not args.no_download:
        start = dt.date.today() - dt.timedelta(days=365 * HISTORY_YEARS)
        update_prices(tickers, start=start.isoformat(), path=ALERT_PRICES_PATH)
    prices = load_prices(tickers, path=ALERT_PRICES_PATH)

    send = None if args.dry_run else telegram_sender_from_env()
    result = run_alerts(portfolio, prices, send=send, mode=args.send)

    print("\n" + result.message + "\n")
    if args.dry_run:
        print("Dry run: nessun messaggio inviato.")
    elif result.sent:
        print("Messaggio inviato su Telegram.")
    else:
        print(f"Nessun invio (modalità '{args.send}', nessuna soglia superata).")


if __name__ == "__main__":
    main()
