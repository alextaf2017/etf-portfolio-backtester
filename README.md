# ETF Portfolio Backtester

Backtester di portafogli di ETF UCITS (quotati su Borsa Italiana, in EUR) che confronta
diverse strategie di allocazione con ribilanciamento mensile e costi di transazione.

> Stato: **settimana 1 completata.** Data layer, motore di backtest, tre strategie e metriche.
> Alert Telegram e dashboard Streamlit in arrivo.

## Universo

| Ticker | ETF | Classe di attivo |
|---|---|---|
| CSSPX.MI | iShares Core S&P 500 | Azioni USA |
| SMEA.MI | iShares Core MSCI Europe | Azioni Europa |
| EIMI.MI | iShares Core MSCI EM IMI | Azioni Emergenti |
| SEGA.MI | iShares Core EUR Govt Bond | Titoli di Stato EUR |
| IEAC.MI | iShares Core EUR Corp Bond | Obbligazioni Corporate EUR |
| PHAU.MI | WisdomTree Physical Gold | Oro |
| SWDA.MI | iShares Core MSCI World | *Benchmark* |

Storia comune disponibile da luglio 2014 (lancio di EIMI). L'universo si modifica in
[`src/etf_backtester/config.py`](src/etf_backtester/config.py).

## Installazione

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

## Uso

```bash
python scripts/download_data.py          # scarica i prezzi in data/prices.parquet
python scripts/run_backtest.py           # backtest + tabella di confronto con i benchmark
```

```python
from etf_backtester.backtest import run_backtest
from etf_backtester.config import universe_tickers
from etf_backtester.data import load_prices
from etf_backtester.metrics import summary
from etf_backtester.strategies import EqualWeight

prices = load_prices(universe_tickers(), common_start=True)
result = run_backtest(prices, EqualWeight(), cost_bps=10)
print(summary(result.equity))
```

## Strategie

| Strategia | Idea | Parametri di default |
|---|---|---|
| Equal Weight | 1/N del capitale su ogni ETF | — |
| Minima Varianza | pesi che minimizzano la volatilità attesa (long-only) | finestra 252 gg, Ledoit-Wolf, `max_weight` opzionale |
| Risk Parity | ogni ETF contribuisce in egual misura al rischio | finestra 252 gg, Ledoit-Wolf |

Tutte ribilanciano l'ultimo giorno di borsa del mese ed eseguono il giorno successivo.

## Risultati (luglio 2015 – novembre 2026, costi 10 bps)

|  | Equal Weight | Min Variance | Min Var (max 40%) | Risk Parity | 60/40 | 100% World |
|---|---|---|---|---|---|---|
| CAGR | 6.8% | 1.4% | 2.6% | 4.2% | 6.6% | 10.8% |
| Volatilità | 8.9% | 4.2% | 4.7% | 5.6% | 9.8% | 15.9% |
| Sharpe (rf = 0) | 0.78 | 0.35 | 0.57 | 0.75 | 0.69 | 0.72 |
| Max Drawdown | -20.9% | -18.0% | -16.1% | -14.9% | -22.0% | -33.6% |
| Turnover annuo | 23% | 86% | 47% | 37% | — | — |

Il periodo parte a luglio 2015 perché le strategie basate sulla covarianza richiedono un anno
di storia; tutte le serie sono confrontate sulle stesse date.

Il benchmark principale è il **60/40** (60% SWDA, 40% SEGA), con profilo di rischio simile
alle strategie; il 100% MSCI World è mostrato come riferimento azionario puro.

## Struttura

```
src/etf_backtester/
├── config.py          # universo, benchmark, percorsi
├── data/
│   ├── sources.py     # PriceSource (protocollo) + YFinanceSource
│   ├── cleaning.py    # pulizia e validazione dei prezzi
│   └── loader.py      # update_prices() / load_prices()
├── strategies/
│   ├── base.py        # protocollo Strategy + validazione pesi
│   ├── simple.py      # EqualWeight, FixedWeights (benchmark)
│   ├── covariance.py  # covarianza campionaria e shrinkage di Ledoit-Wolf
│   └── risk_based.py  # MinimumVariance (SLSQP), RiskParity (Newton su Spinu 2013)
├── backtest/engine.py # ribilanciamento mensile, deriva dei pesi, costi
└── metrics.py         # CAGR, volatilità, Sharpe, Sortino, drawdown, metriche vs benchmark
scripts/               # download_data.py, run_backtest.py
tests/
```

## Scelte di progettazione

**Download separato dalla lettura.** `update_prices()` è l'unica funzione che usa la rete:
scarica, pulisce, valida e salva in Parquet. `load_prices()` legge solo la cache locale ed è
l'unico punto di accesso ai dati per il resto del codice. I backtest sono quindi riproducibili
e i test non dipendono da internet.

**Sorgente intercambiabile.** Il codice dipende dal protocollo `PriceSource`, non da yfinance.
Per cambiare fornitore basta implementare una classe con il metodo
`fetch(tickers, start, end) -> DataFrame`.

**Nessun look-ahead nei dati.** I prezzi mancanti si riempiono solo in avanti (ultimo prezzo
noto) e solo per buchi di massimo 5 giorni; i buchi più lunghi restano NaN. Non si fa mai
*backward fill*, che userebbe prezzi futuri.

**Prezzi aggiustati.** Si usano chiusure aggiustate per dividendi e split, così il rendimento
degli ETF a distribuzione include le cedole (total return).

**Parquet.** Formato binario tipizzato e compresso: le date restano date e la lettura è veloce.

**Nessun look-ahead nelle strategie.** Il motore passa alla strategia solo `prices.loc[:t]`,
dove `t` è l'ultimo giorno di borsa del mese. Gli ordini si eseguono alla chiusura del giorno
successivo (`execution_lag=1`): la chiusura di `t` è nota solo a mercato chiuso. Un test di
"avvelenamento del futuro" verifica che alterare i prezzi dopo una data non cambi alcuna
decisione presa fino a quella data.

**Deriva dei pesi e costi.** Tra un ribilanciamento e l'altro i pesi seguono i rendimenti
degli ETF. Al ribilanciamento i costi sono `turnover × cost_bps`, dove il turnover è la somma
in valore assoluto di acquisti e vendite. Anche i benchmark passano dallo stesso motore.

**Covarianza con shrinkage.** La covarianza stimata su un anno è rumorosa e la minima varianza
amplifica gli errori di stima. Lo shrinkage di Ledoit-Wolf la combina con una matrice
diagonale, con un peso scelto dai dati.

**Risk parity con Newton.** Il problema di Spinu (2013) è convesso: si risolve con il metodo di
Newton smorzato, arresto sul decremento di Newton e verifica finale che i contributi di
rischio siano davvero uguali.

## Test e qualità del codice

```bash
pytest                    # tutti i test
pytest -m "not network"   # esclude i test che scaricano da Yahoo
ruff check . && mypy src
```

## Limiti noti

- Yahoo Finance è una fonte gratuita, non istituzionale: può avere buchi o errori.
  `suspicious_returns()` segnala i movimenti giornalieri anomali da verificare.
- SEGA.MI e SMEA.MI hanno buchi di liquidità tra il 2010 e il 2013, precedenti al periodo
  di backtest.
