"""Dashboard Streamlit dell'ETF Portfolio Backtester.

Avvio locale:   streamlit run streamlit_app.py
Qui c'è solo l'interfaccia: i calcoli sono in `etf_backtester.dashboard`.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from etf_backtester.alerts import current_weights, drift_report, momentum_table
from etf_backtester.backtest import BacktestResult
from etf_backtester.config import BENCHMARK, UNIVERSE, universe_tickers
from etf_backtester.dashboard import (
    BENCHMARKS,
    STRATEGY_KEYS,
    PriceData,
    backtest_benchmark,
    backtest_strategy,
    ensure_prices,
    latest_targets,
    trading_summary,
    window,
    yearly_returns,
)
from etf_backtester.dashboard.charts import (
    drawdown_figure,
    equity_figure,
    weights_bar_figure,
    weights_figure,
    yearly_heatmap,
)
from etf_backtester.metrics import compare
from etf_backtester.strategies import make_strategy

st.set_page_config(page_title="ETF Portfolio Backtester", page_icon="📈", layout="wide")

PCT_COLS = ["CAGR", "Volatility", "Max Drawdown", "Excess CAGR", "Tracking Error"]
NAMES = {key: make_strategy(key).name for key in STRATEGY_KEYS}


# --- Dati e calcoli, con cache: Streamlit riesegue lo script a ogni click ----------------
@st.cache_data(ttl=3600, show_spinner="Aggiorno i prezzi da Yahoo Finance…")
def get_prices() -> PriceData:
    return ensure_prices()


@st.cache_data(show_spinner="Eseguo il backtest…")
def get_strategy(prices: pd.DataFrame, key: str, cost_bps: float) -> BacktestResult:
    return backtest_strategy(prices, key, cost_bps)


@st.cache_data(show_spinner=False)
def get_benchmark(prices: pd.DataFrame, name: str, cost_bps: float) -> BacktestResult:
    return backtest_benchmark(prices, name, cost_bps)


@st.cache_data(show_spinner="Calcolo i pesi target…")
def get_targets(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp]:
    return latest_targets(prices, STRATEGY_KEYS)


def fmt_pct(df: pd.DataFrame, cols: list[str], signed: bool = False) -> pd.io.formats.style.Styler:
    pattern = "{:+.1%}" if signed else "{:.1%}"
    return df.style.format({c: pattern for c in cols if c in df.columns}, na_rep="—")


# --- Caricamento prezzi -----------------------------------------------------------------
try:
    data = get_prices()
except RuntimeError as exc:
    st.error(f"Impossibile caricare i prezzi: {exc}")
    st.stop()
prices = data.prices
if data.warning:
    st.warning(data.warning)

# --- Sidebar: parametri ------------------------------------------------------------------
with st.sidebar:
    st.header("Parametri")
    chosen_keys = st.multiselect(
        "Strategie",
        options=list(STRATEGY_KEYS),
        default=list(STRATEGY_KEYS),
        format_func=NAMES.__getitem__,
    )
    chosen_bms = st.multiselect("Benchmark", options=list(BENCHMARKS), default=list(BENCHMARKS))
    reference = st.selectbox(
        "Benchmark di riferimento per le metriche relative",
        options=chosen_bms or ["—"],
        disabled=not chosen_bms,
    )
    cost_bps = st.slider(
        "Costi di transazione (bps per lato)",
        0,
        50,
        10,
        step=5,
        help="10 bps = 0,10% del controvalore scambiato (commissioni + spread).",
    )
    risk_free = (
        st.number_input(
            "Tasso privo di rischio annuo (%)",
            0.0,
            10.0,
            0.0,
            step=0.25,
            help="Usato in Sharpe e Sortino. 0 = confronto sui rendimenti assoluti.",
        )
        / 100
    )
    log_y = st.toggle("Scala logaritmica", value=True)
    st.caption(f"Prezzi aggiornati al {prices.index[-1]:%d/%m/%Y}")

if not chosen_keys and not chosen_bms:
    st.info("Seleziona almeno una strategia o un benchmark nella barra laterale.")
    st.stop()

results = [get_strategy(prices, k, float(cost_bps)) for k in chosen_keys] + [
    get_benchmark(prices, b, float(cost_bps)) for b in chosen_bms
]
strategy_results = results[: len(chosen_keys)]

# Periodo: dalla prima data in cui TUTTE le serie selezionate esistono.
first_common = max(r.equity.index[0] for r in results).date()
last_date = prices.index[-1].date()

st.title("ETF Portfolio Backtester")
st.markdown(
    "Strategie di allocazione su 6 ETF UCITS di Borsa Italiana, ribilanciate ogni mese "
    "usando **solo i dati disponibili alla data della decisione**."
)
start_date = st.slider(
    "Periodo di analisi",
    min_value=first_common,
    max_value=(pd.Timestamp(last_date) - pd.DateOffset(years=1)).date(),
    value=first_common,
    format="MM/YYYY",
)
start = pd.Timestamp(start_date)
equities = window(results, start)
period = next(iter(equities.values())).index
st.caption(f"Dal {period[0]:%d/%m/%Y} al {period[-1]:%d/%m/%Y} · costi {cost_bps} bps")

tab_perf, tab_alloc, tab_years, tab_today, tab_method = st.tabs(
    ["Performance", "Allocazione", "Anno per anno", "Oggi", "Metodologia"]
)

# --- Performance -------------------------------------------------------------------------
with tab_perf:
    bm = reference if reference in equities else None
    table = compare(equities, benchmark=bm, risk_free=risk_free).T
    st.dataframe(
        fmt_pct(table, PCT_COLS).format(
            {c: "{:.2f}" for c in table.columns if c not in PCT_COLS}, na_rep="—"
        ),
        width="stretch",
    )
    if bm:
        st.caption(f"Metriche relative (Excess CAGR … Correlation) calcolate rispetto al {bm}.")

    st.subheader("Crescita di 10.000 €")
    st.plotly_chart(equity_figure(equities, log_y=log_y), width="stretch")
    st.subheader("Drawdown")
    st.caption("Quanto si è lontani dal massimo precedente: misura le perdite che si subiscono.")
    st.plotly_chart(drawdown_figure(equities), width="stretch")

# --- Allocazione --------------------------------------------------------------------------
with tab_alloc:
    if not strategy_results:
        st.info("Seleziona almeno una strategia.")
    else:
        names = [r.name for r in strategy_results]
        pick = st.selectbox("Strategia", names, index=len(names) - 1)
        res = strategy_results[names.index(pick)]
        st.plotly_chart(weights_figure(res.weights.loc[start:]), width="stretch")
        st.caption(
            "Pesi effettivi giorno per giorno: tra un ribilanciamento e l'altro cambiano da soli "
            "perché ogni ETF si muove in modo diverso (deriva)."
        )
        st.subheader("Quanto costa ribilanciare")
        trades = trading_summary(strategy_results, start)
        st.dataframe(
            fmt_pct(trades, ["Turnover annuo", "Costi totali"]).format(
                {"Ribilanciamenti": "{:.0f}"}
            ),
            width="stretch",
        )
        st.caption(
            "Turnover annuo = quota del portafoglio comprata + venduta in un anno. "
            "Più è alto, più i costi erodono il rendimento."
        )

# --- Anno per anno -------------------------------------------------------------------------
with tab_years:
    yearly = yearly_returns(equities)
    st.plotly_chart(yearly_heatmap(yearly), width="stretch")
    st.caption("Primo e ultimo anno possono essere parziali.")
    with st.expander("Tabella"):
        st.dataframe(fmt_pct(yearly, list(yearly.columns), signed=True), width="stretch")

# --- Oggi: pesi target, momentum, calcolatore di drift -------------------------------------
with tab_today:
    targets, signal_date = get_targets(prices)
    targets = targets[[NAMES[k] for k in STRATEGY_KEYS]]
    st.subheader("Pesi target attuali")
    st.caption(
        f"Decisi con i prezzi fino al {signal_date:%d/%m/%Y} (ultimo fine mese concluso), "
        "come nel backtest e negli alert Telegram."
    )
    st.plotly_chart(weights_bar_figure(targets), width="stretch")

    st.subheader("Momentum 6–12 mesi")
    mom = momentum_table(prices[universe_tickers()])
    labels = {etf.ticker: etf.name for etf in UNIVERSE}
    mom.insert(0, "ETF", mom.index.map(labels))
    st.dataframe(
        fmt_pct(mom, ["6M", "12M", "score"], signed=True), width="stretch", hide_index=False
    )
    st.caption("Score = media dei rendimenti a 6 e 12 mesi; rank 1 = trend più forte.")

    st.subheader("Calcola il drift del tuo portafoglio")
    st.caption(
        "Inserisci le quote possedute. I dati restano nel tuo browser per questa sessione: "
        "non vengono salvati."
    )
    c1, c2 = st.columns([2, 1])
    with c2:
        target_name = st.selectbox("Confronta con", list(targets.columns), index=3)
        threshold = st.slider("Soglia (punti %)", 1, 15, 5) / 100
    with c1:
        holdings_df = st.data_editor(
            pd.DataFrame({"ETF": universe_tickers(), "Quote": [0.0] * len(UNIVERSE)}),
            column_config={
                "ETF": st.column_config.TextColumn(disabled=True),
                "Quote": st.column_config.NumberColumn(min_value=0.0, step=1.0),
            },
            hide_index=True,
            width="stretch",
        )
    quantities = pd.to_numeric(holdings_df["Quote"], errors="coerce").fillna(0.0)
    holdings = {
        str(t): float(q) for t, q in zip(holdings_df["ETF"], quantities, strict=True) if q > 0
    }
    if holdings:
        last = prices[universe_tickers()].ffill().iloc[-1]
        report = drift_report(current_weights(holdings, last), targets[target_name], threshold)
        report.columns = ["Attuale", "Target", "Differenza", "Oltre soglia"]
        n_breach = int(report["Oltre soglia"].sum())
        if n_breach:
            st.warning(f"⚠️ {n_breach} ETF oltre ±{threshold:.0%}: valuta un ribilanciamento.")
        else:
            st.success(f"✅ Tutti gli ETF entro ±{threshold:.0%} dal target.")
        st.dataframe(
            fmt_pct(report, ["Attuale", "Target"]).format({"Differenza": "{:+.1%}"}),
            width="stretch",
        )

# --- Metodologia ---------------------------------------------------------------------------
with tab_method:
    st.markdown(
        f"""
**Universo.** {", ".join(f"{e.ticker} ({e.name})" for e in UNIVERSE)}.
Tutti in EUR su Borsa Italiana: un solo calendario, nessun cambio valuta nei calcoli.
Benchmark: {BENCHMARK.ticker} ({BENCHMARK.name}) e 60/40 = 60% {BENCHMARK.ticker} + 40% SEGA.MI.

**Prezzi.** Chiusure *aggiustate* per i dividendi (Yahoo Finance): il rendimento include
le cedole reinvestite. Buchi fino a 5 giorni riempiti con l'ultimo prezzo noto, mai con
prezzi futuri.

**Niente look-ahead.** L'ultimo giorno di borsa del mese la strategia riceve solo i prezzi
fino a quel giorno e decide i pesi; gli ordini sono eseguiti alla chiusura del giorno dopo.
Un test automatico "avvelena" i prezzi futuri e verifica che le decisioni non cambino.

**Strategie.**
- *Equal Weight*: 1/6 su ogni ETF.
- *Minima varianza*: i pesi con la volatilità attesa più bassa, stimata su 252 giorni con
  covarianza Ledoit-Wolf (più stabile della covarianza campionaria). Tende a concentrarsi
  sulle obbligazioni; la variante "max 40%" limita il peso di ogni ETF.
- *Risk Parity*: ogni ETF contribuisce allo stesso modo al rischio totale.

**Costi.** A ogni ribilanciamento si paga turnover × costo (default 10 bps per lato).
Tra un ribilanciamento e l'altro i pesi derivano con i prezzi.

**Metriche.** CAGR, volatilità annualizzata (252 giorni), Sharpe, Sortino, max drawdown;
rispetto al benchmark: excess CAGR, tracking error, information ratio, beta, correlazione.

**Limiti.** Nessuna tassa né bollo; prezzi di chiusura come prezzi di esecuzione;
storia breve (dal 2014) e un solo regime di tassi per buona parte del periodo.
I risultati passati non garantiscono quelli futuri: progetto didattico, non consulenza.
"""
    )
