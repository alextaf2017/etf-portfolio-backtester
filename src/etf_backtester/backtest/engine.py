"""Motore di backtest con ribilanciamento mensile e costi di transazione.

Cronologia di un ribilanciamento (execution_lag = 1):

    giorno t   (ultimo giorno di borsa del mese): chiusura nota -> la strategia calcola
               i pesi usando SOLO prices.loc[:t]
    giorno t+1 (primo giorno del mese dopo):    si eseguono gli ordini alla chiusura,
               pagando costi = turnover x costo per unità scambiata

Tra un ribilanciamento e l'altro i pesi "derivano" con i rendimenti degli ETF.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from etf_backtester.strategies.base import Strategy, validate_weights


@dataclass(frozen=True)
class BacktestResult:
    """Output del backtest. Tutte le serie partono dal giorno prima della prima esecuzione."""

    name: str
    equity: pd.Series  # valore del portafoglio
    returns: pd.Series  # rendimenti giornalieri netti di costi
    weights: pd.DataFrame  # pesi effettivi a fine giornata (con la deriva)
    target_weights: pd.DataFrame  # pesi decisi, indicizzati per data di esecuzione
    turnover: pd.Series  # somma |acquisti| + |vendite| in % del portafoglio, per esecuzione
    costs: pd.Series  # costi pagati in % del portafoglio, per esecuzione


def month_end_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Ultimo giorno di borsa di ogni mese presente nell'indice."""
    s = index.to_series()
    return pd.DatetimeIndex(s.groupby(index.to_period("M")).max().to_numpy(), name=index.name)


def run_backtest(
    prices: pd.DataFrame,
    strategy: Strategy,
    cost_bps: float = 10.0,
    execution_lag: int = 1,
    initial_capital: float = 10_000.0,
) -> BacktestResult:
    """Esegue il backtest di `strategy` sui `prices` (formato wide, prezzi aggiustati).

    Args:
        cost_bps: costo per unità scambiata in punti base (10 bps = 0,10%), per lato.
        execution_lag: giorni di borsa tra la decisione e l'esecuzione (>= 0).
            0 significa eseguire alla stessa chiusura usata per decidere: ottimistico.
    """
    if execution_lag < 0:
        raise ValueError("execution_lag deve essere >= 0")
    if cost_bps < 0:
        raise ValueError("cost_bps deve essere >= 0")

    universe = prices.columns
    dates = pd.DatetimeIndex(prices.index)
    # Rendimenti calcolati su prezzi con forward fill: durante un buco il prezzo resta fermo
    # (rendimento 0) e il movimento cumulato si registra quando torna il dato. Il ffill usa
    # solo il passato, quindi non introduce look-ahead. Prima della quotazione: rendimento 0.
    returns = prices.ffill().pct_change(fill_method=None).fillna(0.0)

    # --- 1. Decisioni: per ogni fine mese, pesi calcolati con la sola storia disponibile ---
    targets: dict[int, np.ndarray] = {}
    for signal_date in month_end_dates(dates):
        exec_pos = int(dates.searchsorted(signal_date)) + execution_lag  # indice unico e ordinato
        if exec_pos >= len(dates):
            continue  # non c'è ancora un giorno in cui eseguire (es. ultimo mese dei dati)
        history = prices.loc[:signal_date]  # <- il punto anti look-ahead
        if len(history.dropna(how="all")) < strategy.min_history:
            continue
        target_w = validate_weights(strategy.weights(history), universe)
        not_traded = target_w.index[(target_w > 0) & history.iloc[-1].isna()]
        if len(not_traded) > 0:
            raise ValueError(
                f"{strategy.name}: peso su ETF senza prezzo al {signal_date.date()}: "
                f"{not_traded.tolist()}"
            )
        targets[exec_pos] = target_w.to_numpy()

    if not targets:
        raise ValueError("Storia insufficiente: nessun ribilanciamento possibile.")

    # --- 2. Simulazione giorno per giorno ---
    r = returns.to_numpy()
    n_days, n_assets = r.shape
    cost_rate = cost_bps / 10_000
    w = np.zeros(n_assets)  # all'inizio tutto in cassa
    equity = initial_capital
    equity_path = np.empty(n_days)
    weights_path = np.empty((n_days, n_assets))
    turnover: dict[int, float] = {}
    costs: dict[int, float] = {}

    for t in range(n_days):
        if t > 0:
            port_ret = float(w @ r[t])  # la cassa rende 0
            equity *= 1.0 + port_ret
            # Deriva: ogni ETF cresce col suo rendimento, poi si rinormalizza sul totale.
            w = w * (1.0 + r[t]) / (1.0 + port_ret)
        if t in targets:
            target = targets[t]
            turnover[t] = float(np.abs(target - w).sum())
            costs[t] = turnover[t] * cost_rate
            equity *= 1.0 - costs[t]
            w = target
        equity_path[t] = equity
        weights_path[t] = w

    # --- 3. Output, a partire dal giorno prima della prima esecuzione (100% cassa) ---
    start = max(min(targets) - 1, 0)
    idx = dates
    equity_s = pd.Series(equity_path, index=idx, name=strategy.name).iloc[start:]
    exec_dates = idx[sorted(targets)]
    return BacktestResult(
        name=strategy.name,
        equity=equity_s,
        returns=equity_s.pct_change().iloc[1:],
        weights=pd.DataFrame(weights_path, index=idx, columns=universe).iloc[start:],
        target_weights=pd.DataFrame(
            [targets[t] for t in sorted(targets)], index=exec_dates, columns=universe
        ),
        turnover=pd.Series([turnover[t] for t in sorted(targets)], index=exec_dates),
        costs=pd.Series([costs[t] for t in sorted(targets)], index=exec_dates),
    )
