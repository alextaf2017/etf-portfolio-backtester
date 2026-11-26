"""Grafici Plotly della dashboard.

Regole seguite:
- il colore segue l'entità, non la posizione: "Risk Parity" ha sempre lo stesso colore
  anche se nascondi le altre strategie;
- i benchmark sono grigi e tratteggiati, così si distinguono dalle strategie anche
  senza guardare il colore;
- un solo asse y per grafico; hover unificato sulla data.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd
import plotly.graph_objects as go

from etf_backtester.config import universe_tickers

# Palette categorica (ordine fisso, verificato per daltonismo sulle coppie adiacenti).
CATEGORICAL = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")
BENCHMARK_GRAY = "#898781"

SERIES_STYLE: dict[str, tuple[str, str]] = {
    "Equal Weight": (CATEGORICAL[0], "solid"),
    "Min Variance": (CATEGORICAL[1], "solid"),
    "Min Variance (max 40%)": (CATEGORICAL[2], "solid"),
    "Risk Parity": (CATEGORICAL[3], "solid"),
    "60/40": (BENCHMARK_GRAY, "dash"),
    "100% MSCI World": (BENCHMARK_GRAY, "dot"),
}

# Divergente per i rendimenti: rosso (negativo) -> grigio neutro (0) -> blu (positivo).
DIVERGING = [[0.0, "#e34948"], [0.5, "#f0efec"], [1.0, "#2a78d6"]]


def series_style(name: str) -> tuple[str, str]:
    return SERIES_STYLE.get(name, (BENCHMARK_GRAY, "solid"))


def etf_color(ticker: str) -> str:
    tickers = universe_tickers()
    return CATEGORICAL[tickers.index(ticker) % len(CATEGORICAL)] if ticker in tickers else "#888"


def _layout(fig: go.Figure, y_title: str, y_format: str) -> go.Figure:
    fig.update_layout(
        hovermode="x unified",
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0, "x": 0},
        yaxis={"title": y_title, "tickformat": y_format},
        xaxis={"title": None},
        height=420,
    )
    return fig


def equity_figure(
    equities: Mapping[str, pd.Series], capital: float = 10_000.0, log_y: bool = True
) -> go.Figure:
    """Valore di `capital` investito all'inizio del periodo, per ogni serie."""
    fig = go.Figure()
    for name, eq in equities.items():
        color, dash = series_style(name)
        fig.add_trace(
            go.Scatter(
                x=eq.index,
                y=eq / eq.iloc[0] * capital,
                name=name,
                mode="lines",
                line={"color": color, "dash": dash, "width": 2},
                hovertemplate="%{y:,.0f} €",
            )
        )
    _layout(fig, "Valore (€)", ",.0f")
    if log_y:
        # Scala logaritmica: la stessa distanza verticale = stessa variazione percentuale.
        fig.update_yaxes(type="log")
    return fig


def drawdown_figure(equities: Mapping[str, pd.Series]) -> go.Figure:
    """Distanza dal massimo precedente, in %."""
    fig = go.Figure()
    for name, eq in equities.items():
        color, dash = series_style(name)
        dd = eq / eq.cummax() - 1.0
        fig.add_trace(
            go.Scatter(
                x=dd.index,
                y=dd,
                name=name,
                mode="lines",
                line={"color": color, "dash": dash, "width": 1.5},
                hovertemplate="%{y:.1%}",
            )
        )
    _layout(fig, "Drawdown", ".0%")
    fig.update_layout(height=320)
    return fig


def weights_figure(weights: pd.DataFrame) -> go.Figure:
    """Composizione del portafoglio nel tempo (pesi effettivi, con la deriva)."""
    invested = weights[weights.sum(axis=1) > 0]  # salta il giorno iniziale in cassa
    weekly = invested.resample("W-FRI").last()  # meno punti, stesso andamento
    fig = go.Figure()
    for ticker in weekly.columns:
        fig.add_trace(
            go.Scatter(
                x=weekly.index,
                y=weekly[ticker],
                name=ticker,
                mode="lines",
                stackgroup="weights",
                line={"width": 0.5, "color": etf_color(ticker)},
                hovertemplate="%{y:.1%}",
            )
        )
    _layout(fig, "Peso", ".0%")
    fig.update_yaxes(range=[0, 1])
    return fig


def yearly_heatmap(yearly: pd.DataFrame) -> go.Figure:
    """Rendimenti per anno solare: colore e numero in ogni cella."""
    z = yearly.T  # righe = serie, colonne = anni
    bound = float(z.abs().max().max()) or 1.0
    fig = go.Figure(
        go.Heatmap(
            z=z.to_numpy(),
            x=[str(y) for y in z.columns],
            y=list(z.index),
            colorscale=DIVERGING,
            zmid=0.0,
            zmin=-bound,
            zmax=bound,
            text=[[f"{v:+.1%}" if pd.notna(v) else "" for v in row] for row in z.to_numpy()],
            texttemplate="%{text}",
            hovertemplate="%{y} — %{x}: %{text}<extra></extra>",
            xgap=2,
            ygap=2,
            showscale=False,
        )
    )
    fig.update_layout(
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        height=60 + 45 * len(z.index),
        yaxis={"autorange": "reversed"},
        xaxis={"type": "category"},
    )
    return fig


def weights_bar_figure(weights: pd.DataFrame) -> go.Figure:
    """Pesi target attuali: un gruppo di barre per ETF, una barra per strategia."""
    fig = go.Figure()
    for name in weights.columns:
        color, _ = series_style(name)
        fig.add_trace(
            go.Bar(
                x=weights.index,
                y=weights[name],
                name=name,
                marker={"color": color},
                hovertemplate="%{y:.1%}",
            )
        )
    _layout(fig, "Peso target", ".0%")
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08, height=360)
    return fig
