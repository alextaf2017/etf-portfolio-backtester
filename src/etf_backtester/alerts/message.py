"""Composizione del messaggio Telegram (formato HTML supportato da Telegram)."""

from __future__ import annotations

from html import escape

import pandas as pd


def _pct(v: float, signed: bool = False) -> str:
    if pd.isna(v):
        return "n.d."
    return f"{v:+.1%}" if signed else f"{v:.1%}"


def build_message(
    drift: pd.DataFrame,
    momentum: pd.DataFrame,
    prices_date: pd.Timestamp,
    target_label: str,
    threshold: float,
) -> str:
    """Testo del messaggio: sezione drift + sezione momentum.

    Le tabelle sono in un blocco <pre> (carattere a larghezza fissa) per restare allineate.
    """
    breaches = drift[drift["breach"]]
    pts = f"{threshold * 100:g}"
    lines = [
        f"<b>ETF Portfolio Alert</b> · prezzi al {prices_date:%d/%m/%Y}",
        f"Target: {escape(target_label)}",
        "",
    ]
    if breaches.empty:
        lines.append(f"✅ Nessun ETF oltre ±{pts} punti dal peso target.")
    else:
        names = ", ".join(escape(str(t)) for t in breaches.index)
        lines.append(f"⚠️ <b>{len(breaches)} ETF oltre ±{pts} punti</b>: {names}")

    rows = [f"{'ETF':<9}{'Attuale':>8}{'Target':>8}{'Diff':>8}"]
    for ticker, r in drift.iterrows():
        flag = " !" if r["breach"] else ""
        diff_pts = f"{r['diff'] * 100:+.1f}"
        rows.append(
            f"{escape(str(ticker)):<9}{_pct(r['current']):>8}{_pct(r['target']):>8}"
            f"{diff_pts:>8}{flag}"
        )
    lines += ["<pre>", *rows, "</pre>", "", "<b>Momentum</b> (media rendimenti 6 e 12 mesi)"]

    horizons = [c for c in momentum.columns if c not in ("score", "rank")]
    header = f"{'#':<3}{'ETF':<9}" + "".join(f"{h:>8}" for h in horizons) + f"{'Score':>8}"
    mrows = [header]
    for ticker, r in momentum.iterrows():
        rank = "-" if pd.isna(r["rank"]) else str(int(r["rank"]))
        cells = "".join(f"{_pct(r[h], signed=True):>8}" for h in horizons)
        mrows.append(f"{rank:<3}{escape(str(ticker)):<9}{cells}{_pct(r['score'], signed=True):>8}")
    lines += ["<pre>", *mrows, "</pre>"]

    negative = momentum.index[momentum.get("12M", pd.Series(dtype=float)) < 0]
    if len(negative) > 0:
        lines.append(
            "📉 Rendimento a 12 mesi negativo: " + ", ".join(escape(str(t)) for t in negative)
        )
    return "\n".join(lines)
