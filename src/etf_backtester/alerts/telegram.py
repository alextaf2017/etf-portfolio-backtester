"""Invio di messaggi tramite la Bot API di Telegram.

Usa solo la libreria standard (urllib): nessuna dipendenza in più.
Il token del bot è un segreto: non compare mai nei messaggi di errore.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable

TELEGRAM_API = "https://api.telegram.org"
MAX_MESSAGE_LENGTH = 4096  # limite imposto da Telegram


class TelegramError(RuntimeError):
    """Errore nell'invio del messaggio."""


def send_telegram(text: str, token: str, chat_id: str, timeout: float = 15.0) -> None:
    """Invia `text` (HTML) alla chat `chat_id`. Solleva TelegramError se fallisce."""
    if len(text) > MAX_MESSAGE_LENGTH:
        raise ValueError(f"Messaggio troppo lungo ({len(text)} > {MAX_MESSAGE_LENGTH}).")
    data = urllib.parse.urlencode(
        {
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": "true",
        }
    ).encode()
    request = urllib.request.Request(
        f"{TELEGRAM_API}/bot{token}/sendMessage", data=data, method="POST"
    )
    # "from None" evita che l'eccezione originale (che contiene l'URL col token)
    # finisca nei log, ad esempio quelli pubblici di GitHub Actions.
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise TelegramError(f"Telegram ha risposto HTTP {exc.code}: {body}") from None
    except urllib.error.URLError as exc:
        raise TelegramError(f"Impossibile contattare Telegram: {exc.reason}") from None
    if not payload.get("ok", False):
        raise TelegramError(f"Telegram ha rifiutato il messaggio: {payload.get('description')}")


def telegram_sender_from_env() -> Callable[[str], None]:
    """Crea una funzione di invio leggendo TELEGRAM_BOT_TOKEN e TELEGRAM_CHAT_ID."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    missing = [
        name
        for name, value in (("TELEGRAM_BOT_TOKEN", token), ("TELEGRAM_CHAT_ID", chat_id))
        if not value
    ]
    if missing:
        raise RuntimeError(
            f"Variabili d'ambiente mancanti: {', '.join(missing)}. "
            "Usa --dry-run per provare senza inviare."
        )

    def send(text: str) -> None:
        send_telegram(text, token, chat_id)

    return send
